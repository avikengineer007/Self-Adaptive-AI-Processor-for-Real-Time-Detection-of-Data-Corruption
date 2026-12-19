"""Activation bounds profiling and clamping for post-matmul/activation fault defense."""

from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader


def profile_bounds(
    model: torch.nn.Module,
    loader: DataLoader,
    n_batches: int = 20,
    margin: float = 0.1,
    bounds_path: Optional[str] = "results/bounds.json",
    device: str = "cpu",
) -> Dict[str, Tuple[float, float]]:
    """Profile per-layer output min/max on clean data and widen by `margin * (max - min)`."""
    model.eval()
    stats: Dict[str, list[float]] = {}
    named_layers = model.get_named_layers()
    for name, _, _ in named_layers:
        stats[name] = [float("inf"), float("-inf")]

    with torch.no_grad():
        for b_idx, (x, _) in enumerate(loader):
            if b_idx >= n_batches:
                break
            cur = x.to(device)
            for name, layer, post_fn in named_layers:
                cur = layer(cur)
                if post_fn is not None:
                    cur = post_fn(cur)
                cur_min = float(cur.min().item())
                cur_max = float(cur.max().item())
                stats[name][0] = min(stats[name][0], cur_min)
                stats[name][1] = max(stats[name][1], cur_max)

    bounds: Dict[str, Tuple[float, float]] = {}
    for name, (lo_raw, hi_raw) in stats.items():
        span = max(hi_raw - lo_raw, 1e-6)
        pad = margin * span
        bounds[name] = (lo_raw - pad, hi_raw + pad)

    if bounds_path is not None:
        os.makedirs(os.path.dirname(bounds_path) or ".", exist_ok=True)
        with open(bounds_path, "w", encoding="utf-8") as f:
            json.dump({k: [v[0], v[1]] for k, v in bounds.items()}, f, indent=2)

    return bounds


def load_bounds(bounds_path: str) -> Dict[str, Tuple[float, float]]:
    """Load bounds dictionary from JSON file."""
    with open(bounds_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: (float(v[0]), float(v[1])) for k, v in raw.items()}


def clamp_and_flag(
    x: torch.Tensor,
    lo: float,
    hi: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Clamp tensor to [lo, hi], replace NaN with 0, and return boolean anomaly mask."""
    is_nan = torch.isnan(x)
    is_inf = torch.isinf(x)
    out_of_range = (x < lo) | (x > hi)
    mask = is_nan | is_inf | out_of_range

    if not mask.any():
        return x, mask

    clamped = torch.where(is_nan, torch.zeros_like(x), x)
    clamped = torch.clamp(clamped, min=lo, max=hi)
    return clamped, mask
