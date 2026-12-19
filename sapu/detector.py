"""Combined fault detector and optional lightweight learned activation anomaly detector."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sapu.faults import FaultInjector


def extract_activation_features(x: torch.Tensor) -> torch.Tensor:
    """Extract 5 per-sample activation statistics: mean, std, max_abs, zero_frac, l2_norm."""
    flat = x.view(x.shape[0], -1)
    safe = torch.where(torch.isnan(flat) | torch.isinf(flat), torch.zeros_like(flat), flat)
    mean = safe.mean(dim=1)
    std = safe.std(dim=1, unbiased=False)
    max_abs = safe.abs().max(dim=1).values
    zero_frac = (safe == 0).float().mean(dim=1)
    l2_norm = torch.linalg.vector_norm(safe, dim=1)
    feats = torch.stack([mean, std, max_abs, zero_frac, l2_norm], dim=1)
    # Clamp extreme values so logistic regression remains numerically stable
    return torch.clamp(feats, min=-1e4, max=1e4)


class LearnedAnomalyDetector(nn.Module):
    """Tiny logistic regression on 5 activation statistics."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(5, 1)
        self.register_buffer("feat_mean", torch.zeros(5))
        self.register_buffer("feat_std", torch.ones(5))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        normed = (feats - self.feat_mean) / (self.feat_std + 1e-6)
        return torch.sigmoid(self.linear(normed)).squeeze(-1)


class CombinedDetector:
    """Combines ABFT status, bounds flags, and optional learned score into [0, 1]."""

    def __init__(self, learned_model: Optional[LearnedAnomalyDetector] = None) -> None:
        self.learned_model = learned_model

    def score_layer(
        self,
        detections: int,
        bounds_flags: int,
        uncorrectable: int,
        batch_size: int,
        activation: Optional[torch.Tensor] = None,
    ) -> float:
        """Compute per-layer fault score in [0.0, 1.0]."""
        bs = max(1, batch_size)
        abft_rate = min(1.0, detections / bs)
        bounds_rate = min(1.0, bounds_flags / bs)
        uncorr_rate = min(1.0, uncorrectable / bs)
        base_score = min(1.0, 0.7 * abft_rate + 0.3 * bounds_rate + 0.5 * uncorr_rate)

        if self.learned_model is not None and activation is not None:
            with torch.no_grad():
                feats = extract_activation_features(activation)
                learned_prob = float(self.learned_model(feats).mean().item())
            return float(min(1.0, max(base_score, 0.5 * base_score + 0.5 * learned_prob)))
        return float(base_score)


def train_learned_detector(
    protected_model: nn.Module,
    loader: DataLoader,
    seed: int = 1234,
    n_batches: int = 8,
    save_path: Optional[str] = "results/learned_detector.json",
    device: str = "cpu",
) -> Tuple[LearnedAnomalyDetector, Dict[str, float]]:
    """Train tiny logistic regression detector on clean vs fault-injected activations."""
    protected_model.set_static_mode("OFF")
    injector = FaultInjector(seed=seed)

    clean_feats: List[torch.Tensor] = []
    fault_feats: List[torch.Tensor] = []

    with torch.no_grad():
        for b_idx, (x, _) in enumerate(loader):
            if b_idx >= n_batches:
                break
            x = x.to(device)
            # Clean pass
            cur = x
            for _, op in protected_model.get_protected_ops():
                cur = op(cur, mode="OFF")
                clean_feats.append(extract_activation_features(cur))

            # Fault-injected pass
            with injector.active(protected_model, rate=1.5, kind="bitflip_activation", bit_position="exponent"):
                cur_f = x
                for _, op in protected_model.get_protected_ops():
                    cur_f = op(cur_f, mode="OFF")
                    fault_feats.append(extract_activation_features(cur_f))

    x_clean = torch.cat(clean_feats, dim=0)
    x_fault = torch.cat(fault_feats, dim=0)
    y_clean = torch.zeros(x_clean.shape[0], dtype=torch.float32)
    y_fault = torch.ones(x_fault.shape[0], dtype=torch.float32)

    x_all = torch.cat([x_clean, x_fault], dim=0)
    y_all = torch.cat([y_clean, y_fault], dim=0)

    perm = torch.randperm(x_all.shape[0])
    split = int(0.8 * x_all.shape[0])
    train_idx, val_idx = perm[:split], perm[split:]

    detector = LearnedAnomalyDetector().to(device)
    detector.feat_mean.copy_(x_all[train_idx].mean(dim=0))
    detector.feat_std.copy_(x_all[train_idx].std(dim=0, unbiased=False))

    opt = torch.optim.Adam(detector.parameters(), lr=0.05)
    bce = nn.BCELoss()
    detector.train()
    for _ in range(40):
        opt.zero_grad()
        probs = detector(x_all[train_idx])
        loss = bce(probs, y_all[train_idx])
        loss.backward()
        opt.step()

    detector.eval()
    with torch.no_grad():
        val_probs = detector(x_all[val_idx])
        preds = (val_probs >= 0.5).float()
        targets = y_all[val_idx]
        tp = float(((preds == 1) & (targets == 1)).sum().item())
        fp = float(((preds == 1) & (targets == 0)).sum().item())
        fn = float(((preds == 0) & (targets == 1)).sum().item())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        acc = float((preds == targets).float().mean().item())

    metrics = {"precision": precision, "recall": recall, "accuracy": acc}
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    return detector, metrics
