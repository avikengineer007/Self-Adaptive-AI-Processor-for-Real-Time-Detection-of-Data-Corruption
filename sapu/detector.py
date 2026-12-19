"""Combined fault detector and optional lightweight learned activation anomaly detector."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sapu.faults import FaultInjector


def extract_activation_features(
    x: torch.Tensor,
    bounds: Optional[Tuple[float, float]] = None,
) -> torch.Tensor:
    """Extract 8 per-sample activation statistics:
    mean, std, max_abs, min, zero_frac, l2_norm, kurtosis, max_abs_zscore.
    """
    flat = x.view(x.shape[0], -1)
    safe = torch.where(
        torch.isnan(flat) | torch.isinf(flat), torch.zeros_like(flat), flat
    )
    safe = torch.clamp(safe, min=-1e6, max=1e6)
    mean = safe.mean(dim=1)
    std = safe.std(dim=1, unbiased=False)
    max_abs = safe.abs().max(dim=1).values
    min_val = safe.min(dim=1).values
    zero_frac = (safe == 0).float().mean(dim=1)
    l2_norm = torch.linalg.vector_norm(safe, dim=1)

    centered = safe - mean.unsqueeze(1)
    m4 = (centered ** 4).mean(dim=1)
    var = (std ** 2) + 1e-6
    kurtosis = m4 / (var ** 2)

    if bounds is not None:
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        half_span = max(0.5 * (hi - lo), 1e-6)
        max_z = ((safe - mid).abs() / half_span).max(dim=1).values
    else:
        max_z = (centered.abs() / (std.unsqueeze(1) + 1e-6)).max(dim=1).values

    feats = torch.stack(
        [mean, std, max_abs, min_val, zero_frac, l2_norm, kurtosis, max_z], dim=1
    )
    feats = torch.clamp(feats, min=-1e6, max=1e6)
    return torch.sign(feats) * torch.log1p(feats.abs())


class LearnedAnomalyDetector(nn.Module):
    """Logistic regression on 8 activation statistics."""

    def __init__(self, in_features: int = 8) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, 1)
        self.register_buffer("feat_mean", torch.zeros(in_features))
        self.register_buffer("feat_std", torch.ones(in_features))

    def forward_logits(self, feats: torch.Tensor) -> torch.Tensor:
        normed = (feats - self.feat_mean) / (self.feat_std + 1e-6)
        return self.linear(normed).squeeze(-1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(feats))


class MLPAnomalyDetector(nn.Module):
    """Small 2-layer MLP (16 hidden units) on 8 activation statistics."""

    def __init__(self, in_features: int = 8, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.register_buffer("feat_mean", torch.zeros(in_features))
        self.register_buffer("feat_std", torch.ones(in_features))

    def forward_logits(self, feats: torch.Tensor) -> torch.Tensor:
        normed = (feats - self.feat_mean) / (self.feat_std + 1e-6)
        return self.net(normed).squeeze(-1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(feats))


class CombinedDetector:
    """Combines ABFT status, bounds flags, and optional learned score into [0, 1]."""

    def __init__(self, learned_model: Optional[nn.Module] = None) -> None:
        self.learned_model = learned_model

    def score_layer(
        self,
        detections: int,
        bounds_flags: int,
        uncorrectable: int,
        batch_size: int,
        activation: Optional[torch.Tensor] = None,
        bounds: Optional[Tuple[float, float]] = None,
    ) -> float:
        """Compute per-layer fault score in [0.0, 1.0]."""
        bs = max(1, batch_size)
        abft_rate = min(1.0, detections / bs)
        bounds_rate = min(1.0, bounds_flags / bs)
        uncorr_rate = min(1.0, uncorrectable / bs)
        base_score = min(1.0, 0.7 * abft_rate + 0.3 * bounds_rate + 0.5 * uncorr_rate)

        if self.learned_model is not None and activation is not None:
            with torch.no_grad():
                feats = extract_activation_features(activation, bounds=bounds)
                learned_prob = float(self.learned_model(feats).mean().item())
            return float(min(1.0, max(base_score, 0.5 * base_score + 0.5 * learned_prob)))
        return float(base_score)


def _eval_binary(probs: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    preds = (probs >= 0.5).float()
    tp = float(((preds == 1) & (targets == 1)).sum().item())
    fp = float(((preds == 1) & (targets == 0)).sum().item())
    fn = float(((preds == 0) & (targets == 1)).sum().item())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc = float((preds == targets).float().mean().item())
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": acc}


def train_learned_detector(
    protected_model: nn.Module,
    loader: DataLoader,
    seed: int = 1234,
    n_batches: int = 40,
    save_path: Optional[str] = "results/learned_detector.json",
    device: str = "cpu",
) -> Tuple[nn.Module, Dict[str, float]]:
    """Train LogisticRegression and 2-layer MLP on 8 activation features (>=40 batches)."""
    protected_model.set_static_mode("OFF")
    injector = FaultInjector(seed=seed)

    clean_feats: List[torch.Tensor] = []
    fault_feats: List[torch.Tensor] = []

    with torch.no_grad():
        for b_idx, (x, _) in enumerate(loader):
            if b_idx >= n_batches:
                break
            x = x.to(device)
            cur = x
            clean_layer_outs: List[torch.Tensor] = []
            for _, op in protected_model.get_protected_ops():
                cur = op(cur, mode="OFF")
                clean_layer_outs.append(cur)
                clean_feats.append(extract_activation_features(cur, bounds=op.bounds))

            bit_pos = "exponent" if (b_idx % 4 != 0) else "random"
            with injector.active(
                protected_model, rate=2.0, kind="bitflip_activation", bit_position=bit_pos
            ):
                cur_f = x
                for l_idx, (_, op) in enumerate(protected_model.get_protected_ops()):
                    cur_f = op(cur_f, mode="OFF")
                    # Label only samples whose activation actually changed vs clean
                    diff_mask = (cur_f != clean_layer_outs[l_idx]).view(cur_f.shape[0], -1).any(dim=1)
                    if diff_mask.any():
                        fault_feats.append(
                            extract_activation_features(cur_f[diff_mask], bounds=op.bounds)
                        )

    x_clean = torch.cat(clean_feats, dim=0)
    x_fault = torch.cat(fault_feats, dim=0)
    # Explicit 1:1 class balancing
    n_bal = min(x_clean.shape[0], x_fault.shape[0])
    gen = torch.Generator().manual_seed(seed)
    c_perm = torch.randperm(x_clean.shape[0], generator=gen)[:n_bal]
    f_perm = torch.randperm(x_fault.shape[0], generator=gen)[:n_bal]
    x_clean = x_clean[c_perm]
    x_fault = x_fault[f_perm]

    y_clean = torch.zeros(x_clean.shape[0], dtype=torch.float32)
    y_fault = torch.ones(x_fault.shape[0], dtype=torch.float32)

    x_all = torch.cat([x_clean, x_fault], dim=0)
    y_all = torch.cat([y_clean, y_fault], dim=0)

    perm = torch.randperm(x_all.shape[0], generator=gen)
    split = int(0.70 * x_all.shape[0])  # 30% held-out validation split
    train_idx, val_idx = perm[:split], perm[split:]

    bce_logits = nn.BCEWithLogitsLoss()

    candidates = {
        "logistic_regression": LearnedAnomalyDetector().to(device),
        "mlp_16": MLPAnomalyDetector().to(device),
    }
    table: Dict[str, Dict[str, float]] = {}
    trained: Dict[str, nn.Module] = {}

    f_mean = x_all[train_idx].mean(dim=0)
    f_std = torch.clamp(x_all[train_idx].std(dim=0, unbiased=False), min=1e-4)

    for name, mdl in candidates.items():
        mdl.feat_mean.copy_(f_mean)
        mdl.feat_std.copy_(f_std)
        opt = torch.optim.Adam(mdl.parameters(), lr=0.05)
        mdl.train()
        for _ in range(200):
            opt.zero_grad()
            logits = mdl.forward_logits(x_all[train_idx])
            loss = bce_logits(logits, y_all[train_idx])
            loss.backward()
            opt.step()
        mdl.eval()
        with torch.no_grad():
            val_probs = mdl(x_all[val_idx])
            table[name] = _eval_binary(val_probs, y_all[val_idx])
        trained[name] = mdl

    best_name = max(table.keys(), key=lambda k: table[k]["f1"])
    best_model = trained[best_name]
    best_metrics = dict(table[best_name])
    best_metrics["selected_model"] = best_name  # type: ignore[assignment]

    out_payload = {
        "selected_model": best_name,
        "val_split": 0.30,
        "n_batches_per_class": n_batches,
        "models": table,
    }
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=2)

    return best_model, best_metrics
