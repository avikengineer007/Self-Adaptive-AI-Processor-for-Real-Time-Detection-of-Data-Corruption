"""Adaptive protection controller and layer criticality profiler."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from sapu.faults import FaultInjector
from sapu.protected_ops import DEFAULT_COSTS
from sapu.telemetry import TelemetrySnapshot

MODE_ORDER = ["OFF", "BOUNDS", "ABFT", "ABFT_DMR"]


def compute_layer_criticality(
    protected_model: Any,
    test_loader: DataLoader,
    n_samples: int = 500,
    seed: int = 1234,
    save_path: Optional[str] = "results/criticality.json",
    device: str = "cpu",
) -> Dict[str, float]:
    """Measure per-layer sensitivity by injecting exponent faults into one layer at a time."""
    protected_model.set_static_mode("OFF")
    layer_names = [name for name, _ in protected_model.get_protected_ops()]

    def eval_subset() -> float:
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in test_loader:
                if total >= n_samples:
                    break
                take = min(x.size(0), n_samples - total)
                xb = x[:take].to(device)
                yb = y[:take].to(device)
                preds = protected_model.predict(xb).argmax(dim=1)
                correct += int((preds == yb).sum().item())
                total += take
        return correct / total if total > 0 else 0.0

    clean_acc = eval_subset()
    criticality: Dict[str, float] = {}
    injector = FaultInjector(seed=seed)

    for name in layer_names:
        injector.reset_rng(seed)
        with injector.active(
            protected_model,
            rate=1.0,
            kind="bitflip_activation",
            bit_position="exponent",
            layer_filter=[name],
        ):
            fault_acc = eval_subset()
        criticality[name] = max(0.0, clean_acc - fault_acc)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(criticality, f, indent=2)

    return criticality


class AdaptiveController:
    """Per-layer adaptive protection controller with hysteresis and energy budget."""

    def __init__(
        self,
        layer_names: List[str],
        criticality: Optional[Dict[str, float]] = None,
        alpha: float = 0.2,
        escalate_threshold: float = 0.02,
        global_escalate_threshold: float = 0.01,
        deescalate_clean_steps: int = 200,
        energy_budget: Optional[float] = None,
        costs: Optional[Dict[str, float]] = None,
    ) -> None:
        self.layer_names = list(layer_names)
        self.criticality: Dict[str, float] = (
            dict(criticality)
            if criticality is not None
            else {name: 1.0 for name in self.layer_names}
        )
        self.alpha = alpha
        self.escalate_threshold = escalate_threshold
        self.global_escalate_threshold = global_escalate_threshold
        self.deescalate_clean_steps = deescalate_clean_steps
        self.energy_budget = energy_budget
        self.costs = dict(DEFAULT_COSTS)
        if costs:
            self.costs.update(costs)

        # Determine top-half critical layers
        sorted_layers = sorted(
            self.layer_names, key=lambda n: self.criticality.get(n, 0.0), reverse=True
        )
        half = max(1, len(sorted_layers) // 2)
        self.top_critical_layers = set(sorted_layers[:half])

        self.modes: Dict[str, str] = {name: "BOUNDS" for name in self.layer_names}
        self.layer_fault_rates: Dict[str, float] = {name: 0.0 for name in self.layer_names}
        self.layer_uncorr_rates: Dict[str, float] = {name: 0.0 for name in self.layer_names}
        self.global_fault_rate: float = 0.0
        self.clean_inferences: Dict[str, int] = {name: 0 for name in self.layer_names}
        self.mode_change_log: List[Dict[str, Any]] = []
        self._apply_energy_budget(inference_idx=0, reason="init_budget")

    def reset(self) -> None:
        """Reset controller state to initial BOUNDS configuration."""
        self.modes = {name: "BOUNDS" for name in self.layer_names}
        self.layer_fault_rates = {name: 0.0 for name in self.layer_names}
        self.layer_uncorr_rates = {name: 0.0 for name in self.layer_names}
        self.global_fault_rate = 0.0
        self.clean_inferences = {name: 0 for name in self.layer_names}
        self.mode_change_log.clear()
        self._apply_energy_budget(inference_idx=0, reason="reset_budget")

    def plan(self) -> Dict[str, str]:
        """Return current protection mode per layer."""
        return dict(self.modes)

    def _projected_cost(self) -> float:
        return sum(self.costs[self.modes[n]] for n in self.layer_names)

    def _set_mode(self, layer: str, new_mode: str, inference_idx: int, reason: str) -> None:
        old_mode = self.modes[layer]
        if old_mode != new_mode:
            self.modes[layer] = new_mode
            self.mode_change_log.append(
                {
                    "inference_idx": inference_idx,
                    "layer": layer,
                    "from_mode": old_mode,
                    "to_mode": new_mode,
                    "reason": reason,
                }
            )

    def _apply_energy_budget(self, inference_idx: int, reason: str) -> None:
        if self.energy_budget is None:
            return
        # Drop least critical layers first until projected cost <= energy_budget
        asc_critical = sorted(
            self.layer_names, key=lambda n: self.criticality.get(n, 0.0)
        )
        while self._projected_cost() > self.energy_budget + 1e-9:
            changed = False
            for name in asc_critical:
                cur_idx = MODE_ORDER.index(self.modes[name])
                if cur_idx > 0:
                    self._set_mode(name, MODE_ORDER[cur_idx - 1], inference_idx, reason)
                    changed = True
                    break
            if not changed:
                break

    def update(
        self,
        snapshot: TelemetrySnapshot,
        inference_idx: int = 0,
    ) -> List[Dict[str, Any]]:
        """Update fault-rate EWMAs and adapt per-layer protection modes."""
        bs = max(1, snapshot.batch_size)
        prev_log_len = len(self.mode_change_log)

        total_det = 0
        for name in self.layer_names:
            det = snapshot.layer_detections.get(name, 0)
            uncorr = snapshot.layer_uncorrectable.get(name, 0)
            total_det += det
            obs_rate = det / bs
            obs_uncorr = uncorr / bs
            prev_rate = self.layer_fault_rates[name]
            self.layer_fault_rates[name] = (
                self.alpha * obs_rate + (1.0 - self.alpha) * prev_rate
            )
            self.layer_uncorr_rates[name] = (
                self.alpha * obs_uncorr + (1.0 - self.alpha) * self.layer_uncorr_rates[name]
            )
            if det == 0:
                self.clean_inferences[name] += bs
            else:
                self.clean_inferences[name] = 0

        global_obs = total_det / bs
        self.global_fault_rate = (
            self.alpha * global_obs + (1.0 - self.alpha) * self.global_fault_rate
        )

        hysteresis_low = 0.5 * self.escalate_threshold
        for name in self.layer_names:
            cur_mode = self.modes[name]
            cur_idx = MODE_ORDER.index(cur_mode)
            rate = self.layer_fault_rates[name]
            uncorr_rate = self.layer_uncorr_rates[name]

            if cur_mode == "ABFT":
                should_escalate = uncorr_rate > 0.25 or rate > 0.85
            else:
                should_escalate = (
                    rate > self.escalate_threshold
                    or (
                        self.global_fault_rate > self.escalate_threshold
                        and cur_idx < MODE_ORDER.index("ABFT")
                    )
                    or (
                        name in self.top_critical_layers
                        and self.global_fault_rate > self.global_escalate_threshold
                        and cur_idx < MODE_ORDER.index("ABFT")
                    )
                )
            if should_escalate and cur_idx < len(MODE_ORDER) - 1:
                self._set_mode(
                    name,
                    MODE_ORDER[cur_idx + 1],
                    inference_idx,
                    f"escalate(rate={rate:.4f}, global={self.global_fault_rate:.4f})",
                )
                self.clean_inferences[name] = 0
            elif (
                self.clean_inferences[name] >= self.deescalate_clean_steps
                and cur_idx > MODE_ORDER.index("BOUNDS")
            ):
                self._set_mode(
                    name,
                    MODE_ORDER[cur_idx - 1],
                    inference_idx,
                    f"deescalate(clean_steps={self.clean_inferences[name]}, rate={rate:.4f})",
                )
                self.clean_inferences[name] = 0
                self.layer_fault_rates[name] = 0.0
                self.layer_uncorr_rates[name] = 0.0
                self.global_fault_rate = 0.0

        self._apply_energy_budget(inference_idx, reason="energy_budget_cap")
        return self.mode_change_log[prev_log_len:]
