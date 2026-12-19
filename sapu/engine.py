"""Inference engine wrapping SmallCNN with ProtectedOps, AdaptiveController, and Telemetry."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from sapu.controller import AdaptiveController
from sapu.detector import CombinedDetector
from sapu.model import SmallCNN
from sapu.protected_ops import ProtectedConv2d, ProtectedLinear, _BaseProtectedOp
from sapu.telemetry import Telemetry, TelemetrySnapshot


class ProtectedModel(nn.Module):
    """Adaptive fault-tolerant inference engine over an ordered SmallCNN."""

    def __init__(
        self,
        base_model: SmallCNN,
        bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        controller: Optional[AdaptiveController] = None,
        detector: Optional[CombinedDetector] = None,
        eps_rel: float = 1e-4,
        eps_abs: float = 1e-3,
        costs: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.ops: List[Tuple[str, _BaseProtectedOp]] = []

        for name, layer, post_fn in base_model.get_named_layers():
            layer_bounds = bounds.get(name) if bounds else None
            if isinstance(layer, nn.Conv2d):
                op: _BaseProtectedOp = ProtectedConv2d(
                    name=name,
                    layer=layer,
                    post_fn=post_fn,
                    bounds=layer_bounds,
                    eps_rel=eps_rel,
                    eps_abs=eps_abs,
                    costs=costs,
                )
            elif isinstance(layer, nn.Linear):
                op = ProtectedLinear(
                    name=name,
                    layer=layer,
                    post_fn=post_fn,
                    bounds=layer_bounds,
                    eps_rel=eps_rel,
                    eps_abs=eps_abs,
                    costs=costs,
                )
            else:
                raise TypeError(f"Unsupported layer type for {name}: {type(layer)}")
            self.add_module(f"op_{name}", op)
            self.ops.append((name, op))

        self.layer_names = [name for name, _ in self.ops]
        self.controller = controller or AdaptiveController(
            self.layer_names, costs=costs
        )
        self.detector = detector or CombinedDetector()
        self._telemetry = Telemetry(self.layer_names)
        self.static_mode: Optional[str] = None
        self.tmr_cost_per_op = float((costs or {}).get("TMR", 3.1))
        self.last_batch_flagged: Optional[torch.Tensor] = None

    @property
    def telemetry(self) -> Telemetry:
        """Return Telemetry collector."""
        return self._telemetry

    def get_protected_ops(self) -> List[Tuple[str, _BaseProtectedOp]]:
        """Return ordered list of (layer_name, protected_op)."""
        return self.ops

    def reset_run(self) -> None:
        """Reset telemetry and controller for a fresh evaluation run."""
        self._telemetry.reset()
        self.controller.reset()

    def set_static_mode(self, mode: Optional[str]) -> None:
        """Set static mode ('NONE', 'BOUNDS_ONLY', 'STATIC_ABFT', 'TMR', or op mode), or None for adaptive."""
        if mode is None or mode == "ADAPTIVE":
            self.static_mode = None
            return
        alias = {
            "NONE": "OFF",
            "OFF": "OFF",
            "BOUNDS_ONLY": "BOUNDS",
            "BOUNDS": "BOUNDS",
            "STATIC_ABFT": "ABFT",
            "ABFT": "ABFT",
            "ABFT_DMR": "ABFT_DMR",
            "TMR": "TMR",
            "TMR_CLASS_VOTE": "TMR_CLASS_VOTE",
        }
        if mode not in alias:
            raise ValueError(f"Unknown static mode: {mode!r}")
        self.static_mode = alias[mode]

    def _run_once_with_plan(
        self,
        x: torch.Tensor,
        plan: Dict[str, str],
        record_telemetry: bool = True,
    ) -> Tuple[torch.Tensor, TelemetrySnapshot, float]:
        cur = x
        batch_size = int(x.shape[0])
        snap = TelemetrySnapshot(batch_size=batch_size)
        batch_cost = 0.0
        batch_flagged = torch.zeros(batch_size, dtype=torch.bool, device=x.device)

        for name, op in self.ops:
            mode = plan[name]
            cur = op(cur, mode=mode)
            if op.last_sample_flagged is not None:
                batch_flagged |= op.last_sample_flagged
            st = op.last_stats
            batch_cost += float(st["simulated_cost"])
            snap.layer_detections[name] = int(st["detections"])
            snap.layer_bounds_flags[name] = int(st["bounds_flags"])
            snap.layer_uncorrectable[name] = int(st["uncorrectable"])
            snap.layer_scores[name] = self.detector.score_layer(
                detections=int(st["detections"]),
                bounds_flags=int(st["bounds_flags"]),
                uncorrectable=int(st["uncorrectable"]),
                batch_size=batch_size,
                activation=cur,
            )
            if record_telemetry:
                self._telemetry.record_op(
                    layer=name,
                    batch_size=batch_size,
                    detections=int(st["detections"]),
                    corrections=int(st["corrections"]),
                    recomputes=int(st["recomputes"]),
                    uncorrectable=int(st["uncorrectable"]),
                    residual_error=int(st["residual_error"]),
                    flagged_elements=int(st["flagged_elements"]),
                    simulated_cost=float(st["simulated_cost"]) * batch_size,
                )
                if int(st["residual_error"]) > 0:
                    self._telemetry.log_event(
                        self._telemetry.total_inferences,
                        name,
                        "residual_error",
                        f"count={st['residual_error']}",
                    )
        self.last_batch_flagged = batch_flagged
        return cur, snap, batch_cost

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Run protected inference on batch `x` and update telemetry/controller."""
        self.eval()
        t0 = time.perf_counter()
        batch_size = int(x.shape[0])

        with torch.no_grad():
            if self.static_mode in {"TMR", "TMR_CLASS_VOTE"}:
                off_plan = {name: "OFF" for name in self.layer_names}
                out1, _, _ = self._run_once_with_plan(x, off_plan, record_telemetry=False)
                out2, _, _ = self._run_once_with_plan(x, off_plan, record_telemetry=False)
                out3, _, _ = self._run_once_with_plan(x, off_plan, record_telemetry=False)

                if self.static_mode == "TMR":
                    logits = torch.median(torch.stack([out1, out2, out3], dim=0), dim=0).values
                    d12 = (out1 - out2).abs().amax(dim=1) > 1e-3
                    d23 = (out2 - out3).abs().amax(dim=1) > 1e-3
                    d13 = (out1 - out3).abs().amax(dim=1) > 1e-3
                    disagree = d12 | d23 | d13 | torch.isnan(out1).any(dim=1) | torch.isnan(out2).any(dim=1) | torch.isnan(out3).any(dim=1)
                else:
                    p1 = out1.argmax(dim=1)
                    p2 = out2.argmax(dim=1)
                    p3 = out3.argmax(dim=1)
                    disagree = (p1 != p2) | (p2 != p3) | (p1 != p3)
                    # Majority vote on class; tie breaks to replica 0 (p1)
                    winner = torch.where(p2 == p3, p2, p1)
                    logits = torch.full((batch_size, out1.shape[1]), -1e9, device=out1.device, dtype=out1.dtype)
                    logits.scatter_(1, winner.unsqueeze(1), 1.0)

                self.last_batch_flagged = disagree
                n_det = int(disagree.sum().item())
                batch_cost = self.tmr_cost_per_op * len(self.ops)
                for idx_l, name in enumerate(self.layer_names):
                    self._telemetry.record_op(
                        layer=name,
                        batch_size=batch_size,
                        detections=n_det if idx_l == 0 else 0,
                        simulated_cost=self.tmr_cost_per_op * batch_size,
                    )
            else:
                if self.static_mode is not None:
                    plan = {name: self.static_mode for name in self.layer_names}
                else:
                    plan = self.controller.plan()

                logits, snap, batch_cost = self._run_once_with_plan(
                    x, plan, record_telemetry=True
                )

                if self.static_mode is None:
                    changes = self.controller.update(
                        snap, inference_idx=self._telemetry.total_inferences
                    )
                    for ch in changes:
                        self._telemetry.log_event(
                            ch["inference_idx"],
                            ch["layer"],
                            "mode_change",
                            f"{ch['from_mode']}->{ch['to_mode']}: {ch['reason']}",
                        )
                    self._telemetry.log_modes(
                        self._telemetry.total_inferences,
                        self.controller.plan(),
                        self.controller.global_fault_rate,
                    )

        elapsed = time.perf_counter() - t0
        self._telemetry.total_inferences += batch_size
        self._telemetry.total_simulated_cost += batch_cost * batch_size
        self._telemetry.total_wall_time_s += elapsed
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Alias to predict(x)."""
        return self.predict(x)
