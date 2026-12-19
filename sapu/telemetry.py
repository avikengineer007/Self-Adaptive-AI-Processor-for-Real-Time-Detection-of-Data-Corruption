"""Telemetry counters, event logging, and mode time-series tracking."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class LayerCounters:
    """Per-layer telemetry counters."""

    detections: int = 0
    corrections: int = 0
    recomputes: int = 0
    uncorrectable: int = 0
    residual_error: int = 0
    flagged_elements: int = 0
    simulated_cost: float = 0.0
    calls: int = 0
    samples_processed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detections": self.detections,
            "corrections": self.corrections,
            "recomputes": self.recomputes,
            "uncorrectable": self.uncorrectable,
            "residual_error": self.residual_error,
            "flagged_elements": self.flagged_elements,
            "simulated_cost": self.simulated_cost,
            "calls": self.calls,
            "samples_processed": self.samples_processed,
        }


@dataclass
class TelemetrySnapshot:
    """Per-step/per-batch snapshot passed to the AdaptiveController."""

    batch_size: int
    layer_detections: Dict[str, int] = field(default_factory=dict)
    layer_bounds_flags: Dict[str, int] = field(default_factory=dict)
    layer_uncorrectable: Dict[str, int] = field(default_factory=dict)
    layer_scores: Dict[str, float] = field(default_factory=dict)


class Telemetry:
    """Centralized telemetry collector for ProtectedModel."""

    def __init__(self, layer_names: List[str]) -> None:
        self.layer_names = list(layer_names)
        self.layers: Dict[str, LayerCounters] = {
            name: LayerCounters() for name in self.layer_names
        }
        self.events: List[Dict[str, Any]] = []
        self.mode_history: List[Dict[str, Any]] = []
        self.total_inferences: int = 0
        self.total_simulated_cost: float = 0.0
        self.total_wall_time_s: float = 0.0

    def reset(self) -> None:
        """Reset all counters and logs."""
        self.layers = {name: LayerCounters() for name in self.layer_names}
        self.events.clear()
        self.mode_history.clear()
        self.total_inferences = 0
        self.total_simulated_cost = 0.0
        self.total_wall_time_s = 0.0

    def record_op(
        self,
        layer: str,
        batch_size: int,
        detections: int = 0,
        corrections: int = 0,
        recomputes: int = 0,
        uncorrectable: int = 0,
        residual_error: int = 0,
        flagged_elements: int = 0,
        simulated_cost: float = 0.0,
    ) -> None:
        """Update per-layer counters after a protected op execution."""
        c = self.layers[layer]
        c.detections += detections
        c.corrections += corrections
        c.recomputes += recomputes
        c.uncorrectable += uncorrectable
        c.residual_error += residual_error
        c.flagged_elements += flagged_elements
        c.simulated_cost += simulated_cost
        c.calls += 1
        c.samples_processed += batch_size

    def log_event(
        self,
        inference_idx: int,
        layer: str,
        event_type: str,
        details: str = "",
    ) -> None:
        """Append a structured event to the event log."""
        self.events.append(
            {
                "inference_idx": inference_idx,
                "layer": layer,
                "event_type": event_type,
                "details": details,
            }
        )

    def log_modes(
        self,
        inference_idx: int,
        modes: Dict[str, str],
        global_fault_rate: float = 0.0,
    ) -> None:
        """Record controller mode selection at `inference_idx`."""
        entry: Dict[str, Any] = {
            "inference_idx": inference_idx,
            "global_fault_rate": global_fault_rate,
        }
        entry.update(modes)
        self.mode_history.append(entry)

    def summary_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable summary of all telemetry."""
        totals = {
            "detections": sum(c.detections for c in self.layers.values()),
            "corrections": sum(c.corrections for c in self.layers.values()),
            "recomputes": sum(c.recomputes for c in self.layers.values()),
            "uncorrectable": sum(c.uncorrectable for c in self.layers.values()),
            "residual_error": sum(c.residual_error for c in self.layers.values()),
            "flagged_elements": sum(c.flagged_elements for c in self.layers.values()),
        }
        return {
            "total_inferences": self.total_inferences,
            "total_simulated_cost": self.total_simulated_cost,
            "mean_simulated_cost": (
                self.total_simulated_cost / self.total_inferences
                if self.total_inferences > 0
                else 0.0
            ),
            "total_wall_time_s": self.total_wall_time_s,
            "totals": totals,
            "layers": {k: v.to_dict() for k, v in self.layers.items()},
            "mode_history": self.mode_history,
        }

    def dump(
        self,
        json_path: str = "results/telemetry.json",
        csv_path: str = "results/telemetry_events.csv",
    ) -> None:
        """Write telemetry summary JSON and events CSV."""
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.summary_dict(), f, indent=2)

        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        fieldnames = ["inference_idx", "layer", "event_type", "details"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.events:
                writer.writerow(row)
