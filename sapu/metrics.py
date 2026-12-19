"""Evaluation metrics computation for fault-injection campaigns."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

METRIC_DEFINITIONS: Dict[str, str] = {
    "accuracy": "Fraction of test images classified correctly.",
    "accuracy_drop": "clean_accuracy - accuracy.",
    "detection_coverage": (
        "Among harmful faults (samples whose unprotected logits changed by > 1e-3 "
        "relative to the clean run), the fraction flagged by any detector (ABFT mismatch, "
        "bounds violation, or TMR voting disagreement). Exactly 0.0 for NONE."
    ),
    "harmful_fault_rate": (
        "Fraction of injected faults that changed the final predicted class "
        "relative to the clean model prediction."
    ),
    "false_positive_rate": "On clean runs (fault_rate == 0), detections / total_inferences.",
    "correction_rate": "ABFT corrections / total detections (0.0 if no detections).",
    "mean_simulated_cost": "Mean simulated compute cost per inference in raw-op units.",
    "accuracy_per_unit_cost": "accuracy / mean_simulated_cost.",
    "residual_error_rate": "Fraction of inferences whose prediction differs from clean_preds.",
}


def count_meaningful_faults(
    fault_log: List[Dict[str, Any]],
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-3,
) -> int:
    """Count injected faults that changed the element value beyond tolerance or produced NaN/Inf."""
    count = 0
    for ev in fault_log:
        orig = float(ev["original_value"])
        corr = float(ev["corrupted_value"])
        if math.isnan(corr) or math.isinf(corr):
            count += 1
        elif abs(corr - orig) > abs_tol + rel_tol * abs(orig):
            count += 1
    return count


def compute_run_metrics(
    clean_preds: List[int],
    run_preds: List[int],
    targets: List[int],
    clean_accuracy: float,
    telemetry_summary: Dict[str, Any],
    fault_log: List[Dict[str, Any]],
    fault_rate: float,
    config_name: str = "ADAPTIVE",
    harmful_sample_mask: Optional[List[bool]] = None,
    flagged_sample_mask: Optional[List[bool]] = None,
) -> Dict[str, float]:
    """Compute all required metrics for a single experiment run."""
    n = len(targets)
    correct = sum(int(p == y) for p, y in zip(run_preds, targets))
    accuracy = correct / n if n > 0 else 0.0
    accuracy_drop = clean_accuracy - accuracy

    residual_errors = sum(int(p != cp) for p, cp in zip(run_preds, clean_preds))
    residual_error_rate = residual_errors / n if n > 0 else 0.0

    totals = telemetry_summary.get("totals", {})
    detections = int(totals.get("detections", 0))
    corrections = int(totals.get("corrections", 0))

    n_injected = len(fault_log)
    harmful_fault_rate = (
        min(1.0, residual_errors / n_injected) if n_injected > 0 else 0.0
    )

    if config_name == "NONE":
        detection_coverage = 0.0
    elif fault_rate <= 0.0:
        detection_coverage = 1.0
    elif harmful_sample_mask is not None and flagged_sample_mask is not None:
        n_harmful = sum(int(h) for h in harmful_sample_mask)
        if n_harmful == 0:
            detection_coverage = 1.0
        else:
            flagged_harmful = sum(
                int(h and f) for h, f in zip(harmful_sample_mask, flagged_sample_mask)
            )
            detection_coverage = flagged_harmful / n_harmful
    else:
        meaningful = count_meaningful_faults(fault_log)
        detection_coverage = min(1.0, detections / meaningful) if meaningful > 0 else 1.0

    false_positive_rate = (detections / n if n > 0 else 0.0) if fault_rate <= 0.0 else 0.0
    correction_rate = corrections / detections if detections > 0 else 0.0
    mean_simulated_cost = float(telemetry_summary.get("mean_simulated_cost", 0.0))
    total_wall_s = float(telemetry_summary.get("total_wall_time_s", 0.0))
    mean_wall_latency_ms = (total_wall_s / n) * 1000.0 if n > 0 else 0.0
    acc_per_cost = accuracy / mean_simulated_cost if mean_simulated_cost > 0 else 0.0

    return {
        "accuracy": accuracy,
        "accuracy_drop": accuracy_drop,
        "detection_coverage": detection_coverage,
        "harmful_fault_rate": harmful_fault_rate,
        "false_positive_rate": false_positive_rate,
        "correction_rate": correction_rate,
        "mean_simulated_cost": mean_simulated_cost,
        "accuracy_per_unit_cost": acc_per_cost,
        "mean_wall_clock_latency_ms": mean_wall_latency_ms,
        "residual_error_rate": residual_error_rate,
        "detections": float(detections),
        "corrections": float(corrections),
        "n_injected_faults": float(n_injected),
    }
