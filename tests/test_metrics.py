"""Hand-made unit tests for detection_coverage and harmful_fault_rate metrics."""

from sapu.metrics import compute_run_metrics


def test_metrics_coverage_and_harmful_rate() -> None:
    clean_preds = [0, 1, 2, 3]
    targets = [0, 1, 2, 3]
    # 2 harmful samples (indices 0 and 2)
    harmful_mask = [True, False, True, False]
    # Detector flagged index 0 only -> 1/2 = 0.5 coverage
    flagged_mask = [True, True, False, False]
    fault_log = [
        {"original_value": 1.0, "corrupted_value": 10.0},
        {"original_value": 0.5, "corrupted_value": 0.500001},
        {"original_value": 2.0, "corrupted_value": 50.0},
        {"original_value": 1.0, "corrupted_value": 1.000001},
    ]
    telem = {"totals": {"detections": 2, "corrections": 1}, "mean_simulated_cost": 5.0, "total_wall_time_s": 0.04}

    # Case 1: Protected mode with 1 prediction error out of 4 injected faults -> harmful_fault_rate = 0.25
    m = compute_run_metrics(
        clean_preds=clean_preds,
        run_preds=[0, 1, 9, 3],
        targets=targets,
        clean_accuracy=1.0,
        telemetry_summary=telem,
        fault_log=fault_log,
        fault_rate=1.0,
        config_name="STATIC_ABFT",
        harmful_sample_mask=harmful_mask,
        flagged_sample_mask=flagged_mask,
    )
    assert m["detection_coverage"] == 0.5
    assert m["harmful_fault_rate"] == 0.25
    assert m["accuracy_per_unit_cost"] == 0.75 / 5.0

    # Case 2: NONE must always have detection_coverage == 0.0
    m_none = compute_run_metrics(
        clean_preds=clean_preds,
        run_preds=[9, 1, 9, 3],
        targets=targets,
        clean_accuracy=1.0,
        telemetry_summary={"totals": {"detections": 0, "corrections": 0}, "mean_simulated_cost": 4.0, "total_wall_time_s": 0.02},
        fault_log=fault_log,
        fault_rate=1.0,
        config_name="NONE",
        harmful_sample_mask=harmful_mask,
        flagged_sample_mask=[False, False, False, False],
    )
    assert m_none["detection_coverage"] == 0.0
    assert m_none["harmful_fault_rate"] == 0.5
