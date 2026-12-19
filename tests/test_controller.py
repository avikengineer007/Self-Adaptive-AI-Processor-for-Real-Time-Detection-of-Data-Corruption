"""Tests for AdaptiveController escalation, de-escalation, energy budget, and hysteresis."""

from sapu.controller import AdaptiveController
from sapu.telemetry import TelemetrySnapshot


def test_controller_escalates_and_deescalates_without_oscillation() -> None:
    layers = ["conv1", "conv2", "fc1", "fc2"]
    crit = {"conv1": 0.4, "conv2": 0.3, "fc1": 0.2, "fc2": 0.1}
    ctrl = AdaptiveController(
        layer_names=layers,
        criticality=crit,
        alpha=0.5,
        escalate_threshold=0.05,
        global_escalate_threshold=0.03,
        deescalate_clean_steps=100,
    )
    assert all(m == "BOUNDS" for m in ctrl.plan().values())

    # Inject high fault rate on conv1
    for step in range(4):
        snap = TelemetrySnapshot(
            batch_size=50,
            layer_detections={"conv1": 25, "conv2": 0, "fc1": 0, "fc2": 0},
        )
        ctrl.update(snap, inference_idx=step * 50)
    assert ctrl.plan()["conv1"] in {"ABFT", "ABFT_DMR"}

    # Run clean batches until de-escalation
    for step in range(20):
        snap = TelemetrySnapshot(
            batch_size=50,
            layer_detections={"conv1": 0, "conv2": 0, "fc1": 0, "fc2": 0},
        )
        ctrl.update(snap, inference_idx=200 + step * 50)

    # Should de-escalate back to BOUNDS and stay there without oscillating
    assert ctrl.plan()["conv1"] == "BOUNDS"
    modes_after = []
    for step in range(10):
        snap = TelemetrySnapshot(
            batch_size=50,
            layer_detections={"conv1": 0, "conv2": 0, "fc1": 0, "fc2": 0},
        )
        ctrl.update(snap, inference_idx=1200 + step * 50)
        modes_after.append(ctrl.plan()["conv1"])
    assert all(m == "BOUNDS" for m in modes_after)


def test_controller_respects_energy_budget() -> None:
    layers = ["conv1", "conv2", "fc1", "fc2"]
    crit = {"conv1": 0.5, "conv2": 0.3, "fc1": 0.15, "fc2": 0.05}
    ctrl = AdaptiveController(
        layer_names=layers,
        criticality=crit,
        alpha=0.5,
        escalate_threshold=0.05,
        energy_budget=4.15,  # Tight budget: cannot afford all ABFT (4 * 1.08 = 4.32)
    )
    for step in range(5):
        snap = TelemetrySnapshot(
            batch_size=50,
            layer_detections={"conv1": 10, "conv2": 10, "fc1": 10, "fc2": 10},
        )
        ctrl.update(snap, inference_idx=step * 50)

    plan = ctrl.plan()
    projected = sum(ctrl.costs[m] for m in plan.values())
    assert projected <= 4.15 + 1e-9
    # Least critical layer fc2 should be dropped before conv1
    assert ctrl.costs[plan["fc2"]] <= ctrl.costs[plan["conv1"]]
