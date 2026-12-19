"""Experiment campaign and time-varying adaptive scenario runner."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from sapu.engine import ProtectedModel
from sapu.faults import FaultInjector
from sapu.metrics import compute_run_metrics

CONFIGS = ["NONE", "BOUNDS_ONLY", "STATIC_ABFT", "TMR", "ADAPTIVE"]


def _collect_dataset_batches(
    loader: DataLoader,
    max_images: int,
    batch_size: int,
    device: str = "cpu",
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Pre-slice `max_images` into fixed-size batches for fast, deterministic evaluation."""
    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    collected = 0
    for x, y in loader:
        take = min(x.size(0), max_images - collected)
        if take <= 0:
            break
        xs.append(x[:take])
        ys.append(y[:take])
        collected += take
        if collected >= max_images:
            break

    all_x = torch.cat(xs, dim=0).to(device)
    all_y = torch.cat(ys, dim=0).to(device)
    batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, all_x.size(0), batch_size):
        batches.append((all_x[start : start + batch_size], all_y[start : start + batch_size]))
    return batches


def run_campaign(
    protected_model: ProtectedModel,
    test_loader: DataLoader,
    cfg: Dict[str, Any],
    quick: bool = False,
    device: str = "cpu",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run the full fault-injection campaign and time-varying scenario."""
    exp_cfg = cfg["experiments"]
    n_images = 200 if quick else int(exp_cfg["n_test_images"])
    batch_size = int(exp_cfg["batch_size"])
    fault_rates = [0.0, 0.2, 1.0] if quick else [float(r) for r in exp_cfg["fault_rates"]]
    fault_kinds = (
        ["bitflip_activation", "bitflip_weight"]
        if quick
        else list(exp_cfg["fault_kinds"])
    )
    bit_positions = list(exp_cfg["bit_positions"])
    seed = int(cfg["seed"])
    results_dir = cfg["results_dir"]
    os.makedirs(results_dir, exist_ok=True)

    batches = _collect_dataset_batches(test_loader, n_images, batch_size, device=device)
    targets: List[int] = []
    for _, yb in batches:
        targets.extend(yb.tolist())

    # Clean reference predictions from plain base_model
    protected_model.base_model.eval()
    clean_preds: List[int] = []
    with torch.no_grad():
        for xb, _ in batches:
            preds = protected_model.base_model(xb).argmax(dim=1)
            clean_preds.extend(preds.tolist())
    clean_acc = sum(int(p == y) for p, y in zip(clean_preds, targets)) / len(targets)

    injector = FaultInjector(seed=seed)
    rows: List[Dict[str, Any]] = []

    combos = [
        (config_name, kind, bit_pos, rate)
        for config_name in CONFIGS
        for kind in fault_kinds
        for bit_pos in bit_positions
        for rate in fault_rates
    ]

    for config_name, kind, bit_pos, rate in tqdm(combos, desc="Campaign", leave=False):
        protected_model.reset_run()
        protected_model.set_static_mode(config_name)
        injector.reset_rng(seed)

        run_preds: List[int] = []
        with injector.active(
            protected_model, rate=rate, kind=kind, bit_position=bit_pos
        ):
            for xb, _ in batches:
                logits = protected_model.predict(xb)
                run_preds.extend(logits.argmax(dim=1).tolist())

        telem_sum = protected_model.telemetry.summary_dict()
        metrics = compute_run_metrics(
            clean_preds=clean_preds,
            run_preds=run_preds,
            targets=targets,
            clean_accuracy=clean_acc,
            telemetry_summary=telem_sum,
            fault_log=injector.fault_log,
            fault_rate=rate,
        )
        row: Dict[str, Any] = {
            "config": config_name,
            "fault_kind": kind,
            "bit_position": bit_pos,
            "fault_rate": rate,
            "n_images": len(targets),
        }
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "campaign.csv"), index=False)

    # Time-varying scenario: ADAPTIVE vs STATIC_ABFT
    tv_summary = run_time_varying_scenario(
        protected_model=protected_model,
        batches=batches,
        cfg=cfg,
        quick=quick,
    )

    # Dump final telemetry from ADAPTIVE time-varying run
    summary = {
        "clean_accuracy": clean_acc,
        "n_test_images": len(targets),
        "campaign_by_config": df.groupby("config")[
            ["accuracy", "mean_simulated_cost", "detection_coverage", "residual_error_rate"]
        ]
        .mean()
        .to_dict(orient="index"),
        "time_varying": tv_summary,
    }
    with open(os.path.join(results_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return df, summary


def run_time_varying_scenario(
    protected_model: ProtectedModel,
    batches: List[Tuple[torch.Tensor, torch.Tensor]],
    cfg: Dict[str, Any],
    quick: bool = False,
) -> Dict[str, Any]:
    """Run 2000-inference (or 600 in quick mode) time-varying fault rate scenario."""
    tv_cfg = cfg["experiments"]["time_varying"]
    total_inf = 600 if quick else int(tv_cfg["total_inferences"])
    p1_end = 200 if quick else int(tv_cfg["phase1_end"])
    p2_end = 400 if quick else int(tv_cfg["phase2_end"])
    high_rate = float(tv_cfg["high_rate"])
    seed = int(cfg["seed"])
    results_dir = cfg["results_dir"]

    batch_size = batches[0][0].size(0)
    n_steps = max(1, total_inf // batch_size)
    injector = FaultInjector(seed=seed)

    results: Dict[str, Dict[str, float]] = {}
    trace_rows: List[Dict[str, Any]] = []

    for mode_name in ["STATIC_ABFT", "ADAPTIVE"]:
        protected_model.reset_run()
        protected_model.set_static_mode(mode_name)
        injector.reset_rng(seed)

        correct = 0
        total = 0
        recent_acc: List[float] = []

        for step in range(n_steps):
            inf_idx = step * batch_size
            if inf_idx < p1_end:
                rate = 0.0
            elif inf_idx < p2_end:
                rate = high_rate
            else:
                rate = 0.0

            xb, yb = batches[step % len(batches)]
            with injector.active(
                protected_model,
                rate=rate,
                kind="bitflip_activation",
                bit_position="exponent",
            ):
                logits = protected_model.predict(xb)

            preds = logits.argmax(dim=1)
            batch_acc = float((preds == yb).float().mean().item())
            correct += int((preds == yb).sum().item())
            total += int(yb.size(0))
            recent_acc.append(batch_acc)
            rolling = sum(recent_acc[-5:]) / len(recent_acc[-5:])

            plan = (
                protected_model.controller.plan()
                if mode_name == "ADAPTIVE"
                else {n: "ABFT" for n in protected_model.layer_names}
            )
            if mode_name == "ADAPTIVE":
                trace_row: Dict[str, Any] = {
                    "inference_idx": inf_idx + batch_size,
                    "fault_rate": rate,
                    "batch_accuracy": batch_acc,
                    "rolling_accuracy": rolling,
                }
                for lname, lmode in plan.items():
                    trace_row[f"mode_{lname}"] = lmode
                trace_rows.append(trace_row)

        if mode_name == "ADAPTIVE":
            protected_model.telemetry.dump(
                json_path=os.path.join(results_dir, "telemetry.json"),
                csv_path=os.path.join(results_dir, "telemetry_events.csv"),
            )

        telem = protected_model.telemetry.summary_dict()
        results[mode_name] = {
            "accuracy": correct / total if total > 0 else 0.0,
            "mean_simulated_cost": float(telem["mean_simulated_cost"]),
            "total_inferences": float(total),
        }

    pd.DataFrame(trace_rows).to_csv(
        os.path.join(results_dir, "time_varying.csv"), index=False
    )
    return results
