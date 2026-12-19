"""Experiment campaign, time-varying, and mostly-clean scenario runner."""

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
from sapu.metrics import METRIC_DEFINITIONS, compute_run_metrics

CONFIGS = ["NONE", "BOUNDS_ONLY", "STATIC_ABFT", "TMR", "TMR_CLASS_VOTE", "ADAPTIVE"]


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
    """Run the full fault-injection campaign, time-varying, and mostly-clean scenarios."""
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

    # Clean reference logits and predictions from plain base_model
    protected_model.base_model.eval()
    clean_logits_list: List[torch.Tensor] = []
    with torch.no_grad():
        for xb, _ in batches:
            clean_logits_list.append(protected_model.base_model(xb))
    clean_logits = torch.cat(clean_logits_list, dim=0)
    clean_preds: List[int] = clean_logits.argmax(dim=1).tolist()
    clean_acc = sum(int(p == y) for p, y in zip(clean_preds, targets)) / len(targets)

    injector = FaultInjector(seed=seed)
    rows: List[Dict[str, Any]] = []
    harmful_masks: Dict[Tuple[str, str, float], List[bool]] = {}

    combos = [
        (config_name, kind, bit_pos, rate)
        for kind in fault_kinds
        for bit_pos in bit_positions
        for rate in fault_rates
        for config_name in CONFIGS
    ]

    for config_name, kind, bit_pos, rate in tqdm(combos, desc="Campaign", leave=False):
        protected_model.reset_run()
        protected_model.set_static_mode(config_name)
        injector.reset_rng(seed)

        run_logits_list: List[torch.Tensor] = []
        flagged_list: List[bool] = []
        with injector.active(
            protected_model, rate=rate, kind=kind, bit_position=bit_pos
        ):
            for xb, _ in batches:
                logits = protected_model.predict(xb)
                run_logits_list.append(logits)
                if protected_model.last_batch_flagged is not None:
                    flagged_list.extend(protected_model.last_batch_flagged.tolist())
                else:
                    flagged_list.extend([False] * int(xb.size(0)))

        run_logits = torch.cat(run_logits_list, dim=0)
        run_preds = run_logits.argmax(dim=1).tolist()

        key = (kind, bit_pos, rate)
        if config_name == "NONE":
            diff = (run_logits - clean_logits).abs().amax(dim=1)
            bad = (diff > 1e-3) | torch.isnan(run_logits).any(dim=1) | torch.isinf(run_logits).any(dim=1)
            harmful_masks[key] = bad.tolist()

        telem_sum = protected_model.telemetry.summary_dict()
        metrics = compute_run_metrics(
            clean_preds=clean_preds,
            run_preds=run_preds,
            targets=targets,
            clean_accuracy=clean_acc,
            telemetry_summary=telem_sum,
            fault_log=injector.fault_log,
            fault_rate=rate,
            config_name=config_name,
            harmful_sample_mask=harmful_masks.get(key),
            flagged_sample_mask=flagged_list,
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

    # Time-varying scenario (600 clean -> 600 rate 2.0 -> 800 clean)
    tv_summary = _run_schedule_scenario(
        protected_model=protected_model,
        batches=batches,
        total_inf=600 if quick else int(exp_cfg["time_varying"]["total_inferences"]),
        fault_start=200 if quick else int(exp_cfg["time_varying"]["phase1_end"]),
        fault_end=400 if quick else int(exp_cfg["time_varying"]["phase2_end"]),
        high_rate=float(exp_cfg["time_varying"]["high_rate"]),
        seed=seed,
        results_dir=results_dir,
        dump_trace=True,
    )

    # Mostly-clean scenario (90% clean, 10% rate 2.0)
    mc_cfg = exp_cfg["mostly_clean"]
    mc_summary = _run_schedule_scenario(
        protected_model=protected_model,
        batches=batches,
        total_inf=600 if quick else int(mc_cfg["total_inferences"]),
        fault_start=270 if quick else int(mc_cfg["fault_start"]),
        fault_end=330 if quick else int(mc_cfg["fault_end"]),
        high_rate=float(mc_cfg["high_rate"]),
        seed=seed,
        results_dir=results_dir,
        dump_trace=False,
    )

    per_rate = (
        df.groupby(["config", "fault_rate"])[
            ["accuracy", "mean_simulated_cost", "accuracy_per_unit_cost", "detection_coverage"]
        ]
        .mean()
        .reset_index()
        .to_dict(orient="records")
    )

    summary = {
        "clean_accuracy": clean_acc,
        "n_test_images": len(targets),
        "metric_definitions": METRIC_DEFINITIONS,
        "campaign_by_config": df.groupby("config")[
            [
                "accuracy",
                "mean_simulated_cost",
                "accuracy_per_unit_cost",
                "detection_coverage",
                "harmful_fault_rate",
                "residual_error_rate",
            ]
        ]
        .mean()
        .to_dict(orient="index"),
        "campaign_by_rate": per_rate,
        "time_varying": tv_summary,
        "mostly_clean": mc_summary,
    }
    with open(os.path.join(results_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return df, summary


def _run_schedule_scenario(
    protected_model: ProtectedModel,
    batches: List[Tuple[torch.Tensor, torch.Tensor]],
    total_inf: int,
    fault_start: int,
    fault_end: int,
    high_rate: float,
    seed: int,
    results_dir: str,
    dump_trace: bool,
) -> Dict[str, Any]:
    """Run scheduled fault-rate scenario for STATIC_ABFT vs ADAPTIVE."""
    batch_size = batches[0][0].size(0)
    n_steps = max(1, total_inf // batch_size)
    injector = FaultInjector(seed=seed)

    results: Dict[str, Any] = {}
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
            rate = high_rate if (fault_start <= inf_idx < fault_end) else 0.0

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

            if dump_trace and mode_name == "ADAPTIVE":
                plan = protected_model.controller.plan()
                trace_row: Dict[str, Any] = {
                    "inference_idx": inf_idx + batch_size,
                    "fault_rate": rate,
                    "batch_accuracy": batch_acc,
                    "rolling_accuracy": rolling,
                }
                for lname, lmode in plan.items():
                    trace_row[f"mode_{lname}"] = lmode
                trace_rows.append(trace_row)

        if dump_trace and mode_name == "ADAPTIVE":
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

    c_abft = results["STATIC_ABFT"]["mean_simulated_cost"]
    c_adap = results["ADAPTIVE"]["mean_simulated_cost"]
    results["cost_saving_fraction"] = (c_abft - c_adap) / c_abft if c_abft > 0 else 0.0

    if dump_trace:
        pd.DataFrame(trace_rows).to_csv(
            os.path.join(results_dir, "time_varying.csv"), index=False
        )
    return results
