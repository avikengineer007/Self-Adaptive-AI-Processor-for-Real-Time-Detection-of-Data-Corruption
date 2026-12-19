"""End-to-end runner for the SAPU simulation, tests, experiments, plots, and acceptance checks."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import Any, Dict, List, Tuple

import pandas as pd
import yaml

from sapu.bounds import profile_bounds
from sapu.controller import AdaptiveController, compute_layer_criticality
from sapu.data import get_dataloaders, set_seed
from sapu.detector import CombinedDetector, train_learned_detector
from sapu.engine import ProtectedModel
from sapu.experiments import run_campaign
from sapu.model import load_or_train_model
from sapu.plots import generate_all_plots


def evaluate_acceptance_checks(
    clean_acc: float,
    is_synthetic: bool,
    pytest_ok: bool,
    df: pd.DataFrame,
    summary: Dict[str, Any],
    results_dir: str,
) -> List[Tuple[str, bool, str]]:
    """Evaluate all 8 acceptance checks and return (name, passed, detail) list."""
    checks: List[Tuple[str, bool, str]] = []

    # 1. Clean accuracy
    thresh = 0.90 if is_synthetic else 0.97
    checks.append(
        (
            "1. Clean accuracy",
            clean_acc >= thresh,
            f"{clean_acc*100:.2f}% (target >= {thresh*100:.0f}%)",
        )
    )

    # 2. Pytest
    checks.append(("2. All pytest tests pass", pytest_ok, "passed" if pytest_ok else "failed"))

    # 3. Protected modes at rate 0 match plain model >= 99.9%
    r0 = df[(df["fault_rate"] == 0.0) & (df["config"] != "NONE")]
    min_match = float((1.0 - r0["residual_error_rate"]).min()) if len(r0) > 0 else 0.0
    checks.append(
        (
            "3. Clean match >= 99.9%",
            min_match >= 0.999,
            f"min match {min_match*100:.2f}%",
        )
    )

    # 4. False-positive rate on clean runs is 0 for ABFT
    abft_r0 = df[(df["fault_rate"] == 0.0) & (df["config"] == "STATIC_ABFT")]
    max_fp = float(abft_r0["false_positive_rate"].max()) if len(abft_r0) > 0 else 1.0
    checks.append(("4. ABFT clean FP rate == 0", max_fp == 0.0, f"FP={max_fp:.6f}"))

    # 5. Exponent-bit faults at rate 1.0
    exp1 = df[(df["bit_position"] == "exponent") & (df["fault_rate"] == 1.0)]
    none_drop = float(exp1[exp1["config"] == "NONE"]["accuracy_drop"].mean())
    abft_drop = float(exp1[exp1["config"] == "STATIC_ABFT"]["accuracy_drop"].mean())
    adap_drop = float(exp1[exp1["config"] == "ADAPTIVE"]["accuracy_drop"].mean())
    c5_ok = (none_drop >= 0.10) and (abft_drop < 0.02) and (adap_drop < 0.02)
    checks.append(
        (
            "5. Exponent rate=1.0 resilience",
            c5_ok,
            f"drop NONE={none_drop*100:.2f}pp, ABFT={abft_drop*100:.2f}pp, ADAPTIVE={adap_drop*100:.2f}pp",
        )
    )

    # 6. Time-varying ADAPTIVE vs STATIC_ABFT (>=10% lower cost, acc within 1pp)
    tv = summary["time_varying"]
    tv_abft_cost = float(tv["STATIC_ABFT"]["mean_simulated_cost"])
    tv_adap_cost = float(tv["ADAPTIVE"]["mean_simulated_cost"])
    tv_abft_acc = float(tv["STATIC_ABFT"]["accuracy"])
    tv_adap_acc = float(tv["ADAPTIVE"]["accuracy"])
    cost_saving = (tv_abft_cost - tv_adap_cost) / tv_abft_cost if tv_abft_cost > 0 else 0.0
    acc_diff = abs(tv_abft_acc - tv_adap_acc)
    c6_ok = (cost_saving >= 0.10) and (acc_diff <= 0.01)
    checks.append(
        (
            "6. Time-varying cost -10% & acc <=1pp",
            c6_ok,
            f"saving={cost_saving*100:.1f}%, acc_diff={acc_diff*100:.2f}pp",
        )
    )

    # 7. ADAPTIVE cost < TMR at every fault rate
    by_rate = df.groupby(["config", "fault_rate"])["mean_simulated_cost"].mean()
    all_lower = True
    max_ratio = 0.0
    for rate in df["fault_rate"].unique():
        c_ad = float(by_rate.loc[("ADAPTIVE", rate)])
        c_tmr = float(by_rate.loc[("TMR", rate)])
        max_ratio = max(max_ratio, c_ad / c_tmr if c_tmr > 0 else 1.0)
        if not (c_ad < c_tmr):
            all_lower = False
    checks.append(
        (
            "7. ADAPTIVE cost < TMR all rates",
            all_lower,
            f"max(ADAPTIVE/TMR)={max_ratio:.3f}",
        )
    )

    # 8. Expected output files exist
    expected_files = [
        "model.pt",
        "bounds.json",
        "criticality.json",
        "campaign.csv",
        "summary.json",
        "telemetry.json",
        "telemetry_events.csv",
        "time_varying.csv",
        "accuracy_vs_fault_rate.png",
        "cost_vs_fault_rate.png",
        "accuracy_vs_cost_pareto.png",
        "pareto_per_rate.png",
        "time_varying_scenario.png",
        "detection_coverage_by_bit_position.png",
        "learned_detector.json",
    ]
    missing = [f for f in expected_files if not os.path.exists(os.path.join(results_dir, f))]
    checks.append(
        (
            "8. All artifacts exist in results/",
            len(missing) == 0,
            "all present" if not missing else f"missing: {missing}",
        )
    )

    ld_path = os.path.join(results_dir, "learned_detector.json")
    ld_ok = os.path.exists(ld_path)
    ld_detail = "missing"
    if ld_ok:
        import json as _json
        with open(ld_path, "r", encoding="utf-8") as _f:
            _ld = _json.load(_f)
        sel = _ld.get("selected_model", "")
        m = _ld.get("models", {}).get(sel, {})
        ld_detail = f"{sel} P={m.get('precision', 0):.3f} R={m.get('recall', 0):.3f} F1={m.get('f1', 0):.3f}"
    checks.append(("9. Learned-detector table written", ld_ok, ld_detail))
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SAPU end-to-end pipeline.")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke test.")
    args = parser.parse_args()

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    device = str(cfg.get("device", "cpu"))
    results_dir = str(cfg["results_dir"])
    os.makedirs(results_dir, exist_ok=True)
    set_seed(seed)

    print("1/7 Loading dataset...")
    train_loader, test_loader, is_synthetic = get_dataloaders(
        data_dir=cfg["data_dir"],
        batch_size=int(cfg["model"]["batch_size"]),
        test_batch_size=int(cfg["experiments"]["batch_size"]),
        seed=seed,
    )

    print("2/7 Loading or training SmallCNN...")
    base_model, clean_acc = load_or_train_model(
        train_loader=train_loader,
        test_loader=test_loader,
        checkpoint_path=cfg["model"]["checkpoint_path"],
        epochs=int(cfg["model"]["epochs"]),
        lr=float(cfg["model"]["lr"]),
        device=device,
    )
    print(f"    Clean test accuracy: {clean_acc*100:.2f}%")

    print("3/7 Profiling activation bounds...")
    bounds = profile_bounds(
        model=base_model,
        loader=train_loader,
        n_batches=int(cfg["bounds"]["n_batches"]),
        margin=float(cfg["bounds"]["margin"]),
        bounds_path=cfg["bounds"]["bounds_path"],
        device=device,
    )

    abft_cfg = cfg["abft"]
    costs_cfg = cfg["costs"]
    ctrl_cfg = cfg["controller"]

    temp_model = ProtectedModel(
        base_model=base_model,
        bounds=bounds,
        eps_rel=float(abft_cfg["eps_rel"]),
        eps_abs=float(abft_cfg["eps_abs"]),
        costs=costs_cfg,
    ).to(device)

    print("4/7 Running layer criticality sweep...")
    crit_samples = 150 if args.quick else int(ctrl_cfg["criticality_samples"])
    criticality = compute_layer_criticality(
        protected_model=temp_model,
        test_loader=test_loader,
        n_samples=crit_samples,
        seed=seed,
        save_path=ctrl_cfg["criticality_path"],
        device=device,
    )

    print("5/7 Evaluating learned detector (LR vs MLP)...")
    trained_ld, det_metrics = train_learned_detector(
        protected_model=temp_model,
        loader=train_loader,
        seed=seed,
        n_batches=10 if args.quick else 40,
        save_path=cfg["detector"]["learned_detector_path"],
        device=device,
    )
    print(
        f"    Best learned detector ({det_metrics.get('selected_model')}): "
        f"P={det_metrics['precision']:.3f}, R={det_metrics['recall']:.3f}, F1={det_metrics['f1']:.3f}"
    )
    learned_model = trained_ld if cfg["detector"].get("learned_detector", False) else None

    print("6/7 Running pytest suite...")
    pt_res = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], check=False)
    pytest_ok = pt_res.returncode == 0

    controller = AdaptiveController(
        layer_names=temp_model.layer_names,
        criticality=criticality,
        alpha=float(ctrl_cfg["alpha"]),
        escalate_threshold=float(ctrl_cfg["escalate_threshold"]),
        global_escalate_threshold=float(ctrl_cfg["global_escalate_threshold"]),
        deescalate_clean_steps=int(ctrl_cfg["deescalate_clean_steps"]),
        energy_budget=ctrl_cfg["energy_budget"],
        costs=costs_cfg,
    )
    detector = CombinedDetector(learned_model=learned_model)
    protected_model = ProtectedModel(
        base_model=base_model,
        bounds=bounds,
        controller=controller,
        detector=detector,
        eps_rel=float(abft_cfg["eps_rel"]),
        eps_abs=float(abft_cfg["eps_abs"]),
        costs=costs_cfg,
    ).to(device)

    print("7/7 Running experiment campaign and generating plots...")
    df, summary = run_campaign(
        protected_model=protected_model,
        test_loader=test_loader,
        cfg=cfg,
        quick=args.quick,
        device=device,
    )
    generate_all_plots(results_dir=results_dir)

    checks = evaluate_acceptance_checks(
        clean_acc=clean_acc,
        is_synthetic=is_synthetic,
        pytest_ok=pytest_ok,
        df=df,
        summary=summary,
        results_dir=results_dir,
    )

    print("\n=== SAPU ACCEPTANCE CHECKS ===")
    print(f"{'Check':<42} | {'Status':<6} | {'Details'}")
    print("-" * 92)
    all_passed = True
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"{name:<42} | {status:<6} | {detail}")

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
