"""Matplotlib visualization suite for SAPU experiment results."""

from __future__ import annotations

import os
from typing import List

import matplotlib.pyplot as plt
import pandas as pd

MODE_TO_INT = {"OFF": 0, "BOUNDS": 1, "ABFT": 2, "ABFT_DMR": 3}


def generate_all_plots(results_dir: str = "results") -> List[str]:
    """Generate all 5 PNG plots from campaign.csv and time_varying.csv."""
    os.makedirs(results_dir, exist_ok=True)
    campaign_path = os.path.join(results_dir, "campaign.csv")
    tv_path = os.path.join(results_dir, "time_varying.csv")

    df = pd.read_csv(campaign_path)
    tv_df = pd.read_csv(tv_path)
    saved: List[str] = []

    # 1. Accuracy vs fault rate per method
    fig, ax = plt.subplots(figsize=(8, 5))
    grouped = df.groupby(["config", "fault_rate"])["accuracy"].mean().reset_index()
    for cfg_name, sub in grouped.groupby("config"):
        sub = sub.sort_values("fault_rate")
        ax.plot(sub["fault_rate"], sub["accuracy"] * 100.0, marker="o", label=cfg_name)
    ax.set_xlabel("Fault Rate (expected faults / inference)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Inference Accuracy vs. Fault Rate")
    ax.grid(True, alpha=0.3)
    ax.legend()
    p1 = os.path.join(results_dir, "accuracy_vs_fault_rate.png")
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Simulated cost vs fault rate
    fig, ax = plt.subplots(figsize=(8, 5))
    cost_grp = df.groupby(["config", "fault_rate"])["mean_simulated_cost"].mean().reset_index()
    for cfg_name, sub in cost_grp.groupby("config"):
        sub = sub.sort_values("fault_rate")
        ax.plot(sub["fault_rate"], sub["mean_simulated_cost"], marker="s", label=cfg_name)
    ax.set_xlabel("Fault Rate (expected faults / inference)")
    ax.set_ylabel("Mean Simulated Cost (raw-op units)")
    ax.set_title("Simulated Compute Cost vs. Fault Rate")
    ax.grid(True, alpha=0.3)
    ax.legend()
    p2 = os.path.join(results_dir, "cost_vs_fault_rate.png")
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Accuracy vs Cost Pareto scatter
    fig, ax = plt.subplots(figsize=(8, 5))
    pareto = df[df["fault_rate"] > 0].groupby("config")[
        ["mean_simulated_cost", "accuracy"]
    ].mean().reset_index()
    for _, row in pareto.iterrows():
        ax.scatter(row["mean_simulated_cost"], row["accuracy"] * 100.0, s=110, label=row["config"])
        ax.annotate(
            row["config"],
            (row["mean_simulated_cost"], row["accuracy"] * 100.0),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=9,
        )
    ax.set_xlabel("Mean Simulated Cost (raw-op units)")
    ax.set_ylabel("Mean Accuracy Under Faults (%)")
    ax.set_title("Accuracy vs. Cost Pareto Frontier")
    ax.grid(True, alpha=0.3)
    p3 = os.path.join(results_dir, "accuracy_vs_cost_pareto.png")
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Time-varying scenario
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax1.step(tv_df["inference_idx"], tv_df["fault_rate"], where="post", color="crimson")
    ax1.set_ylabel("Fault Rate")
    ax1.set_title("Time-Varying Fault Injection: Adaptive Controller Response")
    ax1.grid(True, alpha=0.3)

    mode_cols = [c for c in tv_df.columns if c.startswith("mode_")]
    for col in mode_cols:
        vals = tv_df[col].map(lambda m: MODE_TO_INT.get(m, 0))
        ax2.step(tv_df["inference_idx"], vals, where="post", label=col.replace("mode_", ""))
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_yticklabels(["OFF", "BOUNDS", "ABFT", "ABFT_DMR"])
    ax2.set_ylabel("Controller Mode")
    ax2.legend(loc="upper right", ncol=2, fontsize=8)
    ax2.grid(True, alpha=0.3)

    ax3.plot(tv_df["inference_idx"], tv_df["rolling_accuracy"] * 100.0, color="navy")
    ax3.set_xlabel("Inference Index")
    ax3.set_ylabel("Rolling Accuracy (%)")
    ax3.set_ylim(0, 105)
    ax3.grid(True, alpha=0.3)

    p4 = os.path.join(results_dir, "time_varying_scenario.png")
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Detection coverage by bit position
    fig, ax = plt.subplots(figsize=(8, 5))
    sub_cov = df[(df["fault_rate"] > 0) & (df["config"] != "NONE")]
    cov_grp = (
        sub_cov.groupby(["config", "bit_position"])["detection_coverage"]
        .mean()
        .unstack("bit_position")
    )
    cov_grp.plot(kind="bar", ax=ax)
    ax.set_ylabel("Mean Detection Coverage")
    ax.set_xlabel("Protection Configuration")
    ax.set_title("Detection Coverage by Bit Position")
    ax.set_ylim(0, 1.1)
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=15)
    p5 = os.path.join(results_dir, "detection_coverage_by_bit_position.png")
    fig.tight_layout()
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Pareto per fault rate (one panel per fault rate)
    rates = sorted(df["fault_rate"].unique())
    fig, axes = plt.subplots(1, len(rates), figsize=(3.8 * len(rates), 4.0), sharey=True)
    if len(rates) == 1:
        axes = [axes]
    for ax, r in zip(axes, rates):
        sub_r = (
            df[df["fault_rate"] == r]
            .groupby("config")[["mean_simulated_cost", "accuracy"]]
            .mean()
            .reset_index()
        )
        for _, row in sub_r.iterrows():
            ax.scatter(row["mean_simulated_cost"], row["accuracy"] * 100.0, s=75)
            ax.annotate(
                row["config"],
                (row["mean_simulated_cost"], row["accuracy"] * 100.0),
                textcoords="offset points",
                xytext=(4, 3),
                fontsize=7,
            )
        ax.set_title(f"rate={r}")
        ax.set_xlabel("Sim. Cost")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle("Accuracy vs. Cost Pareto by Fault Rate")
    p6 = os.path.join(results_dir, "pareto_per_rate.png")
    fig.tight_layout()
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    return saved
