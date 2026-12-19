"""Generate PNG plots from results/campaign.csv and results/area.csv."""

import os
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv("results/campaign.csv")

    # 1. Correctness vs fault rate
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for cfg, sub in df.groupby("config"):
        ax.plot(sub["fault_rate"], sub["correctness"] * 100.0, marker="o", label=cfg)
    ax.set_xlabel("Fault Rate (faults / tile)")
    ax.set_ylabel("Bit-Exact Correctness (%)")
    ax.set_title("SAPU-RTL Correctness vs. Fault Rate")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/correctness_vs_fault_rate.png", dpi=150)
    plt.close(fig)

    # 2. Mean cycles per tile vs fault rate
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for cfg, sub in df.groupby("config"):
        ax.plot(sub["fault_rate"], sub["mean_cycles"], marker="s", label=cfg)
    ax.set_xlabel("Fault Rate (faults / tile)")
    ax.set_ylabel("Mean Cycles / Tile")
    ax.set_title("SAPU-RTL Throughput Cost vs. Fault Rate")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/cycles_vs_fault_rate.png", dpi=150)
    plt.close(fig)

    # 3. Area overhead vs N (if area.csv exists)
    if os.path.exists("results/area.csv"):
        adf = pd.read_csv("results/area.csv")
        piv = adf.pivot(index="N", columns="ABFT_EN", values="cells")
        if 0 in piv.columns and 1 in piv.columns:
            overhead = ((piv[1] - piv[0]) / piv[0]) * 100.0
            fig, ax = plt.subplots(figsize=(6, 4))
            overhead.plot(kind="bar", ax=ax)
            ax.set_ylabel("ABFT Area Overhead (%)")
            ax.set_title("ABFT Cell Overhead vs. Array Size N")
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig("results/area_overhead_vs_N.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
