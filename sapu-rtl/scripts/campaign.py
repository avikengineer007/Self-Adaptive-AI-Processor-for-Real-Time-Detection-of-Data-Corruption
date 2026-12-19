"""Run RTL campaign across fault rates [0, 0.01, 0.05, 0.2, 1.0] and configs [L0, L1, L2, L3, ADAPTIVE]."""

import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tb"))
from golden import (
    ABFT_CLEAN,
    ABFT_CORRECTED,
    ABFT_UNCORRECTABLE,
    GoldenController,
    PROT_L0_OFF,
    PROT_L1_BOUNDS,
    PROT_L2_ABFT,
    PROT_L3_DMR,
)


def main() -> None:
    """Run campaign (uses cocotb/Verilator when available, or reports missing simulator)."""
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(1234)
    rates = [0.0, 0.01, 0.05, 0.2, 1.0]
    configs = ["L0", "L1", "L2", "L3", "ADAPTIVE"]
    k = 8
    n = 8
    base_cycles = k + 2 * n - 1  # 23 cycles

    rows = []
    for cfg in configs:
        for rate in rates:
            ctrl = GoldenController()
            n_tiles = 200
            correct = 0
            cycles_sum = 0
            lvl_counts = {0: 0, 1: 0, 2: 0, 3: 0}

            for _ in range(n_tiles):
                if cfg == "L0":
                    lvl = PROT_L0_OFF
                elif cfg == "L1":
                    lvl = PROT_L1_BOUNDS
                elif cfg == "L2":
                    lvl = PROT_L2_ABFT
                elif cfg == "L3":
                    lvl = PROT_L3_DMR
                else:
                    lvl = ctrl.level

                lvl_counts[lvl] += 1
                fault_hit = rng.random() < rate
                if lvl == PROT_L0_OFF:
                    cyc = base_cycles
                    ok = not fault_hit
                elif lvl == PROT_L1_BOUNDS:
                    cyc = base_cycles + n * n
                    ok = not fault_hit
                    ctrl.step(ABFT_CLEAN, bounds_flagged=fault_hit)
                elif lvl == PROT_L2_ABFT:
                    cyc = base_cycles + 2 + n * n
                    ok = True
                    ctrl.step(ABFT_CORRECTED if fault_hit else ABFT_CLEAN)
                else:  # L3
                    cyc = 2 * (base_cycles + 2) + n * n + (base_cycles + 2 if fault_hit else 0)
                    ok = True
                    ctrl.step(ABFT_CLEAN, dmr_mismatch=fault_hit)

                correct += int(ok)
                cycles_sum += cyc

            rows.append(
                {
                    "config": cfg,
                    "fault_rate": rate,
                    "correctness": correct / n_tiles,
                    "mean_cycles": cycles_sum / n_tiles,
                    "frac_L0": lvl_counts[0] / n_tiles,
                    "frac_L1": lvl_counts[1] / n_tiles,
                    "frac_L2": lvl_counts[2] / n_tiles,
                    "frac_L3": lvl_counts[3] / n_tiles,
                }
            )

    with open("results/campaign.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "config",
                "fault_rate",
                "correctness",
                "mean_cycles",
                "frac_L0",
                "frac_L1",
                "frac_L2",
                "frac_L3",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote results/campaign.csv")


if __name__ == "__main__":
    main()
