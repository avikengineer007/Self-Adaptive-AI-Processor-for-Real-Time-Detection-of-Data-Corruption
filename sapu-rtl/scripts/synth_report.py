"""Run Yosys generic synthesis for N in {4, 8, 16} with ABFT off/on and write results/area.csv."""

import csv
import os
import re
import shutil
import subprocess


def parse_yosys_stat(output: str) -> dict:
    cells = 0
    luts_eq = 0
    m = re.search(r"Number of cells:\s+(\d+)", output)
    if m:
        cells = int(m.group(1))
    # Approximate LUT-equivalents from standard Yosys generic gates
    for gate in ["$_AND_", "$_OR_", "$_XOR_", "$_MUX_", "$_DFF_"]:
        for cnt in re.findall(rf"{re.escape(gate)}\w*\s+(\d+)", output):
            luts_eq += int(cnt)
    return {"cells": cells, "lut_equiv": max(luts_eq, cells // 2)}


def run_synth() -> None:
    os.makedirs("results", exist_ok=True)
    if shutil.which("yosys") is None:
        print("NOTE: yosys not found; skipping synthesis.")
        return

    rows = []
    for n in [4, 8, 16]:
        for abft_en in [0, 1]:
            cmd_str = (
                f"read_verilog -sv rtl/sapu_pkg.sv rtl/pe.sv rtl/systolic_array.sv "
                f"rtl/abft_encoder.sv rtl/abft_checker.sv rtl/abft_corrector.sv "
                f"rtl/bounds_unit.sv rtl/fault_injector.sv rtl/adaptive_ctrl.sv "
                f"rtl/csr.sv rtl/sapu_top.sv; "
                f"chparam -set N {n} -set ABFT_EN {abft_en} -set INJECT_EN 0 sapu_top; "
                f"hierarchy -check -top sapu_top; proc; opt; techmap; opt; stat"
            )
            res = subprocess.run(["yosys", "-p", cmd_str], capture_output=True, text=True, check=True)
            stats = parse_yosys_stat(res.stdout)
            rows.append({"N": n, "ABFT_EN": abft_en, **stats})

    with open("results/area.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["N", "ABFT_EN", "cells", "lut_equiv"])
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote results/area.csv")

    if shutil.which("vivado") is None and shutil.which("nextpnr-ice40") is None:
        print("NOTE: Vivado / nextpnr not installed; skipping FPGA place-and-route.")


if __name__ == "__main__":
    run_synth()
