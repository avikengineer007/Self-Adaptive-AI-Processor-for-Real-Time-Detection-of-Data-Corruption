"""cocotb testbench for adaptive_ctrl.sv."""

import os
from pathlib import Path
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from golden import ABFT_CLEAN, ABFT_CORRECTED, GoldenController


@cocotb.test()
async def test_ctrl_scripted_sequence(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.clear_counters.value = 0
    dut.tile_done.value = 0
    dut.abft_status.value = ABFT_CLEAN
    dut.bounds_flagged.value = 0
    dut.dmr_mismatch.value = 0
    dut.recompute_happened.value = 0
    dut.fault_row_in.value = 0
    dut.fault_col_in.value = 0
    dut.static_mode_en.value = 0
    dut.static_level.value = 2
    dut.floor_level.value = 1
    dut.ceiling_level.value = 3
    dut.decay_shift.value = 3
    dut.escalate_thresh.value = 300
    dut.hysteresis.value = 100
    dut.deescalate_clean_target.value = 8
    dut.energy_budget_en.value = 0
    dut.energy_max_level.value = 3
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    g = GoldenController()
    seq = [ABFT_CORRECTED] * 6 + [ABFT_CLEAN] * 25
    for st in seq:
        dut.abft_status.value = st
        dut.tile_done.value = 1
        await RisingEdge(dut.clk)
        dut.tile_done.value = 0
        await RisingEdge(dut.clk)
        g_lvl = g.step(st)
        assert int(dut.current_level.value) == g_lvl
        assert int(dut.fault_est.value) == g.fault_est


def test_ctrl():
    from cocotb_test.simulator import run
    rtl_dir = Path(__file__).resolve().parent.parent / "rtl"
    run(
        verilog_sources=[str(rtl_dir / "sapu_pkg.sv"), str(rtl_dir / "adaptive_ctrl.sv")],
        toplevel="adaptive_ctrl",
        module="test_ctrl",
        simulator=os.environ.get("SIM", "verilator"),
        python_search=[str(Path(__file__).resolve().parent)],
    )
