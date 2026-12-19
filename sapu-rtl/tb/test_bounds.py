"""cocotb testbench for bounds_unit.sv."""

import os
from pathlib import Path
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from golden import bounds_clamp


@cocotb.test()
async def test_bounds_clamp_and_flag(dut):
    rng = np.random.default_rng(1234)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.clear_sticky.value = 0
    dut.en.value = 1
    dut.valid_in.value = 0
    dut.lo.value = -500
    dut.hi.value = 500
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    vals = rng.integers(-1000, 1000, size=50, dtype=np.int32)
    clamped_ref, mask_ref = bounds_clamp(vals, -500, 500, en=True)
    clips = 0

    for i, v in enumerate(vals):
        dut.valid_in.value = 1
        dut.data_in.value = int(v)
        await RisingEdge(dut.clk)
        await RisingEdge(dut.clk)
        assert int(dut.data_out.value.to_signed()) == int(clamped_ref[i])
        assert int(dut.flagged_out.value) == int(mask_ref[i])
        if mask_ref[i]:
            clips += 1
        assert int(dut.clip_count.value) == clips


def test_bounds():
    from cocotb_test.simulator import run
    rtl_dir = Path(__file__).resolve().parent.parent / "rtl"
    run(
        verilog_sources=[str(rtl_dir / "sapu_pkg.sv"), str(rtl_dir / "bounds_unit.sv")],
        toplevel="bounds_unit",
        module="test_bounds",
        simulator=os.environ.get("SIM", "verilator"),
        python_search=[str(Path(__file__).resolve().parent)],
    )
