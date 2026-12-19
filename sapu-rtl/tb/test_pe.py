"""cocotb testbench for pe.sv."""

import os
from pathlib import Path
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


@cocotb.test()
async def test_pe_random_macs_and_clear(dut):
    rng = np.random.default_rng(1234)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.clear.value = 0
    dut.valid.value = 0
    dut.a_in.value = 0
    dut.b_in.value = 0
    dut.inj_acc_en.value = 0
    dut.inj_kind.value = 0
    dut.inj_mask.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    acc_ref = 0
    for step in range(200):
        a = int(rng.integers(-128, 128))
        b = int(rng.integers(-128, 128))
        dut.valid.value = 1
        dut.a_in.value = a
        dut.b_in.value = b
        acc_ref += a * b
        await RisingEdge(dut.clk)
        await RisingEdge(dut.clk)
        assert int(dut.acc_out.value.to_signed()) == acc_ref

        if step == 99:
            dut.clear.value = 1
            dut.valid.value = 0
            await RisingEdge(dut.clk)
            await RisingEdge(dut.clk)
            assert int(dut.acc_out.value.to_signed()) == 0
            dut.clear.value = 0
            acc_ref = 0


def test_pe():
    from cocotb_test.simulator import run
    rtl_dir = Path(__file__).resolve().parent.parent / "rtl"
    run(
        verilog_sources=[str(rtl_dir / "pe.sv")],
        toplevel="pe",
        module="test_pe",
        simulator=os.environ.get("SIM", "verilator"),
        python_search=[str(Path(__file__).resolve().parent)],
    )
