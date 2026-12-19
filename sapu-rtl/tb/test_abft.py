"""cocotb testbench for abft_checker.sv: 2000 clean tiles + 32-bit single-bit detection."""

import os
from pathlib import Path
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from golden import compute_checksums, int8_matmul


@cocotb.test()
async def test_abft_2000_clean_and_32bit_detection(dut):
    rng = np.random.default_rng(1234)
    N = 8
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.start_check.value = 0
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # 2000 clean tiles including extreme -128 and +127 tiles
    for idx in range(2000):
        if idx == 0:
            a = np.full((N, 16), -128, dtype=np.int8)
            b = np.full((16, N), -128, dtype=np.int8)
        elif idx == 1:
            a = np.full((N, 16), 127, dtype=np.int8)
            b = np.full((16, N), 127, dtype=np.int8)
        else:
            k = int(rng.integers(1, 33))
            a = rng.integers(-128, 128, size=(N, k), dtype=np.int8)
            b = rng.integers(-128, 128, size=(k, N), dtype=np.int8)

        c_ref = int8_matmul(a, b)
        rowsum_exp, colsum_exp = compute_checksums(a, b)

        for r in range(N):
            for c in range(N):
                dut.c_mat[r][c].value = int(c_ref[r, c])
            dut.rowsum_expected[r].value = int(rowsum_exp[r])
            dut.colsum_expected[r].value = int(colsum_exp[r])

        dut.start_check.value = 1
        await RisingEdge(dut.clk)
        dut.start_check.value = 0
        while int(dut.check_done.value) == 0:
            await RisingEdge(dut.clk)

        assert int(dut.row_mismatch.value) == 0
        assert int(dut.col_mismatch.value) == 0

    # 100% detection across all 32 accumulator bit positions
    a = rng.integers(-128, 128, size=(N, 8), dtype=np.int8)
    b = rng.integers(-128, 128, size=(8, N), dtype=np.int8)
    c_clean = int8_matmul(a, b)
    rowsum_exp, colsum_exp = compute_checksums(a, b)

    for bit in range(32):
        r_t = int(rng.integers(0, N))
        c_t = int(rng.integers(0, N))
        c_bad = c_clean.copy()
        c_bad[r_t, c_t] = np.int32(int(c_bad[r_t, c_t]) ^ (1 << bit))

        for r in range(N):
            for c in range(N):
                dut.c_mat[r][c].value = int(c_bad[r, c])
            dut.rowsum_expected[r].value = int(rowsum_exp[r])
            dut.colsum_expected[r].value = int(colsum_exp[r])

        dut.start_check.value = 1
        await RisingEdge(dut.clk)
        dut.start_check.value = 0
        while int(dut.check_done.value) == 0:
            await RisingEdge(dut.clk)

        assert int(dut.row_mismatch.value) == (1 << r_t)
        assert int(dut.col_mismatch.value) == (1 << c_t)


def test_abft():
    from cocotb_test.simulator import run
    rtl_dir = Path(__file__).resolve().parent.parent / "rtl"
    run(
        verilog_sources=[str(rtl_dir / "sapu_pkg.sv"), str(rtl_dir / "abft_checker.sv")],
        toplevel="abft_checker",
        module="test_abft",
        simulator=os.environ.get("SIM", "verilator"),
        python_search=[str(Path(__file__).resolve().parent)],
    )
