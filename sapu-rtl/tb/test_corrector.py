"""cocotb testbench for abft_corrector.sv."""

import os
from pathlib import Path
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from golden import (
    ABFT_CHECKSUM_FAULT,
    ABFT_CORRECTED,
    ABFT_UNCORRECTABLE,
    abft_check_and_correct,
    compute_checksums,
    int8_matmul,
)


@cocotb.test()
async def test_corrector_single_double_checksum(dut):
    rng = np.random.default_rng(1234)
    N = 8
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.valid_in.value = 0
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    a = rng.integers(-128, 128, size=(N, 8), dtype=np.int8)
    b = rng.integers(-128, 128, size=(8, N), dtype=np.int8)
    c_clean = int8_matmul(a, b)
    rowsum_exp, colsum_exp = compute_checksums(a, b)

    async def drive_case(c_bad, r_exp, c_exp):
        g = abft_check_and_correct(c_bad, r_exp, c_exp)
        r_mask = sum((1 << i) for i in range(N) if g.row_mismatch[i])
        c_mask = sum((1 << i) for i in range(N) if g.col_mismatch[i])
        r_act = c_bad.astype(np.int64).sum(axis=1)
        c_act = c_bad.astype(np.int64).sum(axis=0)
        for r in range(N):
            for c in range(N):
                dut.c_in[r][c].value = int(c_bad[r, c])
            dut.row_delta[r].value = int(r_act[r] - r_exp[r])
            dut.col_delta[r].value = int(c_act[r] - c_exp[r])
        dut.row_mismatch.value = r_mask
        dut.col_mismatch.value = c_mask
        dut.valid_in.value = 1
        await RisingEdge(dut.clk)
        dut.valid_in.value = 0
        await RisingEdge(dut.clk)
        assert int(dut.status.value) == g.status
        for r in range(N):
            for c in range(N):
                assert int(dut.c_out[r][c].value.to_signed()) == int(g.c_out[r, c])
        return g

    # 1. Single accumulator fault -> CORRECTED to golden C
    c_single = c_clean.copy()
    c_single[2, 5] += 12345
    g1 = await drive_case(c_single, rowsum_exp, colsum_exp)
    assert g1.status == ABFT_CORRECTED
    assert np.array_equal(g1.c_out, c_clean)

    # 2. Double fault -> UNCORRECTABLE
    c_double = c_clean.copy()
    c_double[1, 1] += 100
    c_double[6, 4] -= 200
    g2 = await drive_case(c_double, rowsum_exp, colsum_exp)
    assert g2.status == ABFT_UNCORRECTABLE

    # 3. Checksum-lane fault -> CHECKSUM_FAULT, C untouched
    rowsum_bad = rowsum_exp.copy()
    rowsum_bad[3] += 777
    g3 = await drive_case(c_clean, rowsum_bad, colsum_exp)
    assert g3.status == ABFT_CHECKSUM_FAULT
    assert np.array_equal(g3.c_out, c_clean)


def test_corrector():
    from cocotb_test.simulator import run
    rtl_dir = Path(__file__).resolve().parent.parent / "rtl"
    run(
        verilog_sources=[str(rtl_dir / "sapu_pkg.sv"), str(rtl_dir / "abft_corrector.sv")],
        toplevel="abft_corrector",
        module="test_corrector",
        simulator=os.environ.get("SIM", "verilator"),
        python_search=[str(Path(__file__).resolve().parent)],
    )
