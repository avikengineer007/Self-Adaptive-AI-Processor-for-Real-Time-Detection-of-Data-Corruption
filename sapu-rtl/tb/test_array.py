"""cocotb testbench for systolic_array.sv (200 random tiles, latency K + 2N - 1)."""

import os
from pathlib import Path
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from golden import compute_checksums, int8_matmul


@cocotb.test()
async def test_systolic_array_200_tiles(dut):
    rng = np.random.default_rng(1234)
    N = 8
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.start.value = 0
    dut.k_len.value = 8
    dut.inj_active.value = 0
    dut.inj_row.value = 0
    dut.inj_col.value = 0
    dut.inj_cycle.value = 0
    dut.inj_kind.value = 0
    dut.inj_mask.value = 0
    dut.inj_stream_en.value = 0
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    for _ in range(200):
        k = int(rng.integers(1, 65))
        a = rng.integers(-128, 128, size=(N, k), dtype=np.int8)
        b = rng.integers(-128, 128, size=(k, N), dtype=np.int8)
        rowsum_exp, colsum_exp = compute_checksums(a, b)
        c_ref = int8_matmul(a, b)

        for r in range(N):
            for ki in range(k):
                dut.a_mat[r][ki].value = int(a[r, ki])
        for ki in range(k):
            for c in range(N):
                dut.b_mat[ki][c].value = int(b[ki, c])
            dut.a_colsum_vec[ki].value = int(a[:, ki].astype(np.int32).sum())
            dut.b_rowsum_vec[ki].value = int(b[ki, :].astype(np.int32).sum())

        dut.k_len.value = k
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0

        cycles = 0
        while int(dut.done.value) == 0:
            await RisingEdge(dut.clk)
            cycles += 1
            assert cycles <= k + 2 * N + 2

        assert cycles == k + 2 * N - 1

        for r in range(N):
            for c in range(N):
                assert int(dut.c_mat[r][c].value.to_signed()) == int(c_ref[r, c])
            assert int(dut.rowsum_expected[r].value.to_signed()) == int(rowsum_exp[r])
            assert int(dut.colsum_expected[r].value.to_signed()) == int(colsum_exp[r])


def test_array():
    from cocotb_test.simulator import run
    rtl_dir = Path(__file__).resolve().parent.parent / "rtl"
    run(
        verilog_sources=[
            str(rtl_dir / "sapu_pkg.sv"),
            str(rtl_dir / "pe.sv"),
            str(rtl_dir / "systolic_array.sv"),
        ],
        toplevel="systolic_array",
        module="test_array",
        simulator=os.environ.get("SIM", "verilator"),
        python_search=[str(Path(__file__).resolve().parent)],
    )
