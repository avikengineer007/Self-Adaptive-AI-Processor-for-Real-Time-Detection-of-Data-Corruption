"""End-to-end cocotb testbench for sapu_top.sv through CSR bus + 5000-tile regression."""

import os
from pathlib import Path
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from golden import int8_matmul


async def csr_write(dut, addr: int, data: int) -> None:
    dut.csr_valid.value = 1
    dut.csr_write.value = 1
    dut.csr_addr.value = addr
    dut.csr_wdata.value = data
    await RisingEdge(dut.clk)
    dut.csr_valid.value = 0
    dut.csr_write.value = 0


async def csr_read(dut, addr: int) -> int:
    dut.csr_valid.value = 1
    dut.csr_write.value = 0
    dut.csr_addr.value = addr
    await RisingEdge(dut.clk)
    val = int(dut.csr_rdata.value)
    dut.csr_valid.value = 0
    return val


@cocotb.test()
async def test_top_end_to_end_and_regression(dut):
    rng = np.random.default_rng(1234)
    N = 8
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.csr_valid.value = 0
    dut.csr_write.value = 0
    dut.csr_addr.value = 0
    dut.csr_wdata.value = 0
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # Program CSR: floor=L2 (2), ceiling=L3 (3), escalate=300, hyst=100, clean_target=8
    await csr_write(dut, 0x08, (3 << 4) | (3 << 2) | 2)
    await csr_write(dut, 0x0C, 300)
    await csr_write(dut, 0x10, 100)
    await csr_write(dut, 0x14, 8)
    await csr_write(dut, 0x18, (-1000000) & 0xFFFFFFFF)
    await csr_write(dut, 0x1C, 1000000)

    n_tiles = int(os.environ.get("SAPU_TOP_TILES", "1000"))
    for idx in range(n_tiles):
        k = 8
        a = rng.integers(-128, 128, size=(N, k), dtype=np.int8)
        b = rng.integers(-128, 128, size=(k, N), dtype=np.int8)
        c_ref = int8_matmul(a, b)

        for r in range(N):
            for ki in range(k):
                dut.a_mat[r][ki].value = int(a[r, ki])
        for ki in range(k):
            for c in range(N):
                dut.b_mat[ki][c].value = int(b[ki, c])

        # Inject faults on 20% of tiles (mix of accumulator flip & streaming faults)
        if rng.random() < 0.20:
            r_t = int(rng.integers(0, N))
            c_t = int(rng.integers(0, N))
            cyc = int(rng.integers(0, k + N))
            bit = int(rng.integers(0, 32))
            stream_en = 1 if (idx % 5 == 0) else 0
            cfg = 1 | (r_t << 1) | (c_t << 6) | (cyc << 11) | (1 << 19) | (stream_en << 21)
            await csr_write(dut, 0x3C, cfg)
            await csr_write(dut, 0x40, 1 << bit)
        else:
            await csr_write(dut, 0x3C, 0)

        await csr_write(dut, 0x00, 1 | (k << 2))
        while int(dut.tile_done_out.value) == 0:
            await RisingEdge(dut.clk)

        for r in range(N):
            for c in range(N):
                assert int(dut.c_final[r][c].value.to_signed()) == int(c_ref[r, c])


def test_top():
    from cocotb_test.simulator import run
    rtl_dir = Path(__file__).resolve().parent.parent / "rtl"
    run(
        verilog_sources=[
            str(rtl_dir / "sapu_pkg.sv"),
            str(rtl_dir / "pe.sv"),
            str(rtl_dir / "systolic_array.sv"),
            str(rtl_dir / "abft_encoder.sv"),
            str(rtl_dir / "abft_checker.sv"),
            str(rtl_dir / "abft_corrector.sv"),
            str(rtl_dir / "bounds_unit.sv"),
            str(rtl_dir / "fault_injector.sv"),
            str(rtl_dir / "adaptive_ctrl.sv"),
            str(rtl_dir / "csr.sv"),
            str(rtl_dir / "sapu_top.sv"),
        ],
        toplevel="sapu_top",
        module="test_top",
        simulator=os.environ.get("SIM", "verilator"),
        python_search=[str(Path(__file__).resolve().parent)],
    )
