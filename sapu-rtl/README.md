# SAPU-RTL: Synthesizable Self-Adaptive ABFT Systolic-Array Accelerator

`sapu-rtl` is a synthesizable SystemVerilog-2012 hardware implementation of an INT8 output-stationary systolic-array matrix-multiply accelerator with real-time Algorithm-Based Fault Tolerance (ABFT), bounds clamping, and an adaptive protection controller, verified with `cocotb` + `Verilator` against a bit-exact NumPy golden model.

## Block Diagram (Architecture)

1. **CSR Bus (`csr.sv`)**: Valid/ready register interface configuring tile dimensions (`k_len`), protection thresholds, bounds, and test-only fault injection.
2. **ABFT Encoder (`abft_encoder.sv`)**: Computes widened 16-bit column sums of `A` and row sums of `B` as inputs stream in.
3. **Systolic Array (`systolic_array.sv`, `pe.sv`)**: `(N+1) x (N+1)` output-stationary PE grid (`N=8`, INT8 inputs, INT32 accumulators, 40-bit checksum lanes). The extra row and column compute expected column and row checksums in parallel in `K + 2N - 1` cycles.
4. **ABFT Checker & Corrector (`abft_checker.sv`, `abft_corrector.sv`)**: Compares actual vs. expected row/column sums, classifies `CLEAN`, `CORRECTED`, `CHECKSUM_FAULT`, or `UNCORRECTABLE`, and requests recomputation on multi-bit or streaming-input faults.
5. **Bounds Unit (`bounds_unit.sv`)**: Pipelined 1-element/cycle range clamp with sticky flag and clip counter.
6. **Adaptive Controller (`adaptive_ctrl.sv`)**: 4-level FSM (`L0_OFF`, `L1_BOUNDS`, `L2_ABFT`, `L3_DMR`) driven by a shift-based EWMA fault-rate estimator with hysteresis, floor/ceiling bounds, and energy-budget capping.

## Why Integer ABFT Needs No Tolerance

In the floating-point `sapu` Python model, non-associative rounding requires a relative/absolute tolerance (`eps_rel`, `eps_abs`), which can mask small mantissa corruptions. In `sapu-rtl`, INT8 × INT8 → INT32 accumulation and 40-bit checksums (`CHK_W = 40`) are **exact integer arithmetic** with zero rounding error and zero overflow, so **any** non-zero checksum delta (`row_delta != 0` or `col_delta != 0`) is unambiguously a hardware fault.

## CSR Register Map

| Offset | Name | Description |
|---|---|---|
| `0x00` | `CTRL` | `[0]` start, `[1]` clear_counters, `[9:2]` `k_len`, `[10]` `energy_budget_en`, `[12:11]` `energy_max_level` |
| `0x04` | `STATUS` | `[0]` busy, `[1]` done_sticky, `[3:2]` `current_level`, `[5:4]` `last_abft_status`, `[6]` `bounds_sticky` |
| `0x08` | `PROT_CFG` | `[1:0]` floor, `[3:2]` ceiling, `[7:4]` `decay_shift`, `[8]` `static_mode_en`, `[10:9]` `static_level` |
| `0x0C` | `ESCALATE_THRESH` | `[15:0]` fault-rate escalation threshold |
| `0x10` | `HYSTERESIS` | `[15:0]` de-escalation hysteresis |
| `0x14` | `DEESCALATE_CLEAN` | `[15:0]` consecutive clean tiles before de-escalation |
| `0x18` | `BOUNDS_LO` | `[31:0]` signed lower clamp bound |
| `0x1C` | `BOUNDS_HI` | `[31:0]` signed upper clamp bound |
| `0x20`–`0x34` | `CNT_*` | Counters: `CLEAN`, `CORRECTED`, `UNCORRECTABLE`, `CHECKSUM_FAULT`, `RECOMPUTE`, `BOUNDS_CLIP` |
| `0x38` | `FAULT_EST_LOC` | `[15:0]` `fault_est`, `[19:16]` `last_row`, `[23:20]` `last_col` |
| `0x3C` | `INJ_CFG` | `[0]` enable, `[5:1]` row, `[10:6]` col, `[18:11]` cycle, `[20:19]` kind, `[21]` stream_en |
| `0x40` | `INJ_MASK` | `[31:0]` bit-flip / stuck-at mask |
| `0x44` | `TOTAL_CYCLES` | `[31:0]` cycle count of last completed tile |

## How to Run

```bash
# On Linux / macOS / WSL with Verilator, Yosys, and cocotb installed:
make all      # check-tools -> lint -> test -> synth -> campaign -> acceptance table
make test     # run cocotb + Verilator testbenches
make synth    # run Yosys generic synthesis for N=4, 8, 16

# Reproducible Docker build & run:
docker build -t sapu-rtl .
docker run --rm sapu-rtl
```

## Limitations

- Verified in RTL simulation (`Verilator` + `cocotb`) and generic synthesis (`Yosys`), without physical FPGA place-and-route unless Vivado/nextpnr is installed.
- Single-error ABFT correction per tile; multi-bit or streaming-input faults are detected as `UNCORRECTABLE` and recovered via tile recomputation.
- Behavioural fault injection via `fault_injector.sv` (`INJECT_EN=0` for synthesis); no physical radiation testing.

## Next Steps

- Map INT8 CNN layers (`conv1`, `conv2`, `fc1`, `fc2`) onto `sapu_top` via an im2col DMA engine and tie into `sapu` for end-to-end accuracy studies.
- Run FPGA board bring-up (Artix-7 / ECP5) and integrate SRAM ECC on weight/activation buffers.
