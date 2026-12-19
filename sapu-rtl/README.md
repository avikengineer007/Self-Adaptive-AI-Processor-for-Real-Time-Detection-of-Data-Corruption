# SAPU-RTL: Synthesizable Self-Adaptive ABFT Systolic-Array Accelerator

`sapu-rtl` is a synthesizable SystemVerilog-2012 hardware implementation of an INT8 output-stationary systolic-array matrix-multiply accelerator with real-time Algorithm-Based Fault Tolerance (ABFT), bounds clamping, and an adaptive protection controller, verified against a bit-exact NumPy golden model (`tb/golden.py`).

## Block Diagram (Architecture)

1. **CSR Bus (`csr.sv`)**: Valid/ready register interface configuring tile dimensions (`k_len`), protection thresholds, bounds, and test-only fault injection.
2. **ABFT Encoder (`abft_encoder.sv`)**: Computes widened 16-bit column sums of `A` and row sums of `B` as inputs stream in.
3. **Systolic Array (`systolic_array.sv`, `pe.sv`)**: `(N+1) x (N+1)` output-stationary PE grid (`N=8`, INT8 inputs, INT32 accumulators, `CHK_W=40`-bit checksum lanes). The extra row and column compute expected column and row checksums in parallel in `K + 2N - 1` cycles.
4. **ABFT Checker & Corrector (`abft_checker.sv`, `abft_corrector.sv`)**: Compares actual vs. expected row/column sums, classifies `CLEAN`, `CORRECTED`, `CHECKSUM_FAULT`, or `UNCORRECTABLE`, and requests recomputation on multi-bit or streaming-input faults.
5. **Bounds Unit (`bounds_unit.sv`)**: Pipelined 1-element/cycle range clamp with sticky flag and clip counter.
6. **Adaptive Controller (`adaptive_ctrl.sv`)**: 4-level FSM (`L0_OFF`, `L1_BOUNDS`, `L2_ABFT`, `L3_DMR`) driven by a shift-based EWMA fault-rate estimator with hysteresis, floor/ceiling bounds, and energy-budget capping.

## Why Integer ABFT Needs No Tolerance & `CHK_W=40` Overflow Proof

In `sapu-rtl`, INT8 × INT8 → INT32 accumulation is **exact integer arithmetic** with zero rounding error, so any non-zero checksum delta (`row_delta != 0` or `col_delta != 0`) is unambiguously a hardware fault. To guarantee checksum accumulators never overflow for `N = 8, K_MAX = 64`:
- Maximum magnitude of one INT8 × INT8 product: `128 × 128 = 16,384`.
- Maximum magnitude of one row or column sum of `C` (`N = 8`, `K_MAX = 64`): `8 × 64 × 16,384 = 8,388,608` (`< 2^23`), which fits comfortably inside signed 40-bit `CHK_W = 40` (range `±5.49 × 10^11`).

## How to Run (Docker & WSL2 Routes)

- **Route 1 (Docker, preferred on Windows):**
  ```bash
  docker build -t sapu-rtl .
  docker run --rm -v ${PWD}/results:/workspace/sapu-rtl/results sapu-rtl
  ```
- **Route 2 (Linux / macOS / WSL2 Ubuntu):**
  ```bash
  sudo apt update && sudo apt install -y verilator yosys make g++ python3-pip python3-venv
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  make all
  ```

## Verification Status

| Check | Command | Result | Date |
|---|---|---|---|
| Tool check | `python scripts/check_tools.py` | Missing `verilator`, `yosys`, `make`, `cocotb` on Windows host; `numpy 2.5.4`, `pytest 9.1.1`, `matplotlib 3.11.2` present | 2026-12-19 |
| Golden model tests | `python -m pytest -v tb/test_golden.py` | **PASS** (2/2 passed; 2000 clean FP=0, 32/32 single-bit det+corr) | 2026-12-19 |
| Verilator `-Wall` lint | `make lint` | **NOT RUN** (`verilator` missing; Docker Desktop Linux engine pipe unavailable) | 2026-12-19 |
| cocotb simulation suite | `make test` | **NOT RUN** (`verilator` and `cocotb` missing on Windows host) | 2026-12-19 |
| Yosys synthesis (`N=4,8,16`) | `make synth` | **NOT RUN** (`yosys` missing on Windows host) | 2026-12-19 |
| Campaign model estimate | `python scripts/campaign.py` | **PASS (model estimate)** — `results/campaign.csv` + PNGs generated (`ADAPTIVE` 87.0 cycles vs `L3` 114.0 at rate 0) | 2026-12-19 |

## Limitations

- On this Windows host, `verilator`, `yosys`, `make`, and `cocotb` are not installed and Docker Desktop's Linux engine failed to start, so RTL lint, cocotb simulation, and Yosys synthesis are marked `NOT RUN`.
- Single-error ABFT correction per tile; multi-bit or streaming-input faults are detected as `UNCORRECTABLE` and recovered via tile recomputation.
- Behavioural fault injection (`INJECT_EN=0` for synthesis); no radiation testing; generic synthesis only (no Vivado/nextpnr P&R).
