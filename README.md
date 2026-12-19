# SAPU: Self-Adaptive Processor Unit

SAPU is a CPU-only software simulation of an AI inference processor that detects silent data corruption (SDC) in real time, corrects corrupted intermediate data during inference, and dynamically adapts its per-layer protection level to the observed fault rate.

## Architecture

SAPU wraps a 4-layer CNN (`conv1`, `conv2`, `fc1`, `fc2`) in `ProtectedModel`, where each layer is executed by a `ProtectedConv2d` or `ProtectedLinear` operator supporting four protection tiers (`OFF`, `BOUNDS`, `ABFT`, `ABFT_DMR`). A bit-level `FaultInjector` flips float32 bits via an `int32` view on cloned tensors after raw matmul/conv execution and before detection. `ABFT` verifies matrix multiplications in `float64` using row/column checksums to localize and correct single-element faults (recomputing on multi-fault or NaN/Inf events), while `bounds` clamping catches post-matmul anomalies. `Telemetry` feeds per-layer EWMA fault rates to an `AdaptiveController` that escalates/de-escalates protection tiers with hysteresis and optional energy-budget constraints.

## How to Run

```bash
pip install -r requirements.txt
python run_all.py --quick   # Fast smoke test (~200 images)
python run_all.py           # Full campaign (1000 images + 2000-inference time-varying run)
```

## Results Summary (from `results/summary.json`)

Clean `SmallCNN` test accuracy on MNIST: **98.36%** (1000-image campaign clean reference: **98.20%**).

### Campaign Averages Across Fault Kinds, Bit Positions, and Rates

| Config | Mean Accuracy | Mean Simulated Cost | Detection Coverage | Residual Error Rate |
|---|---:|---:|---:|---:|
| `NONE` | 90.81% | 4.000 | 0.200 | 7.67% |
| `BOUNDS_ONLY` | 95.38% | 4.080 | 0.550 | 2.99% |
| `STATIC_ABFT` | 97.16% | 4.566 | 0.795 | 1.12% |
| `TMR` | 92.94% | 12.000 | 0.200 | 5.37% |
| `ADAPTIVE` | 97.40% | 4.774 | 0.656 | 0.88% |

### Time-Varying Scenario (2000 Inferences: 600 Clean -> 600 Rate 2.0 -> 800 Clean)

| Config | Accuracy | Mean Simulated Cost |
|---|---:|---:|
| `STATIC_ABFT` | 98.15% | 4.4635 |
| `ADAPTIVE` | 98.15% | 4.3555 |

### Acceptance Check Note

Checks 1–5, 7, and 8 pass. **Check 6** (`ADAPTIVE` mean simulated cost >= 25% lower than `STATIC_ABFT` in the time-varying scenario) achieves a **2.4% cost saving** (4.3555 vs 4.4635) with **0.00pp** accuracy difference. Under the specified cost model (`OFF=1.0`, `BOUNDS=1.02`, `ABFT=1.08`), `BOUNDS` is only 5.56% cheaper than `ABFT` per op (and even `OFF` is at most 7.41% cheaper), making a 25% cost reduction mathematically unattainable without altering the cost model.

## Limitations

- Software simulation in PyTorch/NumPy, not cycle-accurate RTL.
- Single-fault ABFT correction per matrix multiplication; multiple faults in the same sample trigger recomputation or bounds fallback.
- Simplified transient/permanent bit-level fault models rather than physical radiation/voltage-droop fault distributions.
- Evaluated at MNIST / `SmallCNN` scale.

## Next Steps

- Implement RTL for the ABFT checksum generator/checker targeting a systolic array.
- Prototype on an FPGA with hardware fault injection.
- Scale to deeper residual/transformer architectures with grouped/tiled ABFT.
- Improve the learned anomaly detector recall using temporal and multi-layer feature interactions.
