# SAPU: Self-Adaptive Processor Unit

SAPU is a CPU-only software simulation of an AI inference processor that detects silent data corruption (SDC) in real time, corrects corrupted intermediate data during inference, and dynamically adapts its per-layer protection level to the observed fault rate.

## Architecture

SAPU wraps a 4-layer CNN (`conv1`, `conv2`, `fc1`, `fc2`) in `ProtectedModel`, where each layer is executed by a `ProtectedConv2d` or `ProtectedLinear` operator supporting four protection tiers (`OFF`, `BOUNDS`, `ABFT`, `ABFT_DMR`). A bit-level `FaultInjector` flips float32 bits via an `int32` view on cloned tensors after raw matmul/conv execution and before detection. `ABFT` verifies matrix multiplications in `float64` using row/column checksums to localize and correct single-element faults (recomputing on multi-fault or NaN/Inf events), while `bounds` clamping catches post-matmul anomalies. `Telemetry` feeds per-layer EWMA fault rates to an `AdaptiveController` that escalates/de-escalates protection tiers with hysteresis and optional energy-budget constraints.

## Cost Model & Saving Formula

Simulated compute cost is measured in raw-op units (`config.yaml`):
- `OFF = 1.0`
- `BOUNDS = 1.03`
- `ABFT = 1.25` (an `(N+1)x(N+1)` checksum systolic array costs `(N+1)^2/N^2 - 1`, ~27% at `N=8` and ~13% at `N=16`, so `1.25` is hardware-representative)
- `ABFT_DMR = 2.4`
- `recompute = 1.0` per op recomputed
- `TMR = 3.1` per op (3x execution plus 0.1 voting overhead; `12.4` per 4-layer inference)

Cost saving fraction of `ADAPTIVE` versus `STATIC_ABFT`:
$$\text{cost\_saving\_fraction} = \frac{\text{Cost}_{\text{STATIC\_ABFT}} - \text{Cost}_{\text{ADAPTIVE}}}{\text{Cost}_{\text{STATIC\_ABFT}}}$$

## Metric Definitions

- **accuracy**: Fraction of test images classified correctly.
- **accuracy_drop**: `clean_accuracy - accuracy`.
- **detection_coverage**: Among harmful faults (samples whose unprotected logits changed by `> 1e-3` relative to the clean run), the fraction flagged by any detector (ABFT mismatch, bounds violation, or TMR voting disagreement). Exactly `0.0` for `NONE`.
- **harmful_fault_rate**: Fraction of injected faults that changed the final predicted class relative to the clean model prediction.
- **false_positive_rate**: On clean runs (`fault_rate == 0`), `detections / total_inferences`.
- **accuracy_per_unit_cost**: `accuracy / mean_simulated_cost`.

## How to Run

```bash
pip install -r requirements.txt
python run_all.py --quick   # Fast smoke test (~200 images)
python run_all.py           # Full campaign (1000 images + time-varying + mostly-clean runs)
```

## Measured Results (from `results/summary.json`)

Clean `SmallCNN` test accuracy on MNIST: **98.36%** (1000-image campaign clean reference: **98.20%**).

### Campaign Averages Across Fault Kinds, Bit Positions, and Rates

| Config | Mean Accuracy | Mean Sim. Cost | Acc / Unit Cost | Detection Coverage | Harmful Fault Rate | Residual Error |
|---|---:|---:|---:|---:|---:|---:|
| `NONE` | 90.81% | 4.000 | 0.2270 | 0.000 | 0.288 | 7.67% |
| `BOUNDS_ONLY` | 95.38% | 4.120 | 0.2315 | 0.536 | 0.231 | 2.99% |
| `STATIC_ABFT` | 97.16% | 5.246 | 0.1868 | 0.516 | 0.177 | 1.12% |
| `TMR` (median logits) | 92.94% | 12.400 | 0.0750 | 0.649 | 0.044 | 5.37% |
| `TMR_CLASS_VOTE` | 95.04% | 12.400 | 0.0766 | 0.360 | 0.004 | 3.26% |
| `ADAPTIVE` | 97.33% | 5.239 | 0.2007 | 0.531 | 0.194 | 0.95% |

### Per-Rate Comparison: `ADAPTIVE` vs. `STATIC_ABFT` vs. `TMR`

| Fault Rate | `ADAPTIVE` Acc / Cost (Acc/Cost) | `STATIC_ABFT` Acc / Cost (Acc/Cost) | `TMR` Acc / Cost (Acc/Cost) |
|---:|---:|---:|---:|
| `0.00` | 98.20% / 4.120 (0.2383) | 98.20% / 5.000 (0.1964) | 98.20% / 12.400 (0.0792) |
| `0.05` | 98.12% / 4.635 (0.2124) | 98.17% / 5.019 (0.1956) | 98.03% / 12.400 (0.0791) |
| `0.20` | 98.13% / 4.749 (0.2081) | 98.15% / 5.067 (0.1937) | 97.58% / 12.400 (0.0787) |
| `1.00` | 96.58% / 5.127 (0.1915) | 96.87% / 5.303 (0.1832) | 92.93% / 12.400 (0.0749) |
| `3.00` | 95.63% / 7.562 (0.1532) | 94.43% / 5.838 (0.1649) | 77.95% / 12.400 (0.0629) |

At `rate = 3.00`, `ADAPTIVE` costs more than `STATIC_ABFT` (`7.562` vs `5.838`) because it escalates to `ABFT_DMR` (`2.4`/op) to trade compute cost for **+1.20 pp higher accuracy** (`95.63%` vs `94.43%`).
At `rate = 1.00` and `3.00`, both `TMR` (`92.93%`, `77.95%`) and `TMR_CLASS_VOTE` (`95.15%`, `85.57%`) score below `STATIC_ABFT` (`96.87%`, `94.43%`) because coarse-grained 3-replica voting has no per-layer ABFT correction: when multiple replicas experience faults in the same inference (e.g., at `rate=3.0`, `P(>=1 fault per replica) = 95%`), 2 or all 3 replicas produce corrupted logits simultaneously.

### Scheduled Scenarios (2,000 Inferences)

- **Time-varying** (600 clean → 600 at rate 2.0 → 800 clean): `ADAPTIVE` achieves **97.85%** accuracy at **4.5835** cost vs. `STATIC_ABFT` **98.15%** at **5.1435** cost — **10.89% cost saving** (`0.30 pp` accuracy difference).
- **Mostly clean** (90% clean, 10% at rate 2.0): `ADAPTIVE` achieves **98.05%** accuracy at **4.3120** cost vs. `STATIC_ABFT` **98.20%** at **5.0490** cost — **14.60% cost saving** (`0.15 pp` accuracy difference).

### Learned Anomaly Detector (`results/learned_detector.json`, auxiliary signal only)

Trained on 40 clean + 40 faulted batches (8 features: mean, std, max_abs, min, zero_frac, l2_norm, kurtosis, max_abs_zscore; 30% held-out validation split):

| Model | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| `logistic_regression` | 0.823 | 0.490 | 0.614 | 0.689 |
| `mlp_16` (selected) | 0.844 | 0.486 | 0.617 | 0.695 |

Because recall is under `0.50` (`0.486`), `learned_detector` is kept `false` (disabled) by default in `config.yaml` and serves only as an auxiliary signal.

## Limitations

- Software simulation in PyTorch/NumPy, not cycle-accurate RTL (see `sapu-rtl/`).
- Single-fault ABFT correction per matrix multiplication; multiple faults in the same sample trigger recomputation or bounds fallback.
- At exponent-bit `rate=1.0`, `ADAPTIVE` loses `2.13 pp` (vs `1.53 pp` for `STATIC_ABFT`) due to cold-start warmup on Batch 0 (`BOUNDS` before the first weight fault is detected).
- MNIST / `SmallCNN` scale only.
