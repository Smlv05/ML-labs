# Lab 9 – Benchmark Protocol (written BEFORE measuring)

Author: Ersultan Ismailov · Date: 1 Dec 2026 · Structure follows Reddi §12.4 Benchmark Components.

## 1. Problem definition (§12.4.1)

- **Task:** single-sample image classification inference on CPU for a Fashion-MNIST CNN.
- **Question:** how fast and how consistently does the model answer one request, how does it scale with batch size and threads, and is ONNX Runtime faster than PyTorch on the same hardware?
- **Scenario:** latency-critical, single-stream (like the MLPerf "SingleStream" scenario); batch scaling is the "Offline" view.

## 2. Dataset (§12.4.2)

- Fashion-MNIST, 1×28×28 grayscale, 10 classes (60k train / 10k test).
- Latency runs use one fixed seeded input tensor of shape (1,1,28,28); inference cost does not depend on pixel values for this CNN.
- Energy runs (Task 6) use the real test set.

## 3. Model (§12.4.3)

- FP32 Fashion-MNIST CNN from Lab 8 (`lab08/...` – file name and accuracy reported in results).
- ONNX model exported from the **same weights**; outputs checked to match (max abs diff reported).

## 4. Metrics (§12.4.4)

- Latency: **p50, p95, p99** in ms (plus mean, std, min, max). p50 = typical user, p95/p99 = tail.
- Throughput: samples/s = batch / p50 batch latency.
- Thread speedup = p50(1 thread) / p50(t threads), compared against ideal linear speedup.
- Roofline: achieved GFLOP/s (matmul, 2n³/t) and GB/s (element-wise add, 3·4·N/t).
- Energy (kWh) and carbon (g CO₂eq) – estimates via CodeCarbon.
- Note: with 100 repetitions p99 is essentially the 1–2 slowest runs, so it is a noisy estimate.

## 5. Benchmark harness (§12.4.5)

- Python scripts `task2…task7` in `lab09/`, shared code in `common.py`.
- Timer: `time.perf_counter_ns()` around one forward call; `torch.inference_mode()`, `model.eval()`.
- Input tensors created and converted (torch→numpy) **outside** the timed region.
- Raw per-iteration timings saved to `results/*.json` so every plot can be regenerated.

## 6. System specification (§12.4.6) – fill in

| Item                                         | Value                                             |
| -------------------------------------------- | ------------------------------------------------- |
| Laptop                                       | Acer Nitro …                                      |
| CPU                                          | (printed by scripts, `[env]` line)                |
| Physical / logical cores                     | … / …                                             |
| RAM                                          | … GB                                              |
| OS                                           | Windows …                                         |
| Python / PyTorch / ONNX Runtime / CodeCarbon | 3.11.8 / 2.3.1+cpu / … / …                        |
| Power                                        | plugged in, Windows power mode "Best performance" |

## 7. Run rules (§12.4.7)

1. **Warm-up = 10** iterations, discarded (recorded separately to show cold start).
2. **Repetitions = 100** measured iterations per configuration.
3. **Seed = 42** for torch / numpy / random.
4. Laptop **plugged in**; scripts warn if on battery.
5. **Close other apps** (browser, Discord, IDE indexing, OneDrive sync); no typing/mouse use during runs.
6. Same thread count for compared runtimes (Task 7: 4 intra-op threads both).
7. PyTorch vs ORT: **5 independent trials each, interleaved** (A,B,B,A,…) so thermal drift hits both equally.
8. Cold start measured separately in 5 fresh Python processes.
9. Every configuration change (batch, threads) gets its own warm-up.
10. Nothing in the protocol is changed after seeing results; any deviation is written in the report.

## 8. Result interpretation (§12.4.8)

- Report distributions (histograms, percentiles), never a single run.
- Throughput "stops improving" = the next batch doubling gives < 10 % more samples/s.
- Roofline: arithmetic intensity < ridge point (peak FLOP/s ÷ peak BW) → memory-bound, otherwise compute-bound. Peak values and their source (vendor page) stated.
- Runtime comparison: a difference is called real only if (a) |Δ median| > run-to-run range of trial medians, (b) the 95 % bootstrap CI of Δ excludes 0, and (c) trial medians do not overlap.
- Energy numbers are estimates – limitations listed with them.

## 9. Threats to validity (§12.9)

- Turbo boost / thermal throttling on a laptop, background OS processes, Windows timer scheduling.
- Small model → per-call Python/framework overhead dominates, not FLOPs.
- One machine only; results do not generalise to other CPUs.
