# Lab 9 – Benchmarking and Acceleration Concepts

Ersultan Ismailov · Machine Learning and Its Applications, Group 01 · Dec 2026

**System:** Intel Core i5-11400H (6 cores / 12 threads, 2.7 GHz base, 4.5 GHz turbo), 16 GB DDR4-3200 dual channel, Windows 11 (build 26200), Python 3.11.8, PyTorch 2.3.1+cpu (6 intra-op threads by default), ONNX Runtime 1.18.0. Laptop plugged in (verified by script), other apps closed.
**Model:** FP32 baseline CNN from Lab 7 (`lab07/checkpoints/baseline.pt`, 4 conv-BN-ReLU blocks + 1152→640→10 classifier) and its ONNX export from Lab 8 (`lab08/export/baseline.onnx`). Outputs of the two match within 4.8e-6, so both runtimes run the same weights.
**Protocol:** see `PROTOCOL.md` (written before measuring): warm-up 10, repetitions 100, seed 42.

---

## 1. Benchmark protocol

Written in `PROTOCOL.md`, following the nine components of Reddi §12.4 (problem definition, dataset, model, metrics, harness, system specification, run rules, result interpretation, threats to validity).

## 2. Single-sample latency

![latency](figures/task2_latency.png)

| p50      | p95      | p99      | mean ± std       | min / max        |
| -------- | -------- | -------- | ---------------- | ---------------- |
| 1.120 ms | 1.378 ms | 1.493 ms | 1.140 ± 0.136 ms | 0.923 / 1.514 ms |

- The distribution is tight (p99/p50 = 1.33); the tail comes from OS scheduling noise, not from the model.
- **Cold-start effects:** the first warm-up iteration took 1.70 ms (1.5× p50). Over 5 fresh processes the first inference had a median of 1.33 ms (≈1.18× p50), and the second and third calls were already at steady state. The real cold-start cost is process startup: importing PyTorch took about **1.83 s** and loading the model about **0.09 s**, which is about 1,700× one warm inference. For a serverless or on-demand deployment this startup cost, not the per-sample latency, would dominate the first request.
- With 100 repetitions, p99 rests on the 1–2 slowest samples, so it is a noisy estimate.

## 3. Throughput vs batch size

![throughput](figures/task3_throughput.png)

| batch     | 1    | 2    | 4    | 8    | 16   | 32       | 64   | 128  |
| --------- | ---- | ---- | ---- | ---- | ---- | -------- | ---- | ---- |
| samples/s | 1034 | 1359 | 1878 | 2307 | 2497 | **2513** | 2513 | 2462 |

- Batching amortises the fixed per-call overhead (Python dispatch, thread wake-up): throughput rises 2.4× from batch 1 to batch 32.
- By the protocol rule (next doubling gives < 10 % gain), throughput **stops improving after batch 8** (16 gives only +8 %). It peaks at 32–64 and falls slightly at 128, likely because activations no longer fit in cache.
- After batch 8, latency grows linearly with batch size (≈0.4 ms per sample), so the CPU is saturated and larger batches only add latency.

## 4. CPU thread scaling

![threads](figures/task4_threads.png)

| threads                       | 1     | 2    | 4        | 8    | 12       |
| ----------------------------- | ----- | ---- | -------- | ---- | -------- |
| speedup, batch 1              | 1.00  | 1.51 | **1.63** | 1.56 | 1.33     |
| speedup, batch 64             | 1.00  | 1.81 | 2.84     | 3.33 | **4.11** |
| parallel efficiency, batch 64 | 100 % | 90 % | 71 %     | 42 % | 34 %     |

- **Batch 1:** a single image does not contain enough work to parallelise. The best result is 4 threads (1.63×); beyond that, synchronisation overhead makes it slower. At 12 threads, p95 jumped to 33.6 ms because of oversubscription: hyper-threads compete with OS threads.
- **Batch 64:** scaling is far below the ideal linear line. Fitting Amdahl's law to the 4-thread point gives a serial fraction of about 14 %, which predicts ≈4.8× at 12 threads (measured 4.1×). Above 6 threads only hyper-threads are added, and these share execution units, so the gain from 6 to 12 threads is small.
- Conclusion: for latency use ~4 threads; for throughput use all physical cores and a large batch.

## 5. Roofline-style analysis

![roofline](figures/task5_roofline.png)

Peak FP32 = 6 cores × 2.7 GHz (base) × 32 FLOP/cycle (AVX-512 with one FMA unit, i.e. 16 floats × 2) = **518 GFLOP/s**. Peak DRAM bandwidth = 2 channels × 3200 MT/s × 8 B = **51.2 GB/s**. Ridge point = **10.1 FLOP/byte**.

| workload        | arithmetic intensity (FLOP/B) | achieved     | % of roof | class                |
| --------------- | ----------------------------- | ------------ | --------- | -------------------- |
| matmul 128      | 21                            | 257 GFLOP/s  | 50 %      | compute-bound        |
| matmul 256      | 43                            | 294 GFLOP/s  | 57 %      | compute-bound        |
| matmul 512      | 85                            | 373 GFLOP/s  | 72 %      | compute-bound        |
| matmul 1024     | 171                           | 681 GFLOP/s  | 131 %     | compute-bound        |
| matmul 2048     | 341                           | 515 GFLOP/s  | 99 %      | compute-bound        |
| add 2^16 – 2^20 | 0.083                         | 106–121 GB/s | >100 %    | memory-bound (cache) |
| add 2^22 – 2^25 | 0.083                         | 27–30 GB/s   | 53–59 %   | memory-bound (DRAM)  |

- **Matmul** (intensity n/6) lies right of the ridge point at every size, so it is **compute-bound**. Small sizes reach only 50–57 % of peak because thread start-up and loop overhead are not amortised. n = 1024 exceeds the base-clock peak (131 %) because the CPU ran in **turbo** (the 4.5 GHz peak is 864 GFLOP/s, of which 681 is 79 %), so the base-clock roof is a conservative bound. n = 2048 drops back: three 16 MB matrices exceed the 12 MB L3 cache, and sustained all-core load lowers the turbo clock.
- **Element-wise add** (intensity 1/12) is always far left of the ridge point, so it is **memory-bound**. Small arrays fit in L2/L3, which is why the achieved bandwidth (121 GB/s) is above the DRAM peak. Large arrays run at DRAM speed: 27–30 GB/s. The formula 3·4·N ignores write-allocate (the CPU reads `c` before writing it), so the true traffic is 4·4·N, which gives 36–40 GB/s, ≈75 % of peak, a typical STREAM-like result.
- Implication for the CNN: at batch 1 its small convolutions and the FC layers have low reuse, so they behave more like the small/memory-bound points than like large matmul. This is one reason batching helps (Task 3).

## 6. Energy and carbon (CodeCarbon, offline, Poland grid)

| run                                                             | duration | energy   | CO₂eq   |
| --------------------------------------------------------------- | -------- | -------- | ------- |
| training (1 epoch, 60k images, test acc 89.9 %)                 | 86.3 s   | 0.764 Wh | 0.484 g |
| inference (6 passes over the test set = 60k images, batch 1000) | 34.4 s   | 0.308 Wh | 0.195 g |

- Per inferred image: **18.5 mJ**. About **149,000 inferences** use as much energy as one training epoch. For a deployed model that serves many requests, inference energy dominates over the lifetime, matching Reddi §18.3.4. The real training cost is also several epochs plus hyper-parameter search, not one epoch.
- **Why these are estimates:**
  - CodeCarbon reported a constant CPU power of 22.5 W, which is a TDP-based model (45 W TDP × 50 %), not a measurement: Windows has no RAPL access without Intel Power Gadget.
  - RAM energy is a fixed W-per-GB model.
  - Total energy (0.764 Wh) is larger than CPU + RAM (0.605 Wh). The remainder (~0.16 Wh) is the idle NVIDIA GPU picked up via NVML, although the GPU was not used.
  - Carbon uses a yearly average intensity for Poland (≈633 g CO₂/kWh here), not the real-time grid mix.
  - Idle baseline, screen, cooling and embodied (manufacturing) carbon are excluded.
  - Inference used batch 1000. At batch 1, throughput is 2.4× lower (Task 3), so per-image energy would be about 2.4× higher.

## 7. PyTorch vs ONNX Runtime

![pt vs ort](figures/task7_pt_vs_ort.png)

Same model (max output difference 3.3e-6), same input, 4 intra-op threads for both, warm-up 10 + 100 reps, 5 interleaved trials each.

|                    | PyTorch                      | ONNX Runtime                 |
| ------------------ | ---------------------------- | ---------------------------- |
| trial medians (ms) | 1.23, 1.32, 1.33, 1.34, 1.36 | 0.24, 0.28, 0.37, 0.37, 0.38 |
| median of trials   | 1.325 ms                     | 0.365 ms                     |
| run-to-run range   | 0.126 ms                     | 0.141 ms                     |

- ONNX Runtime is faster by **0.96 ms (≈3.6×)**. The bootstrap 95 % CI of the difference is [0.93, 0.97] ms and excludes 0. The difference is about 7× larger than the run-to-run range, and the trial ranges do not overlap. So the **difference clearly exceeds run-to-run variation**.
- Why: for a model this small, single-sample time is dominated by framework overhead. PyTorch eager mode dispatches each of ~20 operators separately from Python. ONNX Runtime runs one pre-optimised C++ graph in which Conv+BatchNorm(+ReLU) are fused.
- Caveats: the result holds for single-sample CPU inference only. At large batches compute dominates and the gap should shrink. ORT trial medians were bimodal (0.24–0.28 vs 0.37 ms), probably because of thread-pool spinning and CPU frequency changes.

## Threats to validity (Reddi §12.9)

- The same PyTorch batch-1 configuration gave p50 values between 0.97 ms (Task 3) and 1.33 ms (Task 7) in different scripts and runs, a ±15 % shift caused by turbo/thermal state and thread count (6 vs 4). Only comparisons made inside one interleaved run (Task 7) are reliable to finer than that.
- The results are for one laptop and one small model and do not generalise to other CPUs or larger networks.
