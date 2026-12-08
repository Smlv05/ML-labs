# Lab 10 — Deployment and MLOps

Ersultan Ismailov · Machine Learning and Its Applications, Group 01 · Dec 2026

## 1. Model artifact and schemas

- **Artifact:** `artifacts/model.pt`, a TorchScript export of the FP32 baseline CNN from Lab 7 (`lab07/checkpoints/baseline.pt`, BigCNN, 985,290 params), made with `scripts/export_model.py`. The TorchScript and eager outputs match exactly (max diff 0.0).
- **Accuracy:** 0.9369 on the full 10k test set (same as Lab 8, `task5_variants.md`), 0.9350 on the fixed 1000-image subset.
- **Input schema:** JSON `{"image": [[...28 floats...] x 28]}`: 28×28 grayscale, float32, values in **[0, 1]** (raw pixel / 255). The service then applies the exact training normalisation from Lab 7, `(x - 0.285898) / 0.352941` (train-split statistics, stored in `config.json`).
- **Output schema:** `prediction` (0–9), `label`, `confidence`, `probabilities` (10 floats, sum = 1), `latency_ms`.
- **Errors:** wrong shape, values outside [0, 1], NaN/inf, missing field or non-numeric values return **HTTP 400** with a readable message.

## 2. Service

FastAPI (`app/main.py`). The model is loaded **once** in the `lifespan` startup hook, followed by one warm-up call. Endpoints: `POST /predict`, `GET /health`, `GET /drift`. Run with `python -m uvicorn app.main:app --port 8000`.

## 3. Tests (pytest): 29 tests, all passing

| File                       | What it checks                                                                                               |
| -------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `tests/test_preprocess.py` | shape / range / NaN validation, uint8→float, normalisation, input hash                                       |
| `tests/test_api.py`        | `/health`, valid `/predict`, 400 errors, request logging (TestClient)                                        |
| `tests/test_regression.py` | accuracy on fixed 1000 test images ≥ Lab 8 accuracy − 0.02 = 0.9369 − 0.02 = **0.9169** (actual: **0.9350**) |
| `tests/test_monitoring.py` | KS/PSI drift detection, alert file, retraining policy                                                        |

## 4. CI (GitHub Actions)

Workflow: `.github/workflows/lab10-ci.yml` installs PyTorch (CPU) and the requirements, then runs `pytest` on every push.

- **Passing run:** https://github.com/Smlv05/ML-labs/actions/runs/48083611127
- **Deliberately failing run** (regression threshold raised by setting `lab8_accuracy` to 0.999, so the regression test fails: accuracy 0.9350 < threshold 0.979): https://github.com/Smlv05/ML-labs/actions/runs/48084916255
- The very first run also failed for a real reason: the test fixtures in `lab10/data/` were excluded by `.gitignore`, and CI caught it before anything was deployed.

## 5. Load test (Locust, 30 s per level, single uvicorn worker, torch_threads=1, CPU i5-11400H)

|                                    Concurrency | Requests | Failures |   RPS | p50 (ms) | p95 (ms) | p99 (ms) |
| ---------------------------------------------: | -------: | -------: | ----: | -------: | -------: | -------: |
| Lab 9 offline (batch=1, 6 threads, model only) |        - |        - |     - |     1.12 |     1.38 |     1.49 |
|                                              1 |     5135 |        0 | 183.0 |        5 |        7 |       10 |
|                                             10 |    16692 |        0 | 575.1 |       17 |       21 |       30 |
|                                             50 |    16562 |        0 | 570.2 |       85 |      100 |      130 |
|                                            100 |    15876 |        0 | 546.3 |      180 |      210 |      240 |

**Comparison with Lab 9 offline numbers.**

- At 1 user the online p50 is 5 ms vs 1.12 ms offline. Offline latency measures only the forward pass. Online latency also includes HTTP, JSON parsing and Pydantic validation of 784 floats, input checks, softmax, the JSONL log write and the response serialisation. The service also runs PyTorch with 1 intra-op thread (chosen for concurrency), while Lab 9 used 6.
- From 10 users on, throughput saturates at ~570 RPS: the CPU is the bottleneck, so extra users only wait in the queue. Latency then grows linearly with concurrency, exactly as Little's law predicts (latency ≈ users / RPS): 10/575 = 17 ms, 50/570 = 88 ms, 100/546 = 183 ms, matching the measured averages (17 / 87 / 182 ms).
- At 100 users RPS even drops slightly (546), because of contention between Python threads (GIL) and the load generator running on the same machine.
- No request failed at any level, but p99 grows from 10 ms to 240 ms. For an SLO of, for example, p95 < 50 ms, one worker supports about 10–20 concurrent users. To serve more, scale horizontally (several uvicorn workers or replicas) or use dynamic batching (Lab 9 showed batch 8–32 gives about 2.4× more throughput).

## 6. Monitoring

- **Request log:** every request is appended to `logs/requests.jsonl` with `time, input_hash, prediction, confidence, latency_ms` (+ `mean_intensity`, the drift feature). Raw pixels are not stored, only a SHA-256 hash.
- **Drift detection:** feature = mean pixel intensity per image. The last 200 requests are compared with 10,000 training images (`data/reference_train_means.npy`) using the **KS test** (`scipy.stats.ks_2samp`) and **PSI** (10 quantile bins). The check runs automatically every 100 requests and on `GET /drift`; every result goes to `logs/drift_checks.jsonl`.
- **Alert rule:** `p < 0.01` **or** `PSI > 0.2` → line in `logs/alerts.jsonl` + `WARNING DRIFT ALERT` in `logs/service.log`.

**Drift simulation** (`scripts/simulate_drift.py`): 300 normal test images, then 300 images with brightness shifted by +0.3 (clipped to [0, 1]).

| Phase          | KS p-value | PSI   | mean intensity (ref → current) | Alert   |
| -------------- | ---------- | ----- | ------------------------------ | ------- |
| Normal inputs  | 0.845      | 0.032 | 0.285 → 0.292                  | no      |
| Shifted inputs | 2.5e-114   | 9.64  | 0.285 → 0.561                  | **YES** |

Log output:

drift checks: 558, alert days: ['2026-12-06', '2026-12-07', '2026-12-08']
accuracy now: 0.9350 baseline (Lab 8): 0.9369
DECISION: RETRAIN

drift alert on 3 consecutive days (2026-12-06 .. 2026-12-08)

## 8. Hidden technical debt (Reddi §13.4)

1. **Data dependency / configuration debt: training–serving skew in preprocessing.**
   The normalisation (mean 0.285898, std 0.352941, computed on the Lab 7 train split) and the "pixels / 255" convention exist twice: in `lab07/common.py` and in `config.json` of the service. The TorchScript artifact doesn't carry its preprocessing. If someone retrains with a different split or normalisation, or a client sends already-normalised values, the API still returns confident predictions and nothing crashes, but accuracy silently drops.
   _Mitigation:_ export the preprocessing together with the model (bake it into the TorchScript module, or ship a versioned `preprocess.json` next to the artifact) and keep the regression test in CI, which is what catches this kind of error.
2. **Feedback loops / monitoring blind spots: no ground truth in production.**
   The service never sees true labels, so the "accuracy drop > 5%" rule can only be checked on an offline set or on manually labelled samples. The drift monitor watches one feature (mean brightness). A shift that keeps brightness the same (rotated or cropped items, new clothing styles, i.e. concept drift) won't trigger any alert.
   _Mitigation:_ monitor more features (per-pixel or embedding statistics, prediction-class distribution, confidence distribution), and label a small random sample of traffic every week.

(Also present: **undeclared consumers.** Any client can depend on the full `probabilities` array, so changing the output schema would silently break them. Fix: version the API, e.g. `/v1/predict`.)

## 9. Milestone: deployed prototype

The service runs locally with uvicorn and is reproducible. CI rebuilds the environment from scratch and runs all tests on every push. An optional `Dockerfile` packages the same service (`docker build -t lab10-service . && docker run -p 8000:8000 lab10-service`).
