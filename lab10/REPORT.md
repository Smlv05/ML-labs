# Lab 10 — Deployment and MLOps

## 1. Model artifact and schemas
- **Artifact:** `artifacts/model.pt` — TorchScript export of my final Lab 7/8 model (Fashion-MNIST, 10 classes), made with `scripts/export_model.py`.
- **Input schema:** JSON `{"image": [[...28 floats...] x 28]}` — 28×28 grayscale, float32, values in **[0, 1]** (raw pixel / 255).
  The service then applies the training normalisation `(x - 0.2860) / 0.3530` (values in `config.json`).
- **Output schema:** `prediction` (0–9), `label`, `confidence`, `probabilities` (10 floats, sum = 1), `latency_ms`.
- **Errors:** wrong shape, values outside [0, 1], NaN/inf, missing field or non-numeric values → **HTTP 400** with a readable message.

## 2. Service
FastAPI (`app/main.py`): model loaded **once** in the `lifespan` startup hook (+ one warm-up call).
Endpoints: `POST /predict`, `GET /health`, `GET /drift`.

## 3. Tests (pytest)
| File | What it checks |
|---|---|
| `tests/test_preprocess.py` | shape / range / NaN validation, uint8→float, normalisation, input hash |
| `tests/test_api.py` | `/health`, valid `/predict`, 400 errors, request logging (TestClient) |
| `tests/test_regression.py` | accuracy on fixed 1000 test images ≥ Lab 8 accuracy − 0.02 = **TODO** |
| `tests/test_monitoring.py` | KS/PSI drift detection, alert file, retraining policy |

Lab 8 accuracy: **TODO** → threshold **TODO**. Accuracy on fixed 1000 images: **TODO**.

## 4. CI (GitHub Actions)
Workflow: `.github/workflows/lab10-ci.yml` — installs dependencies and runs `pytest` on every push.
- Passing run: **TODO link**
- Deliberately failing run (threshold set to 0.999 in `config.json`): **TODO link**

## 5. Load test (Locust, 30 s per level, single uvicorn worker, CPU)
PASTE `results/loadtest_table.md` HERE

**Comparison with Lab 9:** offline latency only measures the forward pass. Online latency adds JSON parsing and validation of 784 numbers, HTTP, logging to disk and **queueing**. At 1 user, online p50 ≈ offline p50 + a few ms of overhead. As concurrency grows, throughput (RPS) levels off at the CPU limit and the extra users just wait in the queue, so p95/p99 grow roughly linearly with the number of users (Little's law: latency ≈ users / RPS). That's why tail latency, not the mean, is what matters for the SLO.

## 6. Monitoring
- **Request log:** every request → `logs/requests.jsonl` with `time, input_hash, prediction, confidence, latency_ms` (+ `mean_intensity`, the drift feature). Raw pixels are not stored, only a SHA-256 hash.
- **Drift detection:** feature = mean pixel intensity per image. The last 200 requests are compared with 10 000 training images (`data/reference_train_means.npy`) using the **KS test** (`scipy.stats.ks_2samp`) and **PSI** (10 quantile bins). The check runs automatically every 100 requests and on `GET /drift`.
- **Alert rule:** `p < 0.01` **or** `PSI > 0.2` → line in `logs/alerts.jsonl` + `WARNING DRIFT ALERT` in `logs/service.log`.
- **Simulation** (`scripts/simulate_drift.py`): 300 normal images → no alert; 300 images with brightness +0.3 → alert.

PASTE the output of simulate_drift.py and the alert line from logs/alerts.jsonl HERE

## 7. Retraining trigger policy
Retrain the model if **either**:
1. a drift alert happened on each of the **last 3 consecutive days** (one noisy day isn't enough, since with p < 0.01 about 1 in 100 checks is a false alarm), **or**
2. **accuracy dropped by more than 5 percentage points** compared with the Lab 8 baseline, measured on labelled data (the fixed test set, or freshly labelled production samples).

When the trigger fires: collect and label recent production inputs → retrain with the same pipeline (Lab 6 config) → the new model must pass the CI regression test and beat the current model on the hold-out set → deploy, then update the drift reference. Implemented in `scripts/retraining_policy.py` (unit-tested).

## 8. Hidden technical debt (Reddi §13.4)
1. **Data dependency / configuration debt: training–serving skew in preprocessing.**
   The normalisation (mean 0.2860, std 0.3530) and the "pixels / 255" convention exist twice, in the Lab 7 training code and in `config.json` of the service. The TorchScript artifact doesn't carry its preprocessing. If someone retrains with different normalisation, or a client sends 0–255 values that were already normalised, the API still returns confident predictions and nothing crashes, but accuracy silently drops.
   *Mitigation:* export the preprocessing together with the model (bake it into the TorchScript module, or ship a versioned `preprocess.json` next to the artifact) and keep the regression test in CI.
2. **Feedback loops / monitoring blind spots: no ground truth in production.**
   The service never sees true labels, so the "accuracy drop > 5%" rule can only be checked on an offline set or on manually labelled samples. The drift monitor watches one feature (mean brightness). A shift that keeps brightness the same (rotated or cropped items, new clothing styles, i.e. concept drift) won't trigger any alert.
   *Mitigation:* monitor more features (per-pixel or embedding statistics, prediction-class distribution, confidence distribution), and label a small random sample of traffic every week.

(Also present: **undeclared consumers.** Any client can depend on the full `probabilities` array, so changing the output schema would silently break them. Fix: version the API, e.g. `/v1/predict`.)
