# Individual project — Kyrgyz voice command recognition on a small device

Proposal: `../lab06/proposal.md`. Milestone (Lab 8): data pipeline + trained FP32 baseline + `metrics.json`.

| File                | Purpose                                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `config.yaml`       | seed, data source, keyword selection, leakage fix, class balance, features, training                                     |
| `features.py`       | WAV reading (+ resampling to 16 kHz) + NumPy log-Mel (same code for training and inference)                              |
| `data_pipeline.py`  | download MSWC Kyrgyz, official splits, speaker-leakage check/fix, validation report, features, manifest (Lab 4 approach) |
| `model.py`          | baseline CNN (~57k params)                                                                                               |
| `train_baseline.py` | trains the baseline, writes `outputs/baseline.pt` and `outputs/metrics.json`                                             |
| `DATA_CARD.md`      | dataset description, splits, limitations                                                                                 |

## How to run (from `project/`, lab01 venv active)

```
python data_pipeline.py     # first run downloads MSWC Kyrgyz wav (~1-1.5 GB) and extracts it
python train_baseline.py    # 20 epochs on CPU
```

Committed: code, `outputs/metrics.json`, `outputs/baseline.pt`, `outputs/manifest.json`,
`outputs/validation_report.*`, `outputs/word_counts.csv`, `outputs/splits.csv`, `outputs/norm.json`,
`outputs/labels.json`, `outputs/label_suspects.csv`, figures.
Not committed: raw audio (`data/`) and feature arrays (`outputs/*.npy`) — rebuilt by `data_pipeline.py`,
verified with the hashes in `manifest.json`.

## Lab 10 milestone: deployed prototype

| File                  | Purpose                                                                                                                                                                                                                                                                               |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `serve.py`            | FastAPI service: `POST /predict` (raw WAV body, any sample rate, mono/stereo, ≤ 2 s) and `GET /health`. Model, labels and normalisation are loaded once at startup, and every request is logged to `outputs/logs/requests.jsonl` (time, input hash, prediction, confidence, latency). |
| `tests/test_serve.py` | 7 API tests: health, valid WAV, 44.1 kHz stereo resampling, short-clip padding, 400 errors for empty / non-WAV / too-long input                                                                                                                                                       |
| `demo_client.py`      | sends random clips from our speaker-disjoint test split to the running service                                                                                                                                                                                                        |

Run (from `project/`):

```
python -m pytest tests -v
python -m uvicorn serve:app --port 8001      # terminal 1
python demo_client.py --n 20                 # terminal 2
```

**Demo result** (20 random test clips): accuracy 0.75, server-side latency median 4.8 ms / max 11.0 ms. That includes WAV decoding, log-Mel and the CNN on 1 CPU thread, well under the 50 ms target from the proposal.

**Known limitations:**

- The baseline test accuracy (0.71) is below the 0.85 target. The model is still undertrained, and short words that sound alike get confused («мен» / «бир»).
- Confidence is often low (0.2–0.4), so the `is_command` threshold of 0.5 rejects many correct predictions. It should be tuned on the dev set once the model improves.
- The keywords are the most frequent MSWC words (function words), not real voice commands. Choosing actual command words is planned for the next milestone.
