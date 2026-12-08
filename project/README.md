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
