# Data card — MSWC Kyrgyz (keyword spotting, ~12 classes)

**Source:** MLCommons Multilingual Spoken Words Corpus (MSWC), Kyrgyz (`ky`), wav 16 kHz, CC-BY 4.0.
Files downloaded from the Hugging Face repo `MLCommons/ml_spoken_words` (`data/wav/ky/...`,
`data/splits/ky/splits.tar.gz`) — the same files `load_dataset("MLCommons/ml_spoken_words", "ky_wav")` uses.
1-second clips of single words, cut automatically (forced alignment) from Mozilla Common Voice sentences.

**Task setup:** the `n_keywords` (default 10) words with the most training clips that also have at least
`min_eval_clips` dev and test clips (`keywords: auto` in `config.yaml`; the full ranking is in
`outputs/word_counts.csv`), plus `_unknown_` (all other Kyrgyz words) and `_silence_`.

**Splits (no leakage):**

- Official MSWC train / dev / test metadata. Only clips with `is_valid = True` are used.
- MSWC splits are not guaranteed to be speaker-disjoint, so the pipeline counts dev/test clips whose speaker
  also appears in train (`manifest.json → split_report`) and removes them (and test clips of dev speakers).
  The validation report then checks `no_speaker_overlap`.
- `_unknown_`: random sample of non-keyword words from the same split, size = mean keyword-class size (seed 42).
- `_silence_`: **synthetic** quiet clips (white / pink / brown noise or near-digital silence, ≤ 5 % of full scale),
  generated with a different seed per split. MSWC has no background-noise recordings; real noise
  (e.g. room/street recordings) is a planned improvement.
- Normalisation mean/std are computed on train features only (`outputs/norm.json`).

**Features:** 40 log-Mel bands × 98 frames (30 ms Hann window, 10 ms hop, 512-point FFT, 20–7600 Hz);
audio resampled to 16 kHz if needed, clips shorter than 1 s are zero-padded at the end.

**Validation (fails the run if any check fails):** mono, ≤ 1 s, < 1 % of listed clips missing audio, no speaker /
file overlap between splits, every class in every split, finite features, shape 40×98. Very quiet keyword clips
(RMS < 0.001) are listed in `outputs/label_suspects.csv` for manual listening, not removed.

**Known limitations:** labels come from automatic alignment, so some clips are cut wrongly or contain the
wrong word; Common Voice Kyrgyz has relatively few speakers and is read speech recorded on volunteers' own devices;
gender balance is not controlled; `_unknown_` is down-sampled, so real-world false-accept rates will be higher than
on the balanced test set; `_silence_` is synthetic.

**Reproducibility:** fixed seed, sorted metadata, SHA-256 of config, MSWC split CSVs, `splits.csv` and all
arrays in `outputs/manifest.json`.

## Speaker-disjoint re-split (fix for speaker leakage)

The official MSWC Kyrgyz splits are **not speaker-disjoint**: 5,576 of the dev clips and 5,358 of the test clips belong to speakers who also appear in train. Kyrgyz Common Voice has only a few speakers. Dropping the overlapping clips (the first approach) left only 77 dev and 15 test clips, so no keyword had enough evaluation data.
Instead, `data_pipeline.py` now pools all valid clips and **re-splits them by speaker** (greedy assignment, biggest speakers first, target 80/10/10, seed 42), so every speaker appears in exactly one split. The resulting split is about 71/15/14 % of clips (train 29,740 / dev 6,253 / test 5,955 before keyword selection and balancing). Speaker overlap between all split pairs = 0, which the validation report checks.
