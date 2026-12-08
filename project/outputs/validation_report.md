# Validation report

**Result: PASSED**

| check | ok |
|---|---|
| audio_16k_mono | yes |
| max_length_1s | yes |
| missing_audio_below_1pct | yes |
| no_speaker_overlap | yes |
| no_file_overlap | yes |
| all_classes_in_every_split | yes |
| features_finite | yes |
| feature_shape_40x98 | yes |

| split | clips | speakers |
|---|---|---|
| train | 4520 | 92 |
| dev | 963 | 1 |
| test | 951 | 1 |

| class | train | dev | test |
|---|---|---|---|
| бул | 731 | 132 | 169 |
| менен | 421 | 92 | 96 |
| эле | 410 | 95 | 78 |
| бир | 366 | 66 | 67 |
| деп | 361 | 76 | 67 |
| мен | 323 | 62 | 79 |
| жок | 303 | 69 | 70 |
| эмес | 298 | 76 | 59 |
| бирок | 297 | 74 | 55 |
| алар | 256 | 61 | 53 |
| _silence_ | 377 | 80 | 79 |
| _unknown_ | 377 | 80 | 79 |

Stats: {"resampled": 0, "not_mono": 0, "too_long": 0, "padded_train": 11, "padded_dev": 3, "padded_test": 0, "missing_audio_train": 0, "missing_audio_dev": 0, "missing_audio_test": 0}
