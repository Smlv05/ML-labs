"""Project data pipeline (Lab 4 approach) for Kyrgyz keyword spotting on MSWC (ky, wav 16 kHz).

Steps: download MSWC Kyrgyz (Hugging Face files, no `datasets` package needed) -> official
train/dev/test metadata -> choose keywords -> speaker-leakage check/fix -> balance
_unknown_/_silence_ -> validation checks (report fails the run) -> log-Mel features ->
normalisation fitted on train only -> saved arrays + manifest with versions and SHA-256 hashes.

Run from project/:  python data_pipeline.py
"""
import hashlib
import json
import platform
import tarfile
import time
import urllib.request
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from features import CLIP, N_FRAMES, N_MELS, SR, log_mel, read_wav  # noqa: E402

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.yaml"
CFG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
LANG = CFG["lang"]
DATA = HERE / CFG["data_dir"]
RAW = DATA / f"mswc_{LANG}"
OUT = HERE / CFG["output_dir"]
SPLITS = ["train", "dev", "test"]


def file_hash(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


# ---------------------------------------------------------------- 1. download
def fetch(rel, dest):
    """Download hf_base/rel to dest (skipped if it already exists)."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{CFG['hf_base']}/{rel}"
    print(f"  downloading {rel}")
    tmp = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def extract(archive, dest):
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")


def download():
    done = RAW / ".complete"
    if done.exists():
        print("dataset already downloaded")
        return
    arch = DATA / "archives"
    # metadata (official splits)
    extract(fetch(f"splits/{LANG}/splits.tar.gz", arch / "splits.tar.gz"), RAW / "splits")
    # audio: data/wav/ky/{split}/audio/{n}.tar.gz, n in range(n_files)
    for split in SPLITS:
        n_files = int(fetch(f"wav/{LANG}/{split}/n_files.txt",
                            arch / split / "n_files.txt").read_text().strip())
        for n in range(n_files):
            a = fetch(f"wav/{LANG}/{split}/audio/{n}.tar.gz", arch / split / f"{n}.tar.gz")
            extract(a, RAW / "audio" / split)
    done.write_text("ok")


# ---------------------------------------------------------------- 2. metadata + split
def _norm_cols(df):
    names = {}
    for c in df.columns:
        lc = c.strip().lower()
        for key in ("link", "word", "valid", "speaker", "gender", "set"):
            if key in lc:
                names[c] = {"valid": "is_valid", "set": "split"}.get(key, key)
                break
    return df.rename(columns=names)


def read_metadata():
    frames = []
    for csv in sorted((RAW / "splits").rglob("*.csv")):
        df = _norm_cols(pd.read_csv(csv, dtype=str, keep_default_na=False))
        if "split" not in df.columns:                       # e.g. ky_train.csv / dev.csv / test.csv
            stem = csv.stem.lower()
            split = next((s for s in SPLITS if stem.endswith(s)), None)
            if split is None:
                continue
            df["split"] = split
        frames.append(df)
    if not frames:
        raise SystemExit(f"no split CSVs found in {RAW / 'splits'}")
    meta = pd.concat(frames, ignore_index=True)
    meta["split"] = meta.split.str.lower().replace({"validation": "dev", "val": "dev"})
    meta["is_valid"] = meta.is_valid.str.lower().isin(["true", "1", "yes"])
    meta["word"] = meta.word.str.strip()
    meta = meta[meta.split.isin(SPLITS)].drop_duplicates(subset=["link", "split"])
    return meta[["link", "word", "is_valid", "speaker", "gender", "split"]].reset_index(drop=True)


def index_audio():
    """Map clip ids to extracted wav paths. Works for 'word/clip.wav' and flat 'word_clip.wav'."""
    idx = {}
    for p in (RAW / "audio").rglob("*.wav"):
        idx[f"{p.parent.name}/{p.stem}"] = p
        idx[p.stem] = p
    return idx


def resolve(link, idx):
    stem = link.rsplit(".", 1)[0]                           # 'word/common_voice_ky_123'
    return idx.get(stem) or idx.get(stem.replace("/", "_"))


def speaker_split(df, fractions, seed):
    """Re-assign train/dev/test so that every speaker is in exactly one split.
    Greedy: biggest speakers first, each goes to the split that is furthest below its target."""
    df = df.drop_duplicates(subset="link").copy()
    spk = df.speaker.where(df.speaker != "", "nospk:" + df.link)    # unknown speaker = own group
    sizes = spk.value_counts().sample(frac=1.0, random_state=seed)
    sizes = sizes.sort_values(ascending=False, kind="stable")
    target = {s: fractions[s] * len(df) for s in SPLITS}
    filled = dict.fromkeys(SPLITS, 0)
    assign = {}
    for speaker, n in sizes.items():
        best = max(SPLITS, key=lambda s: (target[s] - filled[s]) / target[s])
        assign[speaker] = best
        filled[best] += n
    df["split"] = spk.map(assign).to_numpy()
    return df


def filter_meta(meta):
    """Keep valid clips and remove speaker leakage between splits."""
    report = {"clips_total": len(meta)}
    df = meta[meta.is_valid] if CFG["only_valid"] else meta
    report["clips_valid"] = len(df)
    # the official MSWC splits are not speaker-disjoint -> measure the overlap
    train_spk = set(df[df.split == "train"].speaker) - {""}
    report["official_dev_test_clips_with_train_speaker"] = {
        s: int((df[df.split == s].speaker.isin(train_spk)).sum()) for s in ("dev", "test")}
    if CFG["fix_speaker_overlap"]:
        # dropping overlapping clips leaves almost nothing in dev/test for Kyrgyz
        # (few speakers), so re-split ALL clips by speaker instead
        fractions = CFG.get("split_fractions", {"train": 0.8, "dev": 0.1, "test": 0.1})
        df = speaker_split(df, fractions, CFG["seed"])
        report["resplit"] = f"speaker-disjoint re-split {fractions}"
    report["clips_after_filter"] = {s: int((df.split == s).sum()) for s in SPLITS}
    return df.copy(), report


def choose_keywords(df):
    counts = df.groupby(["word", "split"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=SPLITS, fill_value=0).sort_values("train", ascending=False)
    counts.to_csv(OUT / "word_counts.csv", encoding="utf-8")
    if CFG["keywords"] != "auto":
        return [str(w) for w in CFG["keywords"]], counts
    ok = counts[(counts.dev >= CFG["min_eval_clips"]) & (counts.test >= CFG["min_eval_clips"])]
    return list(ok.index[:CFG["n_keywords"]]), counts


def build_index(df, keywords):
    """Label keywords / _unknown_, sample _unknown_ and _silence_ to the mean keyword-class size."""
    df = df.copy()
    df["label"] = np.where(df.word.isin(keywords), df.word, "_unknown_")
    rng = np.random.default_rng(CFG["seed"])
    parts = []
    for split in SPLITS:
        s = df[df.split == split]
        kw = s[s.label != "_unknown_"]
        per_class = kw.label.value_counts().mean()
        unk = s[s.label == "_unknown_"]
        n_unk = min(int(round(per_class * CFG["unknown_ratio"])), len(unk))
        unk = unk.iloc[np.sort(rng.choice(len(unk), size=n_unk, replace=False))]
        n_sil = int(round(per_class * CFG["silence_ratio"]))
        sil = pd.DataFrame({"link": [f"_silence_/{split}_{i:05d}" for i in range(n_sil)],
                            "word": "_silence_", "is_valid": True, "speaker": "synthetic",
                            "gender": "", "split": split, "label": "_silence_"})
        parts += [kw, unk, sil]
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- 3. audio -> features
def silence_clip(rng):
    """Synthetic 'nobody is talking' clip: white / pink / brown noise or near-zero, random level."""
    kind = rng.integers(4)
    x = rng.standard_normal(CLIP).astype(np.float32)
    if kind == 1:                                         # pink-ish: 1/f spectrum
        spec = np.fft.rfft(x)
        spec /= np.sqrt(np.arange(1, len(spec) + 1))
        x = np.fft.irfft(spec, n=CLIP).astype(np.float32)
    elif kind == 2:                                       # brown: integrated white noise
        x = np.cumsum(x).astype(np.float32)
        x -= x.mean()
    elif kind == 3:                                       # almost digital silence
        x *= 1e-4
    x /= max(float(np.abs(x).max()), 1e-8)
    return x * rng.uniform(0.0, 0.05)                     # quiet: at most 5 % of full scale


def extract_split(df_split, split, idx, stats):
    rng = np.random.default_rng([CFG["seed"], SPLITS.index(split)])   # own seed per split
    X = np.zeros((len(df_split), N_MELS, N_FRAMES), dtype=np.float32)
    quiet, missing = [], []
    keep = np.ones(len(df_split), dtype=bool)
    for i, r in enumerate(df_split.itertuples(index=False)):
        if r.label == "_silence_":
            wave = silence_clip(rng)
        else:
            path = resolve(r.link, idx)
            if path is None:
                missing.append(r.link)
                keep[i] = False
                continue
            sr, wave, ch = read_wav(path)
            stats["resampled"] += int(sr != SR)
            stats["not_mono"] += int(ch != 1)
            stats["too_long"] += int(len(wave) > CLIP + SR // 100)       # > 1.01 s
            stats[f"padded_{split}"] += int(len(wave) < CLIP)
            rms = float(np.sqrt(np.mean(wave ** 2))) if len(wave) else 0.0
            if r.label != "_unknown_" and rms < CFG["quiet_rms"]:
                quiet.append({"link": r.link, "label": r.label, "rms": rms})
        X[i] = log_mel(wave)
        if (i + 1) % 5000 == 0:
            print(f"  {split}: {i + 1}/{len(df_split)}")
    stats[f"missing_audio_{split}"] = len(missing)
    return X[keep], keep, quiet


# ---------------------------------------------------------------- 4. validation
def validate(df, labels, stats, arrays):
    real = df[df.speaker != "synthetic"]
    spk = {s: set(real[real.split == s].speaker) - {""} for s in SPLITS}
    files = {s: set(real[real.split == s].link) for s in SPLITS}
    pairs = [("train", "dev"), ("train", "test"), ("dev", "test")]
    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=SPLITS, columns=labels, fill_value=0)
    missing_total = sum(stats[f"missing_audio_{s}"] for s in SPLITS)
    checks = {
        "audio_16k_mono": stats["not_mono"] == 0,
        "max_length_1s": stats["too_long"] == 0,
        "missing_audio_below_1pct": missing_total <= 0.01 * len(real),
        "no_speaker_overlap": all(not (spk[a] & spk[b]) for a, b in pairs),
        "no_file_overlap": all(not (files[a] & files[b]) for a, b in pairs),
        "all_classes_in_every_split": bool((counts > 0).all().all()),
        "features_finite": all(bool(np.isfinite(X).all()) for X in arrays.values()),
        "feature_shape_40x98": all(X.shape[1:] == (N_MELS, N_FRAMES) for X in arrays.values()),
    }
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "stats": dict(stats),
        "speaker_overlap": {f"{a}-{b}": len(spk[a] & spk[b]) for a, b in pairs},
        "n_speakers": {s: len(v) for s, v in spk.items()},
        "class_counts": counts.to_dict(orient="index"),
    }
    (OUT / "validation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    lines = ["# Validation report", "", f"**Result: {'PASSED' if report['passed'] else 'FAILED'}**",
             "", "| check | ok |", "|---|---|"]
    lines += [f"| {k} | {'yes' if v else 'NO'} |" for k, v in checks.items()]
    lines += ["", "| split | clips | speakers |", "|---|---|---|"]
    lines += [f"| {s} | {int((df.split == s).sum())} | {len(spk[s])} |" for s in SPLITS]
    lines += ["", "| class | " + " | ".join(SPLITS) + " |", "|---|" + "---|" * len(SPLITS)]
    lines += [f"| {l} | " + " | ".join(str(int(counts.loc[s, l])) for s in SPLITS) + " |"
              for l in labels]
    lines += ["", f"Stats: {json.dumps(dict(stats), ensure_ascii=False)}"]
    (OUT / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report, counts


def plot_balance(counts):
    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ax = counts.T.plot.bar(figsize=(11, 4))
    ax.set_ylabel("clips")
    ax.set_title("Class balance per split")
    plt.tight_layout()
    plt.savefig(fig_dir / "class_balance.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    download()
    meta, split_report = filter_meta(read_metadata())
    keywords, word_counts = choose_keywords(meta)
    if not keywords:
        raise SystemExit("no keyword has enough dev/test clips - lower min_eval_clips in config.yaml")
    labels = keywords + ["_silence_", "_unknown_"]
    print("keywords:", keywords)
    print(word_counts.head(15))
    print("split report:", split_report)

    df = build_index(meta, keywords)
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))

    idx = index_audio()
    stats = {k: 0 for k in ["resampled", "not_mono", "too_long",
                            "padded_train", "padded_dev", "padded_test"]}
    arrays, quiet, kept = {}, [], []
    for split in SPLITS:
        part = df[df.split == split]
        X, keep, q = extract_split(part, split, idx, stats)
        arrays[split] = X
        kept.append(part[keep])
        quiet += q
    df = pd.concat(kept, ignore_index=True)                 # drop clips whose audio is missing
    df["y"] = df.label.map({l: i for i, l in enumerate(labels)})

    report, counts = validate(df, labels, stats, arrays)
    pd.DataFrame(quiet, columns=["link", "label", "rms"]).to_csv(
        OUT / "label_suspects.csv", index=False, encoding="utf-8")
    plot_balance(counts)
    if not report["passed"]:
        raise SystemExit("Validation failed, see outputs/validation_report.md")
    print("validation passed")

    # normalisation statistics from TRAIN only (no leakage into dev/test)
    mean, std = float(arrays["train"].mean()), float(arrays["train"].std())
    (OUT / "norm.json").write_text(json.dumps({"mean": mean, "std": std}, indent=2))
    (OUT / "labels.json").write_text(json.dumps(labels, indent=2))          # ASCII-escaped
    df.drop(columns="y").to_csv(OUT / "splits.csv", index=False, encoding="utf-8")

    hashes = {"config.yaml": file_hash(CONFIG_PATH), "splits.csv": file_hash(OUT / "splits.csv")}
    for csv in sorted((RAW / "splits").rglob("*.csv")):
        hashes[f"mswc/{csv.name}"] = file_hash(csv)
    for split in SPLITS:
        X = ((arrays[split] - mean) / std).astype(np.float16)
        y = df[df.split == split].y.to_numpy(dtype=np.int64)
        assert len(X) == len(y)
        np.save(OUT / f"X_{split}.npy", X)
        np.save(OUT / f"y_{split}.npy", y)
        hashes[f"X_{split}.npy"] = file_hash(OUT / f"X_{split}.npy")
        hashes[f"y_{split}.npy"] = file_hash(OUT / f"y_{split}.npy")

    manifest = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "seed": CFG["seed"],
        "dataset": f"MLCommons Multilingual Spoken Words Corpus, '{LANG}' wav 16 kHz (CC-BY 4.0)",
        "source": CFG["hf_base"],
        "keywords": keywords,
        "split_report": split_report,
        "n_clips": {s: int((df.split == s).sum()) for s in SPLITS},
        "feature_shape": [N_MELS, N_FRAMES],
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__,
                     "pyyaml": yaml.__version__, "matplotlib": matplotlib.__version__},
        "hashes": hashes,
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print(f"done in {manifest['runtime_s']} s -> outputs/")


if __name__ == "__main__":
    main()