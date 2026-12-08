"""Train the FP32 baseline (Kyrgyz KWS, MSWC) and write outputs/metrics.json.

Run from project/ after data_pipeline.py:  python train_baseline.py
"""
import json
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from features import CLIP, log_mel  # noqa: E402
from model import KWSBaselineCNN  # noqa: E402

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
OUT = HERE / CFG["output_dir"]
LABELS = json.loads((OUT / "labels.json").read_text())


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(split):
    X = torch.from_numpy(np.load(OUT / f"X_{split}.npy")).unsqueeze(1)   # float16 (N,1,40,98)
    y = torch.from_numpy(np.load(OUT / f"y_{split}.npy"))
    return TensorDataset(X, y)


@torch.no_grad()
def predict(model, dl):
    model.eval()
    preds, ys = [], []
    for x, y in dl:
        preds.append(model(x.float()).argmax(1))
        ys.append(y)
    return torch.cat(preds).numpy(), torch.cat(ys).numpy()


def bench(fn, runs=1000, warmup=50):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95))}


def main():
    t_cfg = CFG["train"]
    set_seed(CFG["seed"])
    g = torch.Generator().manual_seed(CFG["seed"])
    train_dl = DataLoader(load_split("train"), batch_size=t_cfg["batch_size"], shuffle=True,
                          generator=g)
    val_dl = DataLoader(load_split("dev"), batch_size=512)
    test_dl = DataLoader(load_split("test"), batch_size=512)

    model = KWSBaselineCNN(len(LABELS))
    opt = torch.optim.Adam(model.parameters(), lr=t_cfg["lr"], weight_decay=t_cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_cfg["epochs"])
    loss_fn = nn.CrossEntropyLoss()
    ckpt = OUT / "baseline.pt"

    history, best_val = [], 0.0
    for epoch in range(1, t_cfg["epochs"] + 1):
        model.train()
        t0, total, n = time.perf_counter(), 0.0, 0
        for x, y in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(x.float()), y)
            loss.backward()
            opt.step()
            total += loss.item() * y.size(0)
            n += y.size(0)
        sched.step()
        p, yv = predict(model, val_dl)
        val_acc = float((p == yv).mean())
        history.append({"epoch": epoch, "train_loss": total / n, "dev_acc": val_acc,
                        "epoch_s": time.perf_counter() - t0})
        print(f"epoch {epoch}/{t_cfg['epochs']} loss={total / n:.4f} dev_acc={val_acc:.4f} "
              f"({time.perf_counter() - t0:.0f}s)")
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    p, yt = predict(model, test_dl)
    cm = confusion_matrix(yt, p, labels=range(len(LABELS)))
    per_class = {LABELS[i]: float(cm[i, i] / cm[i].sum()) for i in range(len(LABELS))}

    # latency on one thread, batch 1: model alone and feature extraction alone
    torch.set_num_threads(1)
    x1 = test_dl.dataset[0][0].unsqueeze(0).float()
    with torch.no_grad():
        model_lat = bench(lambda: model(x1))
    wave = np.random.default_rng(0).standard_normal(CLIP).astype(np.float32) * 0.1
    feat_lat = bench(lambda: log_mel(wave))

    metrics = {
        "model": "KWSBaselineCNN (FP32)",
        "test_accuracy": round(float((p == yt).mean()), 4),
        "test_macro_f1": round(float(f1_score(yt, p, average="macro")), 4),
        "best_dev_accuracy": round(best_val, 4),
        "majority_class_accuracy": round(float(np.bincount(yt).max() / len(yt)), 4),
        "per_class_recall": {k: round(v, 4) for k, v in per_class.items()},
        "params": sum(q.numel() for q in model.parameters()),
        "model_size_kb": round(ckpt.stat().st_size / 1024, 1),
        "latency_model_batch1_1thread": model_lat,
        "latency_logmel_1thread": feat_lat,
        "keywords": LABELS[:-2],
        "targets_from_proposal": {"accuracy": ">= 0.85", "latency_p95_ms": "<= 50 (incl. log-Mel)",
                                  "size_mb": "<= 5"},
        "epochs": t_cfg["epochs"],
        "torch": torch.__version__,
        "history": history,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=60, fontsize=8)
    ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Test confusion matrix (acc {metrics['test_accuracy']:.3f})")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6)
    fig.tight_layout()
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures" / "confusion_matrix.png", dpi=150)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2,
                     ensure_ascii=False))


if __name__ == "__main__":
    main()