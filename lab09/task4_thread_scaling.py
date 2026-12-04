"""Task 4: CPU thread scaling vs ideal linear speedup."""
import os

import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import (FIG_DIR, RES_DIR, REPS, WARMUP, check_conditions,
                    load_model, percentiles, sample_input, save_json, set_seed,
                    time_fn)

MAX_T = os.cpu_count()
THREADS = sorted({t for t in [1, 2, 4, 8, MAX_T] if t <= MAX_T})
BATCHES = [1, 64]  # single sample (latency) and a batch with enough parallel work


def main():
    default_threads = torch.get_num_threads()
    info = check_conditions()
    set_seed()
    model = load_model()
    rows = []
    with torch.inference_mode():
        for b in BATCHES:
            x = sample_input(b)
            for t in THREADS:
                torch.set_num_threads(t)
                _, meas = time_fn(lambda: model(x), WARMUP, REPS)
                s = percentiles(meas)
                rows.append({"batch": b, "threads": t, "p50_ms": s["p50"], "p95_ms": s["p95"]})
                print(f"batch {b:3d}, threads {t:2d}: p50 {s['p50']:.3f} ms")
    torch.set_num_threads(default_threads)

    df = pd.DataFrame(rows)
    df["speedup"] = df.groupby("batch")["p50_ms"].transform(lambda s: s.iloc[0] / s)
    df["efficiency"] = df["speedup"] / df["threads"]
    df.to_csv(RES_DIR / "task4_threads.csv", index=False)
    save_json({"env": info, "threads": THREADS, "rows": df.to_dict("records")},
              "task4_threads.json")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(THREADS, THREADS, "k--", label="ideal linear")
    for b, g in df.groupby("batch"):
        ax.plot(g["threads"], g["speedup"], "o-", label=f"batch {b}")
    ax.set_xticks(THREADS)
    ax.set(xlabel="intra-op threads", ylabel="speedup vs 1 thread (p50)",
           title=f"Thread scaling ({info['cpu']})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task4_threads.png", dpi=150)
    print(f"[saved] {FIG_DIR / 'task4_threads.png'}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()