"""Task 3: throughput vs batch size; find where it stops improving."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import (FIG_DIR, RES_DIR, REPS, WARMUP, check_conditions,
                    load_model, percentiles, sample_input, save_json, set_seed,
                    time_fn)

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
PLATEAU_GAIN = 0.10  # "stops improving" = next doubling gives < 10% more throughput


def main():
    info = check_conditions()
    set_seed()
    model = load_model()
    rows = []
    with torch.inference_mode():
        for b in BATCHES:
            x = sample_input(b)
            _, meas = time_fn(lambda: model(x), WARMUP, REPS)
            s = percentiles(meas)
            rows.append({
                "batch": b,
                "p50_ms": s["p50"],
                "p95_ms": s["p95"],
                "throughput_p50": b / (s["p50"] / 1000),  # samples/s
                "throughput_p95": b / (s["p95"] / 1000),  # pessimistic
                "ms_per_sample": s["p50"] / b,
            })
            print(f"batch {b:4d}: p50 {s['p50']:.3f} ms -> {rows[-1]['throughput_p50']:.0f} samples/s")

    df = pd.DataFrame(rows)
    df["gain_vs_prev"] = df["throughput_p50"].pct_change()
    df.to_csv(RES_DIR / "task3_throughput.csv", index=False)

    plateau = None
    for i in range(1, len(df)):
        if df.loc[i, "gain_vs_prev"] < PLATEAU_GAIN:
            plateau = int(df.loc[i - 1, "batch"])
            break
    best = int(df.loc[df["throughput_p50"].idxmax(), "batch"])
    print(f"throughput stops improving after batch = {plateau}; peak at batch = {best}")
    save_json({"env": info, "plateau_batch": plateau, "peak_batch": best,
               "rule": f"next doubling gives < {PLATEAU_GAIN:.0%} gain",
               "rows": rows}, "task3_throughput.json")

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(df["batch"], df["throughput_p50"], "o-", label="throughput (p50)")
    ax1.fill_between(df["batch"], df["throughput_p95"], df["throughput_p50"],
                     alpha=0.2, label="p95..p50 band")
    if plateau:
        ax1.axvline(plateau, color="red", ls="--", label=f"plateau ≈ batch {plateau}")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(BATCHES, [str(b) for b in BATCHES])
    ax1.set(xlabel="batch size", ylabel="samples / s",
            title="Throughput vs batch size (Fashion-MNIST CNN, CPU)")
    ax2 = ax1.twinx()
    ax2.plot(df["batch"], df["p50_ms"], "s--", color="gray", alpha=0.6, label="batch latency p50")
    ax2.set_ylabel("batch latency p50 (ms)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task3_throughput.png", dpi=150)
    print(f"[saved] {FIG_DIR / 'task3_throughput.png'}")


if __name__ == "__main__":
    main()