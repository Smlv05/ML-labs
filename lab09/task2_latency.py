"""Task 2: single-sample latency percentiles, histogram, cold-start effects."""
import json
import subprocess
import sys
import time

T_START = time.perf_counter()  # before heavy imports -> lets us time cold start

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (FIG_DIR, REPS, WARMUP, check_conditions, load_model,
                    percentiles, sample_input, save_json, set_seed, time_fn)

COLD_RUNS = 5


def cold_start_child():
    """Runs in a fresh process: import + load + first 3 inferences."""
    t_import = time.perf_counter() - T_START
    t0 = time.perf_counter()
    model = load_model(verbose=False)
    t_load = time.perf_counter() - t0
    x = sample_input(1)
    firsts = []
    with torch.inference_mode():
        for _ in range(3):
            t0 = time.perf_counter_ns()
            model(x)
            firsts.append((time.perf_counter_ns() - t0) / 1e6)
    print(json.dumps({"import_s": t_import, "load_s": t_load, "first_calls_ms": firsts}))


def main():
    info = check_conditions()
    set_seed()
    model = load_model()
    x = sample_input(1)

    with torch.inference_mode():
        warm, meas = time_fn(lambda: model(x), WARMUP, REPS)

    stats = percentiles(meas)
    print(f"warm-up latencies (ms): {np.round(warm, 3)}")
    print("steady state:", {k: round(v, 4) for k, v in stats.items()})

    # cold start in fresh processes
    cold = []
    for i in range(COLD_RUNS):
        out = subprocess.run([sys.executable, __file__, "--cold"],
                             capture_output=True, text=True, check=True)
        cold.append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(f"cold run {i}: {cold[-1]}")
    first_call = np.array([c["first_calls_ms"][0] for c in cold])

    save_json({
        "env": info,
        "warmup_ms": warm.tolist(),
        "measured_ms": meas.tolist(),
        "steady_state": stats,
        "cold_start_runs": cold,
        "cold_first_call_median_ms": float(np.median(first_call)),
        "cold_vs_p50_ratio": float(np.median(first_call) / stats["p50"]),
    }, "task2_latency.json")

    # --- plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.hist(meas, bins=30, color="#4C72B0", alpha=0.8)
    for k, c in (("p50", "green"), ("p95", "orange"), ("p99", "red")):
        ax.axvline(stats[k], color=c, ls="--", label=f"{k} = {stats[k]:.3f} ms")
    ax.set(title=f"Single-sample latency (n={REPS}, after {WARMUP} warm-up)",
           xlabel="latency (ms)", ylabel="count")
    ax.legend()

    ax = axes[1]
    all_ms = np.concatenate([warm, meas])
    ax.plot(range(len(all_ms)), all_ms, marker=".", lw=0.8)
    ax.axvspan(-0.5, WARMUP - 0.5, color="orange", alpha=0.2, label="warm-up (discarded)")
    ax.axhline(stats["p50"], color="green", ls="--", label="steady-state p50")
    ax.set_yscale("log")
    ax.set(title="Latency per iteration (cold-start effect)",
           xlabel="iteration", ylabel="latency (ms, log)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task2_latency.png", dpi=150)
    print(f"[saved] {FIG_DIR / 'task2_latency.png'}")


if __name__ == "__main__":
    if "--cold" in sys.argv:
        cold_start_child()
    else:
        main()