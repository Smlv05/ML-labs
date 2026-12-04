"""Task 5: roofline-style experiment (matmul = compute, element-wise add = memory)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import (FIG_DIR, RES_DIR, check_conditions, save_json, set_seed,
                    time_fn)

# ------------------------------------------------------------------ fill in!
# Peak compute (FP32) = cores x clock (GHz) x FLOPs/cycle/core.
#   AVX2 + 2 FMA units (most Intel Core / AMD Zen2+): 2 units x 8 floats x 2 = 32
#   AVX-512 with 2 FMA units: 64
# Use P-cores and base or all-core turbo clock and STATE WHICH in the report.
CORES = 6            # physical cores (e.g. i5-11400H = 6)
CLOCK_GHZ = 2.7      # base clock from ark.intel.com / amd.com
FLOPS_PER_CYCLE = 32
PEAK_GFLOPS = CORES * CLOCK_GHZ * FLOPS_PER_CYCLE
# Peak memory bandwidth = channels x MT/s x 8 bytes. DDR4-3200 dual channel = 51.2 GB/s
PEAK_BW_GBS = 2 * 3200e6 * 8 / 1e9
# ---------------------------------------------------------------------------

MATMUL_SIZES = [128, 256, 512, 1024, 2048]
ADD_SIZES = [2**16, 2**20, 2**22, 2**24, 2**25]  # floats; 2**25 = 128 MB per tensor


def median_s(fn, n_big: bool):
    reps = 30 if n_big else 100
    _, meas = time_fn(fn, warmup=10, reps=reps)
    return float(np.median(meas)) / 1000, float(np.percentile(meas, 95)) / 1000


def main():
    info = check_conditions()
    set_seed()
    torch.set_num_threads(torch.get_num_threads())  # use all default threads
    ridge = PEAK_GFLOPS / PEAK_BW_GBS  # FLOP/byte where roofs meet
    rows = []

    for n in MATMUL_SIZES:
        a, b = torch.randn(n, n), torch.randn(n, n)
        c = torch.empty(n, n)
        t, t95 = median_s(lambda: torch.matmul(a, b, out=c), n >= 1024)
        flops = 2 * n**3
        bytes_ = 3 * 4 * n * n  # read A, B, write C (minimum traffic)
        rows.append({"kind": "matmul", "size": n, "time_ms": t * 1e3,
                     "gflops": flops / t / 1e9, "gbs": bytes_ / t / 1e9,
                     "intensity": flops / bytes_})
        print(f"matmul n={n:5d}: {t*1e3:8.3f} ms  {flops/t/1e9:8.1f} GFLOP/s")

    for N in ADD_SIZES:
        a, b = torch.randn(N), torch.randn(N)
        c = torch.empty(N)
        t, t95 = median_s(lambda: torch.add(a, b, out=c), N >= 2**24)
        bytes_ = 3 * 4 * N  # read a, read b, write c, float32
        rows.append({"kind": "add", "size": N, "time_ms": t * 1e3,
                     "gflops": N / t / 1e9, "gbs": bytes_ / t / 1e9,
                     "intensity": N / bytes_})
        print(f"add N={N:9d}: {t*1e3:8.3f} ms  {bytes_/t/1e9:8.1f} GB/s")

    df = pd.DataFrame(rows)
    df["bound"] = np.where(df["intensity"] < ridge, "memory-bound", "compute-bound")
    df["attainable_gflops"] = np.minimum(PEAK_GFLOPS, df["intensity"] * PEAK_BW_GBS)
    df["pct_of_roof"] = 100 * df["gflops"] / df["attainable_gflops"]
    df.to_csv(RES_DIR / "task5_roofline.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(f"\npeak {PEAK_GFLOPS:.1f} GFLOP/s, peak BW {PEAK_BW_GBS:.1f} GB/s, "
          f"ridge point {ridge:.2f} FLOP/byte")
    save_json({"env": info, "peak_gflops": PEAK_GFLOPS, "peak_bw_gbs": PEAK_BW_GBS,
               "peak_inputs": {"cores": CORES, "clock_ghz": CLOCK_GHZ,
                               "flops_per_cycle": FLOPS_PER_CYCLE},
               "ridge_flop_per_byte": ridge, "rows": df.to_dict("records")},
              "task5_roofline.json")

    # --- roofline plot
    ai = np.logspace(-2, 3, 200)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.loglog(ai, np.minimum(PEAK_GFLOPS, ai * PEAK_BW_GBS), "k-", lw=2, label="roofline")
    ax.axvline(ridge, color="gray", ls=":", label=f"ridge = {ridge:.1f} FLOP/B")
    for kind, marker in (("matmul", "o"), ("add", "s")):
        g = df[df["kind"] == kind]
        ax.loglog(g["intensity"], g["gflops"], marker, ms=8, label=kind)
        for _, r in g.iterrows():
            lbl = f"n={r['size']}" if kind == "matmul" else f"2^{int(np.log2(r['size']))}"
            ax.annotate(lbl, (r["intensity"], r["gflops"]), textcoords="offset points",
                        xytext=(5, -10), fontsize=8)
    ax.set(xlabel="arithmetic intensity (FLOP/byte)", ylabel="achieved GFLOP/s",
           title=f"Roofline: {info['cpu']}")
    ax.legend(loc="lower right")
    ax.grid(which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task5_roofline.png", dpi=150)
    print(f"[saved] {FIG_DIR / 'task5_roofline.png'}")


if __name__ == "__main__":
    main()