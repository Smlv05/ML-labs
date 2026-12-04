"""Task 7: PyTorch vs ONNX Runtime under the same protocol, with honest stats."""
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch

from common import (ART_DIR, FIG_DIR, LAB8_ONNX, REPS, SEED, WARMUP,
                    check_conditions, load_model, percentiles, sample_input,
                    save_json, set_seed, time_fn)

TRIALS = 5            
THREADS = 4           
USE_LAB8_ONNX = True  
N_BOOT = 10_000


def export_onnx(model, path):
    torch.onnx.export(model, sample_input(1), str(path), input_names=["input"],
                      output_names=["logits"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    return path


def boot_ci_median_diff(a, b, n=N_BOOT, seed=SEED):
    """95% bootstrap CI for median(a) - median(b)."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        diffs[i] = (np.median(rng.choice(a, a.size)) - np.median(rng.choice(b, b.size)))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    info = check_conditions()
    set_seed()
    torch.set_num_threads(THREADS)
    model = load_model()

    onnx_path = LAB8_ONNX if (USE_LAB8_ONNX and LAB8_ONNX.exists()) else \
        export_onnx(model, ART_DIR / "fashion_cnn_fp32.onnx")
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    x_t = sample_input(1)
    x_np = x_t.numpy()  # conversion done once, outside the timed region

    with torch.inference_mode():
        ref = model(x_t).numpy()
    out = sess.run(None, {in_name: x_np})[0]
    max_abs = float(np.abs(ref - out).max())
    print(f"[check] max |PyTorch - ORT| = {max_abs:.2e}  (same model if ~1e-5 or less)")

    runners = {
        "pytorch": lambda: model(x_t),
        "onnxruntime": lambda: sess.run(None, {in_name: x_np}),
    }
    trials = {k: [] for k in runners}
    with torch.inference_mode():
        for t in range(TRIALS):
            order = list(runners) if t % 2 == 0 else list(runners)[::-1]
            for name in order:
                _, meas = time_fn(runners[name], WARMUP, REPS)
                trials[name].append(meas)
                print(f"trial {t} {name:12s} p50 {np.median(meas):.4f} ms")

    res = {"env": info, "threads": THREADS, "onnx_file": str(onnx_path),
           "max_abs_output_diff": max_abs, "trials": TRIALS, "per_runtime": {}}
    for name, ts in trials.items():
        meds = np.array([np.median(m) for m in ts])
        res["per_runtime"][name] = {
            "pooled": percentiles(np.concatenate(ts)),
            "trial_medians_ms": meds.tolist(),
            "run_to_run_range_ms": float(meds.max() - meds.min()),
            "run_to_run_cv_pct": float(100 * meds.std(ddof=1) / meds.mean()),
        }

    pt_meds = np.array(res["per_runtime"]["pytorch"]["trial_medians_ms"])
    ox_meds = np.array(res["per_runtime"]["onnxruntime"]["trial_medians_ms"])
    diff = float(np.median(pt_meds) - np.median(ox_meds))  # >0 -> ORT faster
    noise = max(res["per_runtime"]["pytorch"]["run_to_run_range_ms"],
                res["per_runtime"]["onnxruntime"]["run_to_run_range_ms"])
    ci = boot_ci_median_diff(np.concatenate(trials["pytorch"]),
                             np.concatenate(trials["onnxruntime"]))
    separated = pt_meds.min() > ox_meds.max() or ox_meds.min() > pt_meds.max()
    exceeds = abs(diff) > noise and (ci[0] > 0 or ci[1] < 0) and separated
    faster = "onnxruntime" if diff > 0 else "pytorch"
    res["comparison"] = {
        "median_diff_ms_pt_minus_ort": diff,
        "speedup_pt_over_ort": float(np.median(pt_meds) / np.median(ox_meds)),
        "run_to_run_noise_ms": noise,
        "bootstrap95_ci_ms": ci,
        "trial_ranges_do_not_overlap": bool(separated),
        "difference_exceeds_variation": bool(exceeds),
        "verdict": (f"{faster} is faster by {abs(diff):.4f} ms; this EXCEEDS run-to-run variation"
                    if exceeds else
                    f"difference {abs(diff):.4f} ms does NOT clearly exceed run-to-run "
                    f"variation ({noise:.4f} ms) - no honest winner claim"),
    }
    print("\n" + res["comparison"]["verdict"])
    print(f"bootstrap 95% CI of (PT - ORT) median: [{ci[0]:.4f}, {ci[1]:.4f}] ms")
    save_json(res, "task7_pt_vs_ort.json")

    # --- plot: per-trial boxplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [3, 1]})
    data, labels, colors = [], [], []
    for t in range(TRIALS):
        for name, c in (("pytorch", "#4C72B0"), ("onnxruntime", "#DD8452")):
            data.append(trials[name][t])
            labels.append(f"{'PT' if name == 'pytorch' else 'ORT'} t{t}")
            colors.append(c)
    bp = axes[0].boxplot(data, labels=labels, showfliers=False, patch_artist=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    axes[0].set(ylabel="latency (ms)", title=f"Single-sample latency per trial ({THREADS} threads)")
    axes[0].tick_params(axis="x", rotation=45)

    for i, (name, meds) in enumerate((("PyTorch", pt_meds), ("ONNX RT", ox_meds))):
        axes[1].scatter([i] * len(meds), meds, s=40)
        axes[1].hlines(np.median(meds), i - 0.25, i + 0.25, color="k")
    axes[1].set_xticks([0, 1], ["PyTorch", "ONNX RT"])
    axes[1].set(ylabel="trial median (ms)", title="Run-to-run variation")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task7_pt_vs_ort.png", dpi=150)
    print(f"[saved] {FIG_DIR / 'task7_pt_vs_ort.png'}")


if __name__ == "__main__":
    main()