"""Task 6: energy + carbon of one training run and one inference run (CodeCarbon)."""
import time

import torch
from codecarbon import OfflineEmissionsTracker

from common import (FashionCNN, RES_DIR, accuracy, check_conditions,
                    get_loaders, load_model, save_json, set_seed,
                    train_one_epoch)

COUNTRY = "POL"           # Poland grid carbon intensity (offline, reproducible)
MIN_INFER_SECONDS = 30    # one test pass is too short for 1 s power sampling


def tracked(name, fn):
    tracker = OfflineEmissionsTracker(project_name=f"lab09_{name}", country_iso_code=COUNTRY,
                                      measure_power_secs=1, output_dir=str(RES_DIR),
                                      output_file="task6_codecarbon.csv", log_level="error")
    tracker.start()
    t0 = time.perf_counter()
    extra = fn()
    dur = time.perf_counter() - t0
    tracker.stop()
    d = tracker.final_emissions_data
    out = {
        "run": name,
        "duration_s": dur,
        "energy_kwh": d.energy_consumed,
        "emissions_kg_co2eq": d.emissions,
        "cpu_energy_kwh": getattr(d, "cpu_energy", None),
        "ram_energy_kwh": getattr(d, "ram_energy", None),
        "cpu_power_w": getattr(d, "cpu_power", None),
        "cpu_model": getattr(d, "cpu_model", None),
        "country": COUNTRY,
    }
    out.update(extra or {})
    print({k: v for k, v in out.items()})
    return out


def main():
    info = check_conditions()
    set_seed()
    train_dl, test_dl = get_loaders()

    # 1) one training run = 1 epoch from scratch
    model_tr = FashionCNN()

    def train():
        train_one_epoch(model_tr, train_dl)
        return {"epochs": 1, "train_images": len(train_dl.dataset),
                "test_acc": accuracy(model_tr, test_dl)}

    train_res = tracked("training", train)

    # 2) inference run = repeated passes over the 10k test set (>= 30 s)
    model = load_model()

    def infer():
        n_images, passes = 0, 0
        t0 = time.perf_counter()
        with torch.inference_mode():
            while time.perf_counter() - t0 < MIN_INFER_SECONDS:
                for x, _ in test_dl:
                    model(x)
                    n_images += x.shape[0]
                passes += 1
        return {"test_passes": passes, "images": n_images}

    inf_res = tracked("inference", infer)

    per_image_kwh = inf_res["energy_kwh"] / inf_res["images"]
    per_pass_kwh = per_image_kwh * len(test_dl.dataset)
    breakeven = train_res["energy_kwh"] / per_image_kwh
    summary = {
        "env": info,
        "training": train_res,
        "inference": inf_res,
        "inference_energy_per_image_kwh": per_image_kwh,
        "inference_energy_per_10k_pass_kwh": per_pass_kwh,
        "inference_co2_per_image_g": inf_res["emissions_kg_co2eq"] / inf_res["images"] * 1000,
        "images_to_match_one_training_epoch": breakeven,
        "limitations": [
            "CPU power on Windows without RAPL / Intel Power Gadget is estimated from TDP x load, not measured",
            "RAM energy is a fixed W-per-GB model, not measured",
            "Grid intensity is a yearly national average for Poland, not the real-time mix",
            "Excludes idle baseline, screen, cooling, embodied (manufacturing) carbon",
            "Sampling every 1 s: very short runs are noisy, so inference was repeated >= 30 s",
        ],
    }
    save_json(summary, "task6_energy.json")
    print(f"\nTraining epoch: {train_res['energy_kwh']*1000:.3f} Wh, "
          f"{train_res['emissions_kg_co2eq']*1000:.3f} g CO2eq")
    print(f"Inference: {per_image_kwh*3.6e9:.4f} mJ per image "
          f"({per_pass_kwh*1000:.4f} Wh per 10k-image pass)")
    print(f"~{breakeven:,.0f} single inferences = one training epoch")


if __name__ == "__main__":
    main()