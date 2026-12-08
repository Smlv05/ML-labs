"""Exports the final Lab 7 model to TorchScript -> lab10/artifacts/model.pt
and writes the EXACT training normalisation (mean/std) into config.json.

Run from lab10/:
    python scripts/export_model.py                      # lists available checkpoints
    python scripts/export_model.py --ckpt <file>.pt     # export (architecture auto-detected)
    python scripts/export_model.py --ckpt <file>.pt --arch small   # force SmallCNN / big = BigCNN
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

LAB_DIR = Path(__file__).resolve().parents[1]
LAB07 = LAB_DIR.parent / "lab07"
sys.path.insert(0, str(LAB07))

from common import BigCNN, SmallCNN, evaluate, load_fashion_mnist  # noqa: E402  (lab07/common.py)

ARCHS = {"small": SmallCNN, "big": BigCNN}
CKPT_DIR = LAB07 / "checkpoints"


def list_checkpoints():
    files = sorted(CKPT_DIR.glob("*.pt")) + sorted(CKPT_DIR.glob("*.pth"))
    print(f"Checkpoints in {CKPT_DIR}:")
    for p in files:
        print(f"  {p.name:40s} {p.stat().st_size / 1024:8.1f} KB")
    print("\nRun again with:  python scripts/export_model.py --ckpt <name>")


def fold_prune_masks(sd: dict) -> dict:
    """torch.nn.utils.prune leaves weight_orig + weight_mask -> turn back into plain weight."""
    out = {}
    for k, v in sd.items():
        if k.endswith("_orig"):
            base = k[: -len("_orig")]
            out[base] = v * sd[base + "_mask"]
        elif not k.endswith("_mask"):
            out[k] = v
    return out


def load_any(path: Path, arch):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, torch.nn.Module):  # whole model was saved with torch.save(model)
        return obj, type(obj).__name__
    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    sd = fold_prune_masks(obj)
    errors = []
    for name in ([arch] if arch else ["small", "big"]):
        model = ARCHS[name]()
        try:
            model.load_state_dict(sd)
            return model, ARCHS[name].__name__
        except RuntimeError as e:
            errors.append(f"{name}: {str(e).splitlines()[0]}")
    raise SystemExit("Could not load checkpoint into SmallCNN or BigCNN:\n  " + "\n  ".join(errors))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="file name in lab07/checkpoints/ (or full path)")
    ap.add_argument("--arch", choices=list(ARCHS), help="force architecture (default: auto)")
    args = ap.parse_args()
    if not args.ckpt:
        list_checkpoints()
        return

    path = Path(args.ckpt)
    if not path.is_absolute() and not path.exists():
        path = CKPT_DIR / args.ckpt
    model, arch_name = load_any(path, args.arch)
    model.eval()
    print(f"loaded {path.name} as {arch_name}")

    # 1) TorchScript export + check that it matches eager PyTorch
    with torch.no_grad():
        scripted = torch.jit.trace(model, torch.randn(1, 1, 28, 28))
        x = torch.randn(8, 1, 28, 28)
        diff = (scripted(x) - model(x)).abs().max().item()
    out = LAB_DIR / "artifacts" / "model.pt"
    out.parent.mkdir(exist_ok=True)
    scripted.save(str(out))
    print(f"saved {out} ({out.stat().st_size / 1024:.1f} KB), max |eager - script| = {diff:.2e}")

    # 2) exact normalisation used in Lab 7 training -> config.json
    data = load_fashion_mnist()
    mean, std = data["stats"]
    cfg_path = LAB_DIR / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["norm_mean"], cfg["norm_std"] = round(float(mean), 6), round(float(std), 6)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"config.json: norm_mean={cfg['norm_mean']}, norm_std={cfg['norm_std']}")

    # 3) accuracy checks
    print(f"accuracy on full 10k test set: {evaluate(scripted, data['test']):.4f}")
    test_file = LAB_DIR / "data" / "test_1000.npz"
    if test_file.exists():
        d = np.load(test_file)
        xt = (torch.from_numpy(d["x"]).float().div(255.0).unsqueeze(1) - mean) / std
        with torch.no_grad():
            pred = scripted(xt).argmax(1).numpy()
        print(f"accuracy on fixed 1000 test images: {(pred == d['y']).mean():.4f}")


if __name__ == "__main__":
    main()
