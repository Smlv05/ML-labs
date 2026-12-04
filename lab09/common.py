"""Shared helpers for Lab 9: model, data, environment info, timing, stats."""
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- config
LAB_DIR = Path(__file__).resolve().parent
REPO_DIR = LAB_DIR.parent
DATA_DIR = REPO_DIR / "data"
FIG_DIR = LAB_DIR / "figures"
RES_DIR = LAB_DIR / "results"
ART_DIR = LAB_DIR / "artifacts"
for d in (FIG_DIR, RES_DIR, ART_DIR):
    d.mkdir(exist_ok=True)

# FP32 baseline weights from Lab 7 and their ONNX export from Lab 8.
# (Lab 8 saved only the ONNX file, the PyTorch weights live in lab07.)
LAB8_STATE_DICT = REPO_DIR / "lab07" / "checkpoints" / "baseline.pt"
LAB8_ONNX = REPO_DIR / "lab08" / "export" / "baseline.onnx"
FALLBACK_STATE_DICT = ART_DIR / "fashion_cnn.pt"

SEED = 42
WARMUP = 10
REPS = 100


# ---------------------------------------------------------------- model
class FashionCNN(nn.Module):
    """Lab 7 baseline CNN, rebuilt from the keys of lab07/checkpoints/baseline.pt.

    features:   conv(1,32)-BN-ReLU-conv(32,64)-BN-ReLU-Pool-conv(64,128)-BN-ReLU-Pool-
                conv(128,128)-BN-ReLU[-Pool]  -> 128 x 3 x 3 = 1152
    classifier: Flatten-Dropout-Linear(1152,640)-ReLU-Dropout-Linear(640,10)

    The checkpoint only stores weights, not padding, so two variants give 3x3:
      padding=1 + final pool : 28 -> 14 -> 7 -> 3
      padding=0, no final pool: 26 -> 24 -> 12 -> 10 -> 5 -> 3
    load_model() tries both and keeps the one that matches the Lab 8 ONNX.
    """

    def __init__(self, num_classes: int = 10, padding: int = 1, dropout: float = 0.3):
        super().__init__()
        p = padding
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=p), nn.BatchNorm2d(32), nn.ReLU(),       # 0,1,2
            nn.Conv2d(32, 64, 3, padding=p), nn.BatchNorm2d(64), nn.ReLU(),      # 3,4,5
            nn.MaxPool2d(2),                                                     # 6
            nn.Conv2d(64, 128, 3, padding=p), nn.BatchNorm2d(128), nn.ReLU(),    # 7,8,9
            nn.MaxPool2d(2),                                                     # 10
            nn.Conv2d(128, 128, 3, padding=p), nn.BatchNorm2d(128), nn.ReLU(),   # 11,12,13
            nn.MaxPool2d(2) if p == 1 else nn.Identity(),                        # 14
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),                                   # 0,1
            nn.Linear(128 * 3 * 3, 640), nn.ReLU(), nn.Dropout(dropout),         # 2,3,4
            nn.Linear(640, num_classes),                                         # 5
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_loaders(batch_size: int = 128):
    from torchvision import datasets, transforms

    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.2860,), (0.3530,))])
    train = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=tf)
    g = torch.Generator().manual_seed(SEED)
    train_dl = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True, generator=g)
    test_dl = torch.utils.data.DataLoader(test, batch_size=1000, shuffle=False)
    return train_dl, test_dl


def train_one_epoch(model, train_dl, lr: float = 1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for x, y in train_dl:
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    model.eval()
    return model


@torch.inference_mode()
def accuracy(model, test_dl):
    model.eval()
    correct = total = 0
    for x, y in test_dl:
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def _onnx_diff(model: nn.Module) -> float:
    """Max |model - Lab 8 ONNX| on a fixed input (inf if ONNX unavailable)."""
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(LAB8_ONNX), providers=["CPUExecutionProvider"])
        x = sample_input(4)
        with torch.inference_mode():
            ref = model(x).numpy()
        out = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
        return float(np.abs(ref - out).max())
    except Exception:
        return float("inf")


def load_model(verbose: bool = True) -> nn.Module:
    """Load the Lab 7 FP32 baseline; fall back to a 2-epoch baseline if needed."""
    for path in (LAB8_STATE_DICT, FALLBACK_STATE_DICT):
        if not path.exists():
            continue
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, nn.Module):
            obj = obj.state_dict()
        if isinstance(obj, dict) and "state_dict" in obj:
            obj = obj["state_dict"]
        best = None
        for pad in (1, 0):
            m = FashionCNN(padding=pad)
            try:
                m.load_state_dict(obj)
                m.eval()
                m(sample_input(1))  # forward must run without shape errors
            except Exception:
                continue
            diff = _onnx_diff(m)
            if verbose:
                print(f"[model] {path.name}: padding={pad} loads, max diff vs Lab 8 ONNX = {diff:.2e}")
            if best is None or diff < best[0]:
                best = (diff, m)
        if best is not None:
            if verbose:
                print(f"[model] using {path} (padding={best[1].features[0].padding[0]})")
            return best[1]
        print(f"[model] could not load {path} into FashionCNN")
    print("[model] training fallback FashionCNN for 2 epochs (one-time)...")
    model = FashionCNN()
    set_seed()
    train_dl, test_dl = get_loaders()
    for _ in range(2):
        train_one_epoch(model, train_dl)
    print(f"[model] fallback test accuracy = {accuracy(model, test_dl):.4f}")
    torch.save(model.state_dict(), FALLBACK_STATE_DICT)
    return model.eval()


def sample_input(batch: int = 1) -> torch.Tensor:
    """Fixed, seeded input with the real image shape."""
    g = torch.Generator().manual_seed(SEED)
    return torch.randn(batch, 1, 28, 28, generator=g)


# ---------------------------------------------------------------- env info
def cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if platform.system() == "Linux":
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def env_info() -> dict:
    info = {
        "cpu": cpu_name(),
        "logical_cores": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "seed": SEED,
        "warmup": WARMUP,
        "reps": REPS,
    }
    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        bat = psutil.sensors_battery()
        info["plugged_in"] = None if bat is None else bat.power_plugged
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
    except ImportError:
        pass
    return info


def check_conditions():
    info = env_info()
    if info.get("plugged_in") is False:
        print("WARNING: laptop is on battery - plug it in (protocol requirement).")
    print("[env]", json.dumps(info))
    return info


# ---------------------------------------------------------------- timing/stats
def time_fn(fn, warmup: int = WARMUP, reps: int = REPS):
    """Return (warmup_ms, measured_ms) arrays, timed with perf_counter_ns."""
    warm, meas = [], []
    for i in range(warmup + reps):
        t0 = time.perf_counter_ns()
        fn()
        dt = (time.perf_counter_ns() - t0) / 1e6
        (warm if i < warmup else meas).append(dt)
    return np.array(warm), np.array(meas)


def percentiles(x) -> dict:
    x = np.asarray(x)
    return {
        "p50": float(np.percentile(x, 50)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def save_json(obj, name: str):
    path = RES_DIR / name
    path.write_text(json.dumps(obj, indent=2))
    print(f"[saved] {path}")