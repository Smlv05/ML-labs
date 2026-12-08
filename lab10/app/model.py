"""Model artifact = TorchScript file (artifacts/model.pt).

TorchScript is used so the service does not need the Python class of the
Lab 7/8 model - only the exported file (see scripts/export_model.py).
"""
import hashlib
from pathlib import Path

import numpy as np
import torch


def load_model(path: Path) -> torch.jit.ScriptModule:
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {path}. Run scripts/export_model.py first."
        )
    model = torch.jit.load(str(path), map_location="cpu")
    model.eval()
    return model


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


@torch.inference_mode()
def predict_proba(model, x: torch.Tensor) -> np.ndarray:
    """x: (N,1,28,28) normalised tensor -> (N,10) probabilities."""
    logits = model(x)
    return torch.softmax(logits.float(), dim=1).cpu().numpy()
