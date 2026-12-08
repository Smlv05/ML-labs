"""Input schema + preprocessing.

Input schema : 28x28 grayscale, float32, values already scaled to [0, 1]
               (same as torchvision ToTensor()).
Model input  : (N, 1, 28, 28) float32, standardised with (x - mean) / std
               exactly like in training (mean/std live in config.json).
"""
import hashlib

import numpy as np
import torch

from .config import CFG

HEIGHT = WIDTH = 28
MEAN = float(CFG["norm_mean"])
STD = float(CFG["norm_std"])


class InputError(ValueError):
    """Raised for anything that violates the input schema -> HTTP 400."""


def validate_image(image) -> np.ndarray:
    """Return a (28, 28) float32 array or raise InputError with a clear message."""
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError):
        raise InputError("image must be a 28x28 list of numbers (rows have different lengths?)")

    if arr.shape != (HEIGHT, WIDTH):
        raise InputError(f"image must have shape (28, 28), got {tuple(arr.shape)}")
    if not np.isfinite(arr).all():
        raise InputError("image contains NaN or infinite values")
    lo, hi = float(arr.min()), float(arr.max())
    if lo < 0.0 or hi > 1.0:
        raise InputError(f"pixel values must be in [0, 1], got min={lo:.4f}, max={hi:.4f}")
    return arr


def uint8_to_float(images: np.ndarray) -> np.ndarray:
    """Raw Fashion-MNIST pixels 0..255 -> float32 0..1 (what clients must send)."""
    return images.astype(np.float32) / 255.0


def to_model_tensor(images: np.ndarray) -> torch.Tensor:
    """(28,28) or (N,28,28) float32 in [0,1] -> normalised (N,1,28,28) tensor."""
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None]
    t = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(1)
    return (t - MEAN) / STD


def input_hash(arr: np.ndarray) -> str:
    """Short, deterministic fingerprint of the input (we log this, not raw pixels)."""
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]
