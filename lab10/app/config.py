"""Loads config.json once. Paths are resolved relative to the lab10/ folder."""
import json
import os
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
CFG = json.loads((LAB_DIR / "config.json").read_text(encoding="utf-8"))

MODEL_PATH = LAB_DIR / CFG["model_path"]
DATA_DIR = LAB_DIR / "data"
TEST_SET_PATH = DATA_DIR / "test_1000.npz"
REFERENCE_PATH = DATA_DIR / "reference_train_means.npy"


def log_dir() -> Path:
    """Tests point this to a temp folder via LAB10_LOG_DIR, so they don't touch real logs."""
    return Path(os.environ.get("LAB10_LOG_DIR", LAB_DIR / "logs"))


def regression_threshold() -> float:
    return CFG["lab8_accuracy"] - CFG["regression_margin"]
