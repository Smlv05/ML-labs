"""Creates the fixed data files used by tests, load test and drift monitoring:

  data/test_1000.npz              - fixed 1000 Fashion-MNIST TEST images (uint8) + labels
  data/reference_train_means.npy  - mean pixel intensity of 10 000 TRAIN images (drift reference)

Run once from lab10/:   python scripts/make_fixtures.py
(Downloads Fashion-MNIST with torchvision if it's not already in --root.)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from torchvision.datasets import FashionMNIST  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(LAB_DIR / "data" / "raw"),
                    help="where Fashion-MNIST is / will be downloaded (can point to your lab07 data)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = LAB_DIR / "data"
    out.mkdir(exist_ok=True)

    test = FashionMNIST(args.root, train=False, download=True)
    idx = np.sort(rng.choice(len(test), size=1000, replace=False))
    x_test = test.data.numpy()[idx].astype(np.uint8)
    y_test = test.targets.numpy()[idx].astype(np.int64)
    np.savez_compressed(out / "test_1000.npz", x=x_test, y=y_test, idx=idx)
    print(f"saved {out / 'test_1000.npz'}  x={x_test.shape}  class counts={np.bincount(y_test)}")

    train = FashionMNIST(args.root, train=True, download=True)
    tidx = rng.choice(len(train), size=10_000, replace=False)
    means = (train.data.numpy()[tidx].astype(np.float32) / 255.0).mean(axis=(1, 2))
    np.save(out / "reference_train_means.npy", means.astype(np.float32))
    print(f"saved {out / 'reference_train_means.npy'}  mean={means.mean():.4f} std={means.std():.4f}")


if __name__ == "__main__":
    main()
