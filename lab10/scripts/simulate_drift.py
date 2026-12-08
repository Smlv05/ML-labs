"""Drift demonstration.

Phase 1: 300 normal test images        -> drift check should be OK
Phase 2: 300 SHIFTED images (+brightness) -> drift check must ALERT

Everything goes through the real service code, so requests end up in
logs/requests.jsonl, checks in logs/drift_checks.jsonl, alerts in
logs/alerts.jsonl and "DRIFT ALERT" lines in logs/service.log.

Run from lab10/:
    python scripts/simulate_drift.py                      # in-process, no server needed
    python scripts/simulate_drift.py --url http://127.0.0.1:8000   # against running uvicorn
Optional: --backfill-days 3  writes simulated alerts for the 2 previous days too
          (to demo the "3 consecutive days" retraining trigger).
"""
import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from app.config import TEST_SET_PATH, log_dir  # noqa: E402
from app.preprocess import uint8_to_float  # noqa: E402


def shift(images: np.ndarray, brightness: float) -> np.ndarray:
    return np.clip(images + brightness, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None, help="running service URL; default = in-process TestClient")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--brightness", type=float, default=0.3)
    ap.add_argument("--backfill-days", type=int, default=0)
    args = ap.parse_args()

    if args.url:
        import httpx
        client = httpx.Client(base_url=args.url, timeout=30)
        ctx = None
    else:
        from fastapi.testclient import TestClient
        from app.main import app
        ctx = TestClient(app)
        client = ctx.__enter__()  # triggers startup -> model loaded once

    rng = np.random.default_rng(0)
    x = uint8_to_float(np.load(TEST_SET_PATH)["x"])

    def send(images, tag):
        for img in images:
            r = client.post("/predict", json={"image": img.round(4).tolist()})
            r.raise_for_status()
        report = client.get("/drift").json()
        print(f"[{tag}] {json.dumps(report)}")
        return report

    normal = x[rng.choice(len(x), args.n, replace=False)]
    r1 = send(normal, "NORMAL ")
    drifted = shift(x[rng.choice(len(x), args.n, replace=False)], args.brightness)
    r2 = send(drifted, "SHIFTED")

    if args.backfill_days > 1:
        path = log_dir() / "drift_checks.jsonl"
        today = datetime.now(timezone.utc)
        with open(path, "a", encoding="utf-8") as f:
            for d in range(args.backfill_days - 1, 0, -1):
                rec = {**r2, "time": (today - timedelta(days=d)).isoformat(), "simulated": True}
                f.write(json.dumps(rec) + "\n")
        print(f"backfilled {args.backfill_days - 1} earlier days of simulated alerts into {path}")

    print("\nRESULT:",
          "normal ->", "ALERT" if r1.get("alert") else "ok",
          "| shifted ->", "ALERT" if r2.get("alert") else "ok")
    print(f"see {log_dir() / 'alerts.jsonl'} and {log_dir() / 'service.log'}")
    if ctx is not None:
        ctx.__exit__(None, None, None)


if __name__ == "__main__":
    main()
