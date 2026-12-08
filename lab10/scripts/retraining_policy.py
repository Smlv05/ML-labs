"""Retraining trigger policy.

RETRAIN if ANY of:
  (a) a drift alert happened on each of the last N consecutive calendar days (N = 3), or
  (b) accuracy dropped by more than 5 percentage points vs the Lab 8 baseline
      (measured on the fixed 1000 labelled test images, or on fresh labelled data).

Run from lab10/:   python scripts/retraining_policy.py
"""
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from app.config import CFG, log_dir  # noqa: E402
from app.monitoring import read_jsonl  # noqa: E402


def alert_days(drift_checks: list) -> set:
    return {datetime.fromisoformat(c["time"]).astimezone().date()
            for c in drift_checks if c.get("alert")}


def should_retrain(drift_checks: list, current_accuracy, baseline_accuracy: float,
                   today: date, consecutive_days: int = 3, max_drop: float = 0.05):
    reasons = []
    days = alert_days(drift_checks)
    needed = [today - timedelta(days=i) for i in range(consecutive_days)]
    if all(d in days for d in needed):
        reasons.append(f"drift alert on {consecutive_days} consecutive days "
                       f"({needed[-1]} .. {needed[0]})")
    if current_accuracy is not None and baseline_accuracy - current_accuracy > max_drop:
        reasons.append(f"accuracy drop {baseline_accuracy - current_accuracy:.3f} > {max_drop} "
                       f"(baseline {baseline_accuracy:.3f}, now {current_accuracy:.3f})")
    return bool(reasons), reasons


def current_accuracy_on_fixed_set():
    import numpy as np
    from app.config import MODEL_PATH, TEST_SET_PATH
    from app.model import load_model, predict_proba
    from app.preprocess import to_model_tensor, uint8_to_float
    d = np.load(TEST_SET_PATH)
    probs = predict_proba(load_model(MODEL_PATH), to_model_tensor(uint8_to_float(d["x"])))
    return float((probs.argmax(1) == d["y"]).mean())


def main():
    checks = read_jsonl(log_dir() / "drift_checks.jsonl")
    acc = current_accuracy_on_fixed_set()
    retrain, reasons = should_retrain(
        checks, acc, CFG["lab8_accuracy"], date.today(),
        CFG["retraining"]["consecutive_drift_days"], CFG["retraining"]["max_accuracy_drop"],
    )
    print(f"drift checks: {len(checks)}, alert days: {sorted(str(d) for d in alert_days(checks))}")
    print(f"accuracy now: {acc:.4f}  baseline (Lab 8): {CFG['lab8_accuracy']:.4f}")
    print("DECISION:", "RETRAIN" if retrain else "no retraining needed")
    for r in reasons:
        print("  -", r)


if __name__ == "__main__":
    main()
