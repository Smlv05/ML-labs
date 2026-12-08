"""Unit tests for drift detection and retraining policy (no model needed)."""
from datetime import date, datetime, timedelta

import numpy as np

from app.monitoring import Monitor, drift_report, psi
from scripts.retraining_policy import should_retrain

CFG = {"window": 200, "check_every": 100, "ks_p_threshold": 0.01, "psi_threshold": 0.2, "psi_bins": 10}


def test_no_drift_same_distribution():
    rng = np.random.default_rng(0)
    ref, cur = rng.normal(0.29, 0.08, 10_000), rng.normal(0.29, 0.08, 200)
    rep = drift_report(ref, cur)
    assert rep["alert"] is False and rep["psi"] < 0.2


def test_drift_detected_after_shift():
    rng = np.random.default_rng(0)
    ref, cur = rng.normal(0.29, 0.08, 10_000), rng.normal(0.29, 0.08, 200) + 0.2
    rep = drift_report(ref, cur)
    assert rep["alert"] is True and rep["ks_p"] < 0.01 and rep["psi"] > 0.2


def test_psi_zero_for_identical():
    x = np.linspace(0, 1, 1000)
    assert psi(x, x) < 1e-6


def test_monitor_writes_alert(tmp_path):
    rng = np.random.default_rng(1)
    np.save(tmp_path / "ref.npy", rng.normal(0.29, 0.08, 5000))
    m = Monitor(tmp_path / "logs", tmp_path / "ref.npy", CFG)
    rep = m.check_drift(current=rng.normal(0.6, 0.08, 200))
    assert rep["alert"] is True
    assert (tmp_path / "logs" / "alerts.jsonl").exists()


def _checks(days_ago):
    now = datetime.now().astimezone()
    return [{"time": (now - timedelta(days=d)).isoformat(), "alert": True} for d in days_ago]


def test_retrain_after_3_consecutive_drift_days():
    retrain, _ = should_retrain(_checks([0, 1, 2]), 0.90, 0.90, date.today())
    assert retrain


def test_no_retrain_if_gap_in_days():
    retrain, _ = should_retrain(_checks([0, 2, 3]), 0.90, 0.90, date.today())
    assert not retrain


def test_retrain_on_accuracy_drop():
    retrain, reasons = should_retrain([], 0.84, 0.90, date.today())
    assert retrain and "accuracy" in reasons[0]
    assert not should_retrain([], 0.86, 0.90, date.today())[0]
