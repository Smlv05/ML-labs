"""Request logging + drift detection (KS test and PSI) + alerting.

Drift feature: mean pixel intensity of each input image. The reference
distribution is the same feature computed on training images
(data/reference_train_means.npy, made by scripts/make_fixtures.py).
"""
import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

logger = logging.getLogger("lab10.monitoring")


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with bins = quantiles of the reference."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_frac = np.histogram(reference, edges)[0] / len(reference)
    cur_frac = np.histogram(current, edges)[0] / len(current)
    ref_frac = np.clip(ref_frac, 1e-6, None)
    cur_frac = np.clip(cur_frac, 1e-6, None)
    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))


def drift_report(reference, current, ks_p_threshold=0.01, psi_threshold=0.2, bins=10) -> dict:
    ks = ks_2samp(reference, current)
    psi_value = psi(reference, current, bins)
    alert = bool(ks.pvalue < ks_p_threshold or psi_value > psi_threshold)
    return {
        "n_current": int(len(current)),
        "ks_stat": round(float(ks.statistic), 4),
        "ks_p": float(ks.pvalue),
        "psi": round(psi_value, 4),
        "ref_mean": round(float(np.mean(reference)), 4),
        "cur_mean": round(float(np.mean(current)), 4),
        "alert": alert,
    }


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Monitor:
    def __init__(self, log_dir: Path, reference_path: Path, drift_cfg: dict):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.requests_path = self.log_dir / "requests.jsonl"
        self.drift_path = self.log_dir / "drift_checks.jsonl"
        self.alerts_path = self.log_dir / "alerts.jsonl"
        self.cfg = drift_cfg
        self.reference = np.load(reference_path) if Path(reference_path).exists() else None
        self._lock = threading.Lock()
        self._count = 0
        self._recent = []  # recent drift-feature values (in memory, last `window`)

    @staticmethod
    def _append(path: Path, record: dict) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def log_request(self, input_hash: str, prediction: int, confidence: float,
                    latency_ms: float, mean_intensity: float) -> None:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "input_hash": input_hash,
            "prediction": int(prediction),
            "confidence": round(float(confidence), 5),
            "latency_ms": round(float(latency_ms), 3),
            "mean_intensity": round(float(mean_intensity), 5),
        }
        run_check = False
        with self._lock:
            self._append(self.requests_path, record)
            self._recent.append(record["mean_intensity"])
            self._recent = self._recent[-self.cfg["window"]:]
            self._count += 1
            if self._count % self.cfg["check_every"] == 0 and len(self._recent) >= self.cfg["window"]:
                run_check = True
        if run_check:
            self.check_drift()

    def check_drift(self, current=None) -> dict:
        if self.reference is None:
            return {"status": "no reference distribution (run scripts/make_fixtures.py)"}
        with self._lock:
            values = list(self._recent) if current is None else list(current)
        if len(values) < 30:
            return {"status": f"not enough data ({len(values)} requests, need >= 30)"}
        report = drift_report(
            self.reference, np.asarray(values),
            self.cfg["ks_p_threshold"], self.cfg["psi_threshold"], self.cfg["psi_bins"],
        )
        report = {"time": datetime.now(timezone.utc).isoformat(), **report}
        with self._lock:
            self._append(self.drift_path, report)
            if report["alert"]:
                self._append(self.alerts_path, {**report, "type": "DATA_DRIFT"})
        if report["alert"]:
            logger.warning(
                "DRIFT ALERT: KS p=%.2e (<%s?) PSI=%.3f (>%s?) ref_mean=%.3f cur_mean=%.3f",
                report["ks_p"], self.cfg["ks_p_threshold"], report["psi"],
                self.cfg["psi_threshold"], report["ref_mean"], report["cur_mean"],
            )
        else:
            logger.info("drift check OK: KS p=%.3f PSI=%.3f", report["ks_p"], report["psi"])
        return report
