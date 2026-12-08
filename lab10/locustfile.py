"""Locust load test for POST /predict.

Usually started by scripts/run_loadtest.py; manual run with web UI:
    locust -f locustfile.py --host http://127.0.0.1:8000
"""
import random
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, task

_data = np.load(Path(__file__).resolve().parent / "data" / "test_1000.npz")
PAYLOADS = [{"image": (img.astype(np.float32) / 255.0).round(4).tolist()} for img in _data["x"][:200]]


class InferenceUser(HttpUser):
    wait_time = constant(0)  # closed loop: every user fires the next request immediately

    @task
    def predict(self):
        self.client.post("/predict", json=random.choice(PAYLOADS), name="/predict")
