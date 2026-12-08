"""API tests with FastAPI TestClient."""
import json

import numpy as np


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict_valid(client, valid_image):
    r = client.post("/predict", json={"image": valid_image})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["prediction"] <= 9
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-4
    assert body["confidence"] == max(body["probabilities"])
    assert isinstance(body["label"], str) and body["latency_ms"] > 0


def test_predict_wrong_shape_400(client):
    r = client.post("/predict", json={"image": np.zeros((10, 10)).tolist()})
    assert r.status_code == 400
    assert "shape" in r.json()["detail"]


def test_predict_out_of_range_400(client):
    r = client.post("/predict", json={"image": np.full((28, 28), 255.0).tolist()})
    assert r.status_code == 400
    assert "[0, 1]" in r.json()["detail"]


def test_predict_missing_field_400(client):
    r = client.post("/predict", json={"pixels": []})
    assert r.status_code == 400


def test_predict_not_numbers_400(client):
    r = client.post("/predict", json={"image": [["a"] * 28] * 28})
    assert r.status_code == 400


def test_predict_is_logged(client, valid_image, log_dir):
    client.post("/predict", json={"image": valid_image})
    lines = (log_dir / "requests.jsonl").read_text(encoding="utf-8").strip().splitlines()
    last = json.loads(lines[-1])
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms"):
        assert key in last
