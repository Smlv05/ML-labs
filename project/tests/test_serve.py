"""Tests for the project prototype. Run from project/:  python -m pytest tests -v
Skipped automatically if the model has not been trained yet."""
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

OUT = Path(__file__).resolve().parents[1] / "outputs"
pytestmark = pytest.mark.skipif(not (OUT / "baseline.pt").exists(),
                                reason="run data_pipeline.py and train_baseline.py first")


def wav_bytes(seconds=1.0, sr=16000, channels=1, freq=440.0):
    t = np.arange(int(seconds * sr)) / sr
    sig = (0.3 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    if channels == 2:
        sig = np.stack([sig, sig], axis=1)
    buf = BytesIO()
    wavfile.write(buf, sr, sig)
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from serve import app
    with TestClient(app) as c:
        yield c


def post(client, data):
    return client.post("/predict", content=data, headers={"Content-Type": "audio/wav"})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_valid_wav(client):
    r = post(client, wav_bytes())
    assert r.status_code == 200
    body = r.json()
    assert body["keyword"] in body["probabilities"]
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4


def test_resampled_stereo_44k(client):
    assert post(client, wav_bytes(sr=44100, channels=2)).status_code == 200


def test_short_clip_is_padded(client):
    assert post(client, wav_bytes(seconds=0.3)).status_code == 200


@pytest.mark.parametrize("data", [b"", b"not a wav file at all", wav_bytes(seconds=3.0)],
                         ids=["empty", "not_wav", "too_long_3s"])
def test_bad_input_400(client, data):
    r = post(client, data)
    assert r.status_code == 400
    assert r.json()["detail"]