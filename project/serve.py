"""Deployed prototype (Lab 10 project milestone): Kyrgyz keyword spotting as a REST service.

Run from project/ (after data_pipeline.py and train_baseline.py):
    python -m uvicorn serve:app --port 8001
Docs: http://127.0.0.1:8001/docs

POST /predict   body = raw WAV file bytes (Content-Type: audio/wav)
                any sample rate (resampled to 16 kHz), mono or stereo, at most 2 s
GET  /health
"""
import hashlib
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import yaml
from fastapi import FastAPI, HTTPException, Request

from features import SR, log_mel, read_wav
from model import KWSBaselineCNN

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
OUT = HERE / CFG["output_dir"]
LOG_DIR = OUT / "logs"

MAX_BYTES = 1_000_000          # ~2 s of 16-bit stereo 44.1 kHz audio
MAX_SECONDS = 2.0
COMMAND_THRESHOLD = 0.5        # below this confidence the clip is treated as "no command"
NON_COMMANDS = {"_silence_", "_unknown_"}

STATE: dict = {}
logger = logging.getLogger("kws")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # loaded ONCE at startup
    torch.set_num_threads(1)
    labels = json.loads((OUT / "labels.json").read_text())
    norm = json.loads((OUT / "norm.json").read_text())
    model = KWSBaselineCNN(len(labels))
    model.load_state_dict(torch.load(OUT / "baseline.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 1, 40, 98))  # warm-up
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STATE.update(model=model, labels=labels, mean=norm["mean"], std=norm["std"])
    logger.info("KWS model loaded: %d classes", len(labels))
    yield
    STATE.clear()


app = FastAPI(title="Kyrgyz keyword spotting (project prototype)", version="1.0", lifespan=lifespan)


def decode_wav(body: bytes) -> np.ndarray:
    """bytes -> 16 kHz mono float32 waveform, or HTTP 400 with a clear message."""
    if not body:
        raise HTTPException(400, "empty body: send a WAV file as the request body")
    if len(body) > MAX_BYTES:
        raise HTTPException(400, f"file too large ({len(body)} bytes, max {MAX_BYTES})")
    try:
        _, wave, _ = read_wav(BytesIO(body))
    except Exception:
        raise HTTPException(400, "body is not a valid WAV file (PCM 16/32-bit or float)")
    if len(wave) == 0:
        raise HTTPException(400, "WAV file contains no samples")
    if len(wave) / SR > MAX_SECONDS:
        raise HTTPException(400, f"clip is {len(wave) / SR:.2f} s long, max {MAX_SECONDS} s")
    if not np.isfinite(wave).all():
        raise HTTPException(400, "audio contains NaN or infinite values")
    return wave


@app.get("/health")
def health():
    return {"status": "ok" if "model" in STATE else "loading",
            "classes": STATE.get("labels", [])}


@app.post("/predict")
async def predict(request: Request):
    t0 = time.perf_counter()
    body = await request.body()
    wave = decode_wav(body)

    t1 = time.perf_counter()
    feats = (log_mel(wave) - STATE["mean"]) / STATE["std"]          # same as training
    x = torch.from_numpy(feats.astype(np.float32))[None, None]      # (1, 1, 40, 98)
    t2 = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(STATE["model"](x), dim=1)[0].numpy()
    t3 = time.perf_counter()

    labels = STATE["labels"]
    i = int(np.argmax(probs))
    conf = float(probs[i])
    is_command = labels[i] not in NON_COMMANDS and conf >= COMMAND_THRESHOLD
    latency_ms = (t3 - t0) * 1000

    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "input_hash": hashlib.sha256(body).hexdigest()[:16],
        "prediction": labels[i],
        "confidence": round(conf, 5),
        "latency_ms": round(latency_ms, 3),
        "duration_s": round(len(wave) / SR, 3),
    }
    with open(LOG_DIR / "requests.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "keyword": labels[i],
        "confidence": conf,
        "is_command": is_command,
        "probabilities": {l: float(p) for l, p in zip(labels, probs)},
        "latency_ms": {"total": latency_ms, "features": (t2 - t1) * 1000, "model": (t3 - t2) * 1000},
    }