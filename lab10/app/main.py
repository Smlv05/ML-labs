"""FastAPI inference service.

Run (from the lab10/ folder):
    uvicorn app.main:app --host 127.0.0.1 --port 8000
Docs: http://127.0.0.1:8000/docs
"""
import logging
import time
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import CFG, MODEL_PATH, REFERENCE_PATH, log_dir
from .model import file_sha256, load_model, predict_proba
from .monitoring import Monitor
from .preprocess import InputError, input_hash, to_model_tensor, validate_image
from .schemas import HealthResponse, PredictRequest, PredictResponse

STATE: dict = {}


def _setup_logging() -> None:
    logs = log_dir()
    logs.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("lab10")
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        fh = logging.FileHandler(logs / "service.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(fh)
        root.addHandler(logging.StreamHandler())


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs ONCE at startup: the model is loaded a single time, not per request.
    _setup_logging()
    torch.set_num_threads(int(CFG.get("torch_threads", 1)))
    STATE["model"] = load_model(MODEL_PATH)
    STATE["model_sha"] = file_sha256(MODEL_PATH)
    STATE["monitor"] = Monitor(log_dir(), REFERENCE_PATH, CFG["drift"])
    # warm-up so the first real request is not slower
    predict_proba(STATE["model"], torch.zeros(1, 1, 28, 28))
    logging.getLogger("lab10").info("model loaded from %s (sha %s)", MODEL_PATH, STATE["model_sha"])
    yield
    STATE.clear()


app = FastAPI(title="Lab 10 - Fashion-MNIST inference service", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error_to_400(request: Request, exc: RequestValidationError):
    """Pydantic errors (missing field, not a number, ...) -> 400 instead of default 422."""
    details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", "")} for e in exc.errors()]
    return JSONResponse(
        status_code=400,
        content={"detail": "Invalid request body: expected {'image': 28x28 list of floats in [0,1]}",
                 "errors": details},
    )


@app.get("/health", response_model=HealthResponse)
def health():
    loaded = "model" in STATE
    return HealthResponse(
        status="ok" if loaded else "loading",
        model_loaded=loaded,
        model_path=str(MODEL_PATH.name),
        model_sha256=STATE.get("model_sha", ""),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    try:
        img = validate_image(req.image)
    except InputError as e:
        raise HTTPException(status_code=400, detail=str(e))

    probs = predict_proba(STATE["model"], to_model_tensor(img))[0]
    pred = int(np.argmax(probs))
    conf = float(probs[pred])
    latency_ms = (time.perf_counter() - t0) * 1000

    STATE["monitor"].log_request(
        input_hash=input_hash(img), prediction=pred, confidence=conf,
        latency_ms=latency_ms, mean_intensity=float(img.mean()),
    )
    return PredictResponse(
        prediction=pred,
        label=CFG["class_names"][pred],
        confidence=conf,
        probabilities=[float(p) for p in probs],
        latency_ms=latency_ms,
    )


@app.get("/drift")
def drift():
    """Run a drift check on the most recent `window` requests right now."""
    return STATE["monitor"].check_drift()
