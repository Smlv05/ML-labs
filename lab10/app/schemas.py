from typing import List

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    image: List[List[float]] = Field(
        ..., description="28x28 grayscale image, float32 values in [0, 1]"
    )


class PredictResponse(BaseModel):
    prediction: int
    label: str
    confidence: float
    probabilities: List[float] = Field(..., description="10 class probabilities, sum = 1")
    latency_ms: float


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    model_path: str
    model_sha256: str
