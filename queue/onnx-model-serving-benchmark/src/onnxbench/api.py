"""FastAPI service that serves an exported ONNX model.

Run with ``uvicorn onnxbench.api:app`` after ``make run`` has written
``artifacts/<MODEL_NAME>.onnx`` (override the path with ``ONNX_MODEL_PATH``).
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from onnxbench.runtime import OnnxPredictor

DEFAULT_MODEL_PATH = Path("artifacts/gradient_boosting.onnx")
MAX_BATCH = 1000


class LoanApplication(BaseModel):
    """One applicant. Ranges reject obviously broken input before it reaches the model."""

    model_config = ConfigDict(extra="forbid")

    age: float = Field(ge=18, le=100)
    income: float = Field(gt=0)
    loan_amount: float = Field(gt=0)
    credit_score: float = Field(ge=300, le=850)
    months_employed: float = Field(ge=0)
    num_open_accounts: float = Field(ge=0)
    debt_to_income: float = Field(ge=0, le=5)
    employment_type: Literal["salaried", "self_employed", "unemployed", "student"]
    region: Literal["north", "south", "east", "west"]
    purpose: Literal["car", "home", "education", "business"]


class PredictRequest(BaseModel):
    instances: list[LoanApplication] = Field(min_length=1, max_length=MAX_BATCH)
    threshold: float = Field(default=0.5, gt=0, lt=1)


class Prediction(BaseModel):
    default_probability: float
    default: bool


class PredictResponse(BaseModel):
    model: str
    predictions: list[Prediction]
    inference_ms: float


def create_app(model_path: Path | str | None = None) -> FastAPI:
    """App factory so tests can inject a model built on the fly."""
    path = Path(model_path or os.environ.get("ONNX_MODEL_PATH", DEFAULT_MODEL_PATH))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not path.exists():
            raise RuntimeError(f"ONNX model not found at {path}; run `make run` first")
        app.state.predictor = OnnxPredictor(path)
        app.state.model_name = path.stem
        yield

    app = FastAPI(title="ONNX loan-default scoring", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model-info")
    def model_info(request: Request) -> dict[str, object]:
        predictor: OnnxPredictor = request.app.state.predictor
        return {"model": request.app.state.model_name, "inputs": predictor.input_names}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, request: Request) -> PredictResponse:
        predictor: OnnxPredictor = request.app.state.predictor
        df = pd.DataFrame([inst.model_dump() for inst in req.instances])
        start = time.perf_counter()
        try:
            proba = predictor.predict_proba(df)[:, 1]
        except Exception as exc:  # onnxruntime raises its own exception types
            raise HTTPException(status_code=500, detail=f"inference failed: {exc}") from exc
        elapsed = (time.perf_counter() - start) * 1000
        preds = [Prediction(default_probability=float(p), default=bool(p >= req.threshold))
                 for p in proba]
        return PredictResponse(
            model=request.app.state.model_name, predictions=preds, inference_ms=elapsed
        )

    return app


app = create_app()
