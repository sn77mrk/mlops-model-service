"""FastAPI scoring service.  uvicorn credit_mlops.serve.app:create_app --factory --port 8000

Model source (first that is set): MODEL_PATH (an exported folder, used in Docker) or MODEL_URI (MLflow registry, e.g.
models:/credit-default@champion). Every request is appended to PREDICTION_LOG (JSON lines) for drift monitoring."""
from __future__ import annotations
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from ..data import FEATURES

APPROVE_BELOW = float(os.environ.get("REVIEW_THRESHOLD", "0.30"))


class LoanApplication(BaseModel):
    age: int = Field(ge=18, le=100)
    income: float = Field(gt=0, description="monthly net income")
    loan_amount: float = Field(gt=0)
    term_months: int = Field(ge=6, le=84)
    dti: float = Field(ge=0, le=1.5, description="debt-to-income ratio")
    credit_history_years: float = Field(ge=0, le=80)
    num_delinquencies: int = Field(ge=0, le=50)
    employment_type: Literal["employed", "self_employed", "retired", "unemployed"]


class Prediction(BaseModel):
    default_probability: float
    decision: Literal["approve", "review"]
    model_version: str


def _load(model_path: str | None, model_uri: str | None):
    if model_path:
        info_file = Path(model_path).parent / "model_info.json"
        version = str(json.loads(info_file.read_text())["version"]) if info_file.exists() else "local"
        return mlflow.sklearn.load_model(model_path), version
    if model_uri:
        model = mlflow.sklearn.load_model(model_uri)
        version = "unknown"
        if "@" in model_uri:
            name, alias = model_uri.removeprefix("models:/").split("@")
            version = mlflow.tracking.MlflowClient().get_model_version_by_alias(name, alias).version
        return model, str(version)
    return None, "none"


def create_app(model_path: str | None = None, model_uri: str | None = None, log_path: str | None = None) -> FastAPI:
    model_path = model_path or os.environ.get("MODEL_PATH")
    model_uri = model_uri or os.environ.get("MODEL_URI")
    log_path = log_path or os.environ.get("PREDICTION_LOG")
    app = FastAPI(title="credit-default scoring", version="0.1.0")
    reg = CollectorRegistry()
    requests_total = Counter("scoring_requests_total", "Requests by status code", ["status"], registry=reg)
    latency = Histogram("scoring_latency_seconds", "Request latency", registry=reg,
                        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1))
    score_hist = Histogram("scoring_default_probability", "Predicted default probability", registry=reg,
                           buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0))
    state = {"model": None, "version": "none"}
    try:
        state["model"], state["version"] = _load(model_path, model_uri)
    except Exception as e:  # the service starts, but /ready says 503 and /predict refuses
        state["error"] = str(e)

    @app.middleware("http")
    async def count(request: Request, call_next):
        t0 = time.perf_counter()
        resp = await call_next(request)
        if request.url.path not in ("/metrics", "/health", "/ready"):
            latency.observe(time.perf_counter() - t0)
            requests_total.labels(status=str(resp.status_code)).inc()
        return resp

    @app.get("/health")
    def health():
        return {"status": "alive"}

    @app.get("/ready")
    def ready():
        if state["model"] is None:
            raise HTTPException(503, "model not loaded")
        return {"status": "ready", "model_version": state["version"]}

    @app.post("/predict", response_model=Prediction)
    def predict(app_in: LoanApplication):
        if state["model"] is None:
            raise HTTPException(503, "model not loaded")
        row = pd.DataFrame([app_in.model_dump()])[FEATURES]
        p = float(state["model"].predict_proba(row)[0, 1])
        score_hist.observe(p)
        if log_path:
            with open(log_path, "a") as f:
                f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "model_version": state["version"],
                                    "features": app_in.model_dump(), "score": p}) + "\n")
        return Prediction(default_probability=round(p, 6), decision="review" if p >= APPROVE_BELOW else "approve",
                          model_version=state["version"])

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    return app
