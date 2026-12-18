"""HTTP API for the failure early-warning model.

POST /predict returns p_fail, decision, reasons, model_version.
POST /predict/batch scores a list of jobs in the same order.
A payload that breaks the schema returns 422. An unseen category does not:
that is a review decision, not a bad request.
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from imdx.predictor import Predictor

app = FastAPI(title="IMDX failure early warning", version="1")


class JobIn(BaseModel):
    job_id: str
    tenant_id: str
    file_type: str
    size_mb: float = Field(ge=0)
    protocol: str
    source: str
    region: str
    job_start_ts: str
    hour_of_day: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    concurrent_jobs: int = Field(ge=0)
    queue_depth: int = Field(ge=0)
    dest_latency_ms: int = Field(ge=0)
    chunk_size_mb: int = Field(gt=0)
    quota_warning: int = Field(ge=0, le=1)


class ReasonOut(BaseModel):
    feature: str
    contribution: float


class PredictionOut(BaseModel):
    p_fail: float
    decision: int
    reasons: list[ReasonOut]
    model_version: str


class BatchIn(BaseModel):
    rows: list[JobIn] = Field(min_length=1, max_length=5000)


class BatchOut(BaseModel):
    predictions: list[PredictionOut]


def clear_predictor_cache() -> None:
    get_predictor.cache_clear()


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    path = os.environ.get("MODEL_PATH")
    try:
        return Predictor.load(path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="model artifact is missing") from exc


@app.get("/", response_class=HTMLResponse)
def root():
    # The browser opens this path. Scoring stays on /predict.
    model = get_predictor()
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>IMDX failure early warning</title>
</head>
<body>
  <h1>IMDX failure early warning</h1>
  <p>The service is up. Model <code>{model.model_version}</code>.</p>
  <ul>
    <li><a href="/health">GET /health</a> — status</li>
    <li>POST /predict — one job, returns p_fail, decision, reasons, model_version</li>
    <li>POST /predict/batch — a list of jobs, same order</li>
  </ul>
  <p>decision is 1 (alert), 0 (ok), or -1 (review). A bad payload returns 422.</p>
</body>
</html>
"""


@app.get("/health")
def health():
    model = get_predictor()
    return {"status": "ok", "model_version": model.model_version}


@app.post("/predict", response_model=PredictionOut)
def predict(job: JobIn):
    row = get_predictor().score_records([job.model_dump()])[0]
    return row


@app.post("/predict/batch", response_model=BatchOut)
def predict_batch(body: BatchIn):
    rows = get_predictor().score_records([job.model_dump() for job in body.rows])
    return {"predictions": rows}
