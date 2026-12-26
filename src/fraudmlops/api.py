"""Model as a service: RESTful fraud-scoring API (task sheet step 4).

FastAPI generates an OpenAPI 3 specification at /openapi.json and interactive
docs at /docs, which is what makes the interface "standardised": the agency's
application portal can generate a client from the spec.

Endpoints
  GET  /health              liveness + loaded model version (no auth, no data)
  POST /v1/predict          one application  -> fraud probability     [caseworker]
  POST /v1/predict/batch    up to 1,000 apps  -> probabilities        [caseworker]
  GET  /v1/model            model card: version, training window, metrics [auditor]
  POST /admin/reload        hot-swap to the newly exported champion  [admin]
  GET  /metrics             Prometheus metrics (internal network only)
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, Field, create_model

from .config import BINARY, CATEGORICAL, FEATURES, PATHS, risk_band
from .contract import RANGES
from .samples import SAMPLE
from .security import pseudonymise, require


def model_dir() -> Path:
    return Path(os.environ.get("FRAUD_MODEL_DIR", PATHS.champion))


def pred_log() -> Path:
    return Path(os.environ.get("FRAUD_PRED_LOG", PATHS.root / "logs" / "predictions.db"))


AUDIT = logging.getLogger("fraudmlops.audit")

SECRET_FIELDS = ("FRAUD_API_KEYS", "FRAUD_PSEUDONYM_KEY")


def load_cloud_secrets() -> None:
    """On AWS the key hashes and the pseudonym key live in an SSM Parameter Store
    SecureString (encrypted with the account's AWS-managed key), not in the image or
    in plain Lambda environment variables. FRAUD_SECRET_PARAM names the parameter (a
    JSON object with SECRET_FIELDS); it is read once per cold start. Until
    scripts/aws_keys.py has written it, the API starts with no keys and answers 401.
    Locally and in Docker the variable is unset and the environment is used as is."""
    name = os.environ.get("FRAUD_SECRET_PARAM")
    if not name:
        return
    import boto3  # only needed on AWS

    ssm = boto3.client("ssm")
    try:
        raw = ssm.get_parameter(Name=name, WithDecryption=True)["Parameter"]["Value"]
    except ssm.exceptions.ParameterNotFound:
        logging.getLogger(__name__).warning("parameter %s not found: no API keys loaded", name)
        return
    value = json.loads(raw)
    for field in SECRET_FIELDS:
        if value.get(field):
            os.environ[field] = value[field]


# ---------------------------------------------------------------- metrics
REQS = Counter("fraud_api_requests_total", "API requests", ["endpoint", "status"])
LAT = Histogram("fraud_api_latency_seconds", "Request latency", ["endpoint"],
                buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
SCORE = Histogram("fraud_score", "Distribution of returned fraud probabilities",
                  buckets=(0.01, 0.02, 0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 0.9, 1.0))
BAND = Counter("fraud_risk_band_total", "Returned risk bands", ["band"])
MODEL_VERSION = Gauge("fraud_model_version", "Version of the model being served")


# ---------------------------------------------------------------- schemas
# The request schema is generated from the data contract (contract.RANGES), so
# the API and the pipeline's batch gate enforce the same ranges. BAF sentinels
# (-1 = missing) are valid inputs. Categorical fields accept unseen values on
# purpose: a new channel or OS is drift for the monitor to catch, not a reason
# to reject a citizen's application.
_fields: dict = {"application_id": (str, Field(..., max_length=64, examples=["APP-2027-000123"]))}
for _c, (_lo, _hi) in RANGES.items():
    _fields[_c] = (float, Field(..., ge=_lo, le=_hi, examples=[SAMPLE[_c]]))
for _c in BINARY:
    _fields[_c] = (int, Field(..., ge=0, le=1, examples=[SAMPLE[_c]]))
for _c in CATEGORICAL:
    _fields[_c] = (str, Field(..., min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_\-]+$",
                              examples=[SAMPLE[_c]]))
Application = create_model("Application", **_fields)
Application.__doc__ = "One bank-account / benefit application in the BAF schema (sentinel -1 = missing)."


class Prediction(BaseModel):
    application_id: str
    fraud_probability: float
    risk_band: Literal["low", "medium", "high"]
    model_version: int
    request_id: str


class Batch(BaseModel):
    applications: list[Application] = Field(..., min_length=1, max_length=1000)


# ---------------------------------------------------------------- model holder
class ModelHolder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model = None
        self.meta: dict = {}

    def load(self) -> None:
        model = mlflow.sklearn.load_model(str(model_dir()))
        meta = json.loads((model_dir() / "metadata.json").read_text())
        with self._lock:  # atomic swap: in-flight requests finish on the old model
            self.model, self.meta = model, meta
        MODEL_VERSION.set(meta["version"])

    def score(self, rows: list) -> tuple[list[float], int, dict]:
        with self._lock:
            model, meta = self.model, self.meta
        X = pd.DataFrame([r.model_dump() for r in rows])[FEATURES]
        return model.predict_proba(X)[:, 1].tolist(), meta["version"], meta


HOLDER = ModelHolder()


def _init_log() -> None:
    pred_log().parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(pred_log()) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS predictions (request_id TEXT, ts TEXT, applicant TEXT,"
            " model_version INTEGER, score REAL, band TEXT, latency_ms REAL)"
        )


def _log(rows: list[tuple]) -> None:
    with sqlite3.connect(pred_log()) as con:
        con.executemany("INSERT INTO predictions VALUES (?,?,?,?,?,?,?)", rows)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_cloud_secrets()
    if os.environ.get("FRAUD_AUDIT_STDOUT") == "1":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    HOLDER.load()
    _init_log()
    yield


app = FastAPI(
    title="Application fraud scoring",
    version="2.0",
    description="Returns the probability that an application is fraudulent, and a risk band: "
    "'high' = the riskiest 5 % of applications (the review budget), 'medium' = the next 10 %. "
    "Scores set reviewers' priorities; the model never rejects an application on its own.",
    lifespan=lifespan,
)
app.mount("/metrics", make_asgi_app())


@app.middleware("http")
async def count_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    path = request.url.path
    if not path.startswith("/metrics"):
        REQS.labels(path, str(response.status_code)).inc()
        LAT.labels(path).observe(time.perf_counter() - t0)
    return response


def _predict(apps: list) -> list[Prediction]:
    if HOLDER.model is None:
        raise HTTPException(503, "model not loaded")
    t0 = time.perf_counter()
    probs, version, meta = HOLDER.score(apps)
    alert, watch = meta.get("alert_threshold", 0.5), meta.get("watch_threshold", 0.15)
    ms = (time.perf_counter() - t0) * 1000 / len(apps)
    now = datetime.now(timezone.utc).isoformat()
    out, log = [], []
    for a, p in zip(apps, probs, strict=True):
        rid, band = uuid.uuid4().hex, risk_band(p, alert, watch)
        SCORE.observe(p)
        BAND.labels(band).inc()
        out.append(Prediction(application_id=a.application_id, fraud_probability=round(p, 4),
                              risk_band=band, model_version=version, request_id=rid))
        log.append((rid, now, pseudonymise(a.application_id), version, p, band, ms))
    _log(log)
    if os.environ.get("FRAUD_AUDIT_STDOUT") == "1":
        # one JSON line per decision; on AWS stdout goes to CloudWatch Logs, which is
        # the durable prediction log there (the Lambda file system is ephemeral)
        for row in log:
            AUDIT.info(json.dumps(dict(zip(("request_id", "ts", "applicant", "model_version", "score",
                                            "band", "latency_ms"), row, strict=True))))
    return out


@app.get("/health")
def health():
    return {"status": "ok" if HOLDER.model is not None else "loading",
            "model_version": HOLDER.meta.get("version")}


@app.post("/v1/predict", response_model=Prediction)
def predict(application: Application, role: str = require("predict")):
    return _predict([application])[0]


@app.post("/v1/predict/batch", response_model=list[Prediction])
def predict_batch(batch: Batch, role: str = require("predict")):
    return _predict(batch.applications)


@app.get("/v1/model")
def model_card(role: str = require("read")):
    return {"name": "fraud-detector", **HOLDER.meta}


@app.post("/admin/reload")
def reload_model(role: str = require("admin")):
    old = HOLDER.meta.get("version")
    HOLDER.load()
    return {"previous_version": old, "model_version": HOLDER.meta["version"]}
