"""FastAPI REST API for Voltix energy prediction service.

Endpoints:
    GET  /health          — Health check + model status
    POST /predict          — Predict next N steps from feature payload
    GET  /forecast/latest  — Get latest 48h forecast
    GET  /metrics          — Model and data quality metrics
    GET  /model/info       — Current model metadata
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)

# ──────────────────────────────
# Pydantic schemas
# ──────────────────────────────

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str
    version: str


class PredictionRequest(BaseModel):
    features: Dict[str, float] = Field(
        ...,
        description="Feature name-value pairs matching the trained model's feature set",
        json_schema_extra={"example": {
            "hour": 14, "minute": 30, "dayofweek": 2, "is_weekend": 0,
            "hour_sin": 0.866, "hour_cos": -0.5, "is_night": 0,
            "temp": 28.5, "humidity": 72, "lag_1": 2.3, "lag_4": 2.1,
        }},
    )


class PredictionResponse(BaseModel):
    prediction_kw: float
    prediction_normalized: float
    timestamp: str
    model_version: str


class BatchPredictionRequest(BaseModel):
    records: List[Dict[str, float]] = Field(
        ..., description="List of feature dictionaries for batch prediction"
    )


class BatchPredictionResponse(BaseModel):
    predictions: List[float]
    count: int
    timestamp: str


class ForecastPoint(BaseModel):
    timestamp: str
    usage_kw: float


class ForecastResponse(BaseModel):
    forecast: List[ForecastPoint]
    generated_at: Optional[str]
    points: int


class ModelInfoResponse(BaseModel):
    model_path: str
    n_features: int
    feature_names: List[str]
    best_params: Optional[Dict] = None


class MetricsResponse(BaseModel):
    requests_total: int
    predictions_total: int
    avg_prediction_kw: float
    last_prediction_at: Optional[str]
    model_loaded_at: str
    uptime_seconds: float


# ──────────────────────────────
# App state
# ──────────────────────────────

class AppState:
    """Mutable application state for tracking runtime metrics."""

    def __init__(self):
        self.model = None
        self.model_path: str = ""
        self.usage_min: float = 0.0
        self.usage_max: float = 1.0
        self.started_at: datetime = datetime.now(tz=None)
        self.model_loaded_at: Optional[str] = None
        self.requests_total: int = 0
        self.predictions_total: int = 0
        self.prediction_sum: float = 0.0
        self.last_prediction_at: Optional[str] = None


state = AppState()

# ──────────────────────────────
# FastAPI app
# ──────────────────────────────

app = FastAPI(
    title="Voltix Energy Prediction API",
    description="REST API for short-term energy consumption forecasting",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    """Load model on startup."""
    model_path = os.getenv("VOLTIX_MODEL_PATH", "models/xgboost_best_model.joblib")
    usage_min = float(os.getenv("VOLTIX_USAGE_MIN", "0"))
    usage_max = float(os.getenv("VOLTIX_USAGE_MAX", "1"))

    try:
        from voltix.model import load_model
        state.model = load_model(model_path)
        state.model_path = model_path
        state.usage_min = usage_min
        state.usage_max = usage_max
        state.model_loaded_at = datetime.now(tz=None).isoformat()
        logger.info("Model loaded from %s (range: %.2f-%.2f kW)", model_path, usage_min, usage_max)
    except Exception as e:
        logger.error("Failed to load model: %s", e)


# ──────────────────────────────
# Endpoints
# ──────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    state.requests_total += 1
    return HealthResponse(
        status="healthy" if state.model is not None else "degraded",
        model_loaded=state.model is not None,
        timestamp=datetime.now(tz=None).isoformat(),
        version="1.0.0",
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Single-step prediction from feature payload."""
    state.requests_total += 1

    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        feature_names = state.model.get_booster().feature_names
        X = pd.DataFrame([request.features])
        X = X.reindex(columns=feature_names, fill_value=0)

        y_norm = float(state.model.predict(X)[0])
        y_kw = y_norm * (state.usage_max - state.usage_min) + state.usage_min

        state.predictions_total += 1
        state.prediction_sum += y_kw
        state.last_prediction_at = datetime.now(tz=None).isoformat()

        return PredictionResponse(
            prediction_kw=round(y_kw, 4),
            prediction_normalized=round(y_norm, 6),
            timestamp=datetime.now(tz=None).isoformat(),
            model_version=state.model_path,
        )
    except Exception as e:
        logger.error("Prediction error: %s", e)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """Batch prediction for multiple records."""
    state.requests_total += 1

    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        feature_names = state.model.get_booster().feature_names
        X = pd.DataFrame(request.records)
        X = X.reindex(columns=feature_names, fill_value=0)

        y_norm = state.model.predict(X)
        y_kw = y_norm * (state.usage_max - state.usage_min) + state.usage_min

        predictions = [round(float(v), 4) for v in y_kw]
        state.predictions_total += len(predictions)
        state.prediction_sum += sum(predictions)
        state.last_prediction_at = datetime.now(tz=None).isoformat()

        return BatchPredictionResponse(
            predictions=predictions,
            count=len(predictions),
            timestamp=datetime.now(tz=None).isoformat(),
        )
    except Exception as e:
        logger.error("Batch prediction error: %s", e)
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/forecast/latest", response_model=ForecastResponse)
async def forecast_latest():
    """Return the latest saved 48h forecast."""
    state.requests_total += 1

    forecast_path = os.getenv("VOLTIX_FORECAST_PATH", "forecasts/forecast_48h.csv")
    if not Path(forecast_path).exists():
        raise HTTPException(status_code=404, detail="No forecast available. Run 'python main.py forecast' first.")

    try:
        df = pd.read_csv(forecast_path)
        df["Date & Time"] = pd.to_datetime(df["Date & Time"])

        records = []
        for _, row in df.iterrows():
            records.append({
                "timestamp": row["Date & Time"].isoformat(),
                "usage_kw": round(float(row["Usage_kW"]), 4),
            })

        mtime = datetime.fromtimestamp(Path(forecast_path).stat().st_mtime)
        return ForecastResponse(
            forecast=records,
            generated_at=mtime.isoformat(),
            points=len(records),
        )
    except Exception as e:
        logger.error("Forecast read error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    """Return current model metadata."""
    state.requests_total += 1

    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    feature_names = state.model.get_booster().feature_names or []
    params = state.model.get_params()

    return ModelInfoResponse(
        model_path=state.model_path,
        n_features=len(feature_names),
        feature_names=list(feature_names),
        best_params={k: v for k, v in params.items() if v is not None},
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics():
    """Runtime metrics for monitoring."""
    state.requests_total += 1
    uptime = (datetime.now(tz=None) - state.started_at).total_seconds()
    avg = state.prediction_sum / state.predictions_total if state.predictions_total > 0 else 0.0

    return MetricsResponse(
        requests_total=state.requests_total,
        predictions_total=state.predictions_total,
        avg_prediction_kw=round(avg, 4),
        last_prediction_at=state.last_prediction_at,
        model_loaded_at=state.model_loaded_at or "",
        uptime_seconds=round(uptime, 1),
    )
