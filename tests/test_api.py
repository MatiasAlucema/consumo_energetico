"""Tests for voltix.api module."""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")


@pytest.fixture
def mock_model():
    """Create a mock XGBoost model."""
    model = MagicMock()
    booster = MagicMock()
    booster.feature_names = ["hour", "minute", "dayofweek", "is_weekend", "temp", "humidity", "lag_1"]
    model.get_booster.return_value = booster
    model.predict.return_value = np.array([0.5])
    model.get_params.return_value = {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.1}
    model.feature_importances_ = np.array([0.3, 0.1, 0.2, 0.05, 0.15, 0.1, 0.1])
    return model


def _make_client(app):
    """Create async httpx client for ASGI app (httpx >=0.28)."""
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


@pytest.fixture
def client(mock_model):
    """Create an async test client with a mocked model."""
    from voltix.api import app, state

    state.model = mock_model
    state.model_path = "models/test_model.joblib"
    state.usage_min = 0.0
    state.usage_max = 10.0
    state.model_loaded_at = "2024-01-01T00:00:00"
    state.requests_total = 0
    state.predictions_total = 0
    state.prediction_sum = 0.0

    return _make_client(app)


class TestHealthEndpoint:
    @pytest.mark.anyio
    async def test_health_ok(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True

    @pytest.mark.anyio
    async def test_health_degraded_no_model(self, mock_model):
        from voltix.api import app, state
        state.model = None
        async with _make_client(app) as c:
            resp = await c.get("/health")
            assert resp.json()["status"] == "degraded"
        state.model = mock_model


class TestPredictEndpoint:
    @pytest.mark.anyio
    async def test_predict_single(self, client, mock_model):
        payload = {"features": {"hour": 14, "minute": 30, "temp": 28.5}}
        resp = await client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "prediction_kw" in data
        assert "prediction_normalized" in data
        assert data["prediction_kw"] == 5.0  # 0.5 * (10-0) + 0 = 5.0

    @pytest.mark.anyio
    async def test_predict_no_model(self):
        from voltix.api import app, state
        state.model = None
        async with _make_client(app) as c:
            resp = await c.post("/predict", json={"features": {"hour": 14}})
            assert resp.status_code == 503

    @pytest.mark.anyio
    async def test_predict_batch(self, client, mock_model):
        mock_model.predict.return_value = np.array([0.3, 0.7])
        payload = {
            "records": [
                {"hour": 10, "temp": 25},
                {"hour": 22, "temp": 20},
            ]
        }
        resp = await client.post("/predict/batch", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 2
        assert len(data["predictions"]) == 2


class TestForecastEndpoint:
    @pytest.mark.anyio
    async def test_forecast_not_found(self, client):
        resp = await client.get("/forecast/latest")
        assert resp.status_code == 404

    @pytest.mark.anyio
    async def test_forecast_found(self, client, tmp_path):
        csv = tmp_path / "forecast_48h.csv"
        df = pd.DataFrame({
            "Date & Time": pd.date_range("2024-01-01", periods=5, freq="15min"),
            "Usage_kW": [1.0, 1.5, 2.0, 1.8, 1.2],
        })
        df.to_csv(csv, index=False)

        os.environ["VOLTIX_FORECAST_PATH"] = str(csv)
        try:
            resp = await client.get("/forecast/latest")
            assert resp.status_code == 200
            assert resp.json()["points"] == 5
        finally:
            os.environ.pop("VOLTIX_FORECAST_PATH", None)


class TestModelInfoEndpoint:
    @pytest.mark.anyio
    async def test_model_info(self, client):
        resp = await client.get("/model/info")
        assert resp.status_code == 200
        data = resp.json()
        assert data["n_features"] == 7
        assert "hour" in data["feature_names"]


class TestMetricsEndpoint:
    @pytest.mark.anyio
    async def test_metrics(self, client):
        await client.post("/predict", json={"features": {"hour": 14}})
        await client.post("/predict", json={"features": {"hour": 20}})

        resp = await client.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["predictions_total"] == 2
        assert data["uptime_seconds"] >= 0
