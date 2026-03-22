"""Tests for voltix.experiment module."""

import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

mlflow = pytest.importorskip("mlflow")

from voltix.experiment import (
    init_mlflow,
    log_data_quality,
    compare_runs,
    get_best_run,
    _compute_metrics,
)
from voltix.data_quality import validate_energy


@pytest.fixture
def mlflow_tmp(tmp_path):
    """Set up a temporary MLflow tracking directory."""
    tracking_dir = tmp_path / "mlruns"
    tracking_dir.mkdir()
    tracking_uri = tracking_dir.as_uri()  # file:///... format required by MLflow
    init_mlflow(experiment_name="test-experiment", tracking_uri=tracking_uri)
    yield tracking_uri


class TestComputeMetrics:
    def test_returns_expected_keys(self):
        y_true = pd.Series([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 3.1])
        metrics = _compute_metrics(y_true, y_pred, prefix="test")
        assert "test_mae" in metrics
        assert "test_rmse" in metrics
        assert "test_r2" in metrics

    def test_perfect_prediction(self):
        y = pd.Series([1.0, 2.0, 3.0])
        metrics = _compute_metrics(y, y.values, prefix="val")
        assert metrics["val_mae"] == 0.0
        assert metrics["val_rmse"] == 0.0
        assert metrics["val_r2"] == 1.0

    def test_values_are_float(self):
        y_true = pd.Series([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 2.5, 3.5])
        metrics = _compute_metrics(y_true, y_pred, prefix="p")
        for v in metrics.values():
            assert isinstance(v, float)


class TestLogDataQuality:
    def test_logs_without_error(self, mlflow_tmp, sample_energy_df):
        report = validate_energy(sample_energy_df)
        with mlflow.start_run():
            log_data_quality(report)  # Should not raise


class TestInitMlflow:
    def test_sets_experiment(self, mlflow_tmp):
        exp = mlflow.get_experiment_by_name("test-experiment")
        assert exp is not None


class TestCompareRuns:
    def test_empty_experiment(self, mlflow_tmp):
        df = compare_runs(experiment_name="nonexistent", metric="test_mae", top_n=5)
        assert df.empty

    def test_returns_dataframe(self, mlflow_tmp):
        # Create a dummy run
        with mlflow.start_run():
            mlflow.log_metric("eval_avg_mae_kw", 0.5)
        df = compare_runs(experiment_name="test-experiment", metric="eval_avg_mae_kw", top_n=5)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1


class TestGetBestRun:
    def test_no_experiment(self, mlflow_tmp):
        result = get_best_run(experiment_name="nonexistent")
        assert result is None

    def test_finds_best(self, mlflow_tmp):
        with mlflow.start_run():
            mlflow.log_metric("eval_avg_mae_kw", 0.3)
        with mlflow.start_run():
            mlflow.log_metric("eval_avg_mae_kw", 0.1)

        best = get_best_run(experiment_name="test-experiment", metric="eval_avg_mae_kw")
        assert best is not None
        assert best["metrics"]["eval_avg_mae_kw"] == 0.1
