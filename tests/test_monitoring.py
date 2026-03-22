"""Tests for voltix.monitoring module."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from voltix.monitoring import BaselineStats, DriftDetector, DriftReport, PredictionMonitor


@pytest.fixture
def baseline():
    """Create baseline stats from synthetic training data."""
    np.random.seed(42)
    X = pd.DataFrame({
        "temp": np.random.normal(25, 5, 1000),
        "humidity": np.random.normal(70, 10, 1000),
        "hour": np.random.randint(0, 24, 1000).astype(float),
    })
    y = pd.Series(np.random.normal(0.5, 0.15, 1000))
    return BaselineStats(X, y)


class TestBaselineStats:
    def test_computes_stats(self, baseline):
        assert "temp" in baseline.feature_stats
        assert "mean" in baseline.feature_stats["temp"]
        assert "std" in baseline.feature_stats["temp"]

    def test_roundtrip_dict(self, baseline):
        d = baseline.to_dict()
        restored = BaselineStats.from_dict(d)
        assert restored.feature_stats["temp"]["mean"] == baseline.feature_stats["temp"]["mean"]

    def test_target_stats(self, baseline):
        assert "mean" in baseline.target_stats
        assert baseline.target_stats["mean"] > 0


class TestDriftDetector:
    def test_no_drift_on_similar_data(self, baseline):
        np.random.seed(42)
        X_new = pd.DataFrame({
            "temp": np.random.normal(25, 5, 100),
            "humidity": np.random.normal(70, 10, 100),
            "hour": np.random.randint(0, 24, 100).astype(float),
        })
        detector = DriftDetector(baseline)
        report = detector.check_drift(X_new)
        assert not report.has_drift

    def test_drift_on_shifted_data(self, baseline):
        X_drifted = pd.DataFrame({
            "temp": np.random.normal(40, 5, 100),  # mean shifted from 25 to 40
            "humidity": np.random.normal(70, 10, 100),
            "hour": np.random.randint(0, 24, 100).astype(float),
        })
        detector = DriftDetector(baseline, mean_threshold=0.5)
        report = detector.check_drift(X_drifted)
        assert report.has_drift

        temp_alerts = [a for a in report.triggered_alerts if a.feature == "temp"]
        assert len(temp_alerts) > 0

    def test_drift_report_summary(self, baseline):
        X = pd.DataFrame({
            "temp": np.random.normal(25, 5, 50),
            "humidity": np.random.normal(70, 10, 50),
            "hour": np.random.randint(0, 24, 50).astype(float),
        })
        detector = DriftDetector(baseline)
        report = detector.check_drift(X)
        summary = report.summary()
        assert "Drift Report" in summary

    def test_subset_features(self, baseline):
        X = pd.DataFrame({
            "temp": np.random.normal(25, 5, 50),
            "humidity": np.random.normal(70, 10, 50),
            "hour": np.random.randint(0, 24, 50).astype(float),
        })
        detector = DriftDetector(baseline)
        report = detector.check_drift(X, features=["temp"])
        feature_names = {a.feature for a in report.alerts}
        assert feature_names == {"temp"}


class TestPredictionMonitor:
    def test_log_prediction(self):
        monitor = PredictionMonitor(window_size=100)
        monitor.log_prediction(2.5)
        monitor.log_prediction(3.0)
        stats = monitor.get_stats()
        assert stats["count"] == 2
        assert stats["mean"] == 2.75

    def test_rolling_window(self):
        monitor = PredictionMonitor(window_size=5)
        for i in range(10):
            monitor.log_prediction(float(i))
        stats = monitor.get_stats()
        assert stats["count"] == 5
        assert stats["min"] == 5.0

    def test_with_actuals(self):
        monitor = PredictionMonitor()
        for i in range(20):
            monitor.log_prediction(float(i), actual=float(i) + 0.1)
        stats = monitor.get_stats()
        assert "mae" in stats
        assert stats["mae"] < 0.2

    def test_empty_stats(self):
        monitor = PredictionMonitor()
        assert monitor.get_stats() == {}
