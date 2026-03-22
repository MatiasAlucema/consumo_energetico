"""Model monitoring: data drift detection and prediction quality alerts.

Provides lightweight drift detection by comparing incoming prediction
distributions against the training baseline.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DriftAlert:
    """Single drift detection alert."""

    feature: str
    metric: str
    baseline_value: float
    current_value: float
    threshold: float
    triggered: bool
    timestamp: str = field(default_factory=lambda: datetime.now(tz=None).isoformat())

    @property
    def drift_pct(self) -> float:
        if self.baseline_value == 0:
            return float("inf") if self.current_value != 0 else 0.0
        return abs(self.current_value - self.baseline_value) / abs(self.baseline_value) * 100


@dataclass
class DriftReport:
    """Aggregated drift report across features."""

    alerts: List[DriftAlert] = field(default_factory=list)

    @property
    def has_drift(self) -> bool:
        return any(a.triggered for a in self.alerts)

    @property
    def triggered_alerts(self) -> List[DriftAlert]:
        return [a for a in self.alerts if a.triggered]

    def summary(self) -> str:
        lines = [f"=== Drift Report ({len(self.alerts)} checks) ==="]
        for a in self.alerts:
            icon = "DRIFT" if a.triggered else "OK"
            lines.append(
                f"  [{icon}] {a.feature}.{a.metric}: "
                f"baseline={a.baseline_value:.4f}, current={a.current_value:.4f} "
                f"(change={a.drift_pct:.1f}%, threshold={a.threshold * 100:.0f}%)"
            )
        return "\n".join(lines)


class BaselineStats:
    """Compute and store baseline statistics from training data."""

    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.feature_stats: Dict[str, Dict[str, float]] = {}
        self.target_stats: Dict[str, float] = {}
        self._compute(X_train, y_train)

    def _compute(self, X: pd.DataFrame, y: pd.Series):
        for col in X.columns:
            self.feature_stats[col] = {
                "mean": float(X[col].mean()),
                "std": float(X[col].std()),
                "min": float(X[col].min()),
                "max": float(X[col].max()),
            }
        self.target_stats = {
            "mean": float(y.mean()),
            "std": float(y.std()),
            "min": float(y.min()),
            "max": float(y.max()),
        }

    def to_dict(self) -> Dict:
        return {
            "features": self.feature_stats,
            "target": self.target_stats,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "BaselineStats":
        obj = cls.__new__(cls)
        obj.feature_stats = data["features"]
        obj.target_stats = data["target"]
        return obj


class DriftDetector:
    """Detect data drift by comparing current batch against baseline.

    Uses simple statistical checks:
    - Mean shift: |current_mean - baseline_mean| / baseline_std > threshold
    - Std ratio: |current_std / baseline_std - 1| > threshold
    - Range violation: % of values outside baseline [min, max]
    """

    def __init__(self, baseline: BaselineStats, mean_threshold: float = 0.5, std_threshold: float = 0.5):
        self.baseline = baseline
        self.mean_threshold = mean_threshold
        self.std_threshold = std_threshold

    def check_drift(
        self,
        X_current: pd.DataFrame,
        features: Optional[List[str]] = None,
    ) -> DriftReport:
        """Run drift checks on a batch of incoming data."""
        report = DriftReport()
        check_features = features or list(self.baseline.feature_stats.keys())

        for feat in check_features:
            if feat not in X_current.columns or feat not in self.baseline.feature_stats:
                continue

            stats = self.baseline.feature_stats[feat]
            current = X_current[feat].dropna()

            if len(current) == 0:
                continue

            # Mean shift check
            baseline_std = stats["std"] if stats["std"] > 0 else 1.0
            mean_shift = abs(float(current.mean()) - stats["mean"]) / baseline_std
            report.alerts.append(DriftAlert(
                feature=feat,
                metric="mean_shift",
                baseline_value=stats["mean"],
                current_value=float(current.mean()),
                threshold=self.mean_threshold,
                triggered=mean_shift > self.mean_threshold,
            ))

            # Std ratio check
            current_std = float(current.std()) if len(current) > 1 else 0.0
            std_ratio = abs(current_std / baseline_std - 1) if baseline_std > 0 else 0.0
            report.alerts.append(DriftAlert(
                feature=feat,
                metric="std_ratio",
                baseline_value=stats["std"],
                current_value=current_std,
                threshold=self.std_threshold,
                triggered=std_ratio > self.std_threshold,
            ))

            # Range violation check
            out_of_range = ((current < stats["min"]) | (current > stats["max"])).sum()
            oor_pct = out_of_range / len(current)
            report.alerts.append(DriftAlert(
                feature=feat,
                metric="range_violation_pct",
                baseline_value=0.0,
                current_value=float(oor_pct),
                threshold=0.10,  # >10% out of range
                triggered=oor_pct > 0.10,
            ))

        if report.has_drift:
            logger.warning("Drift detected!\n%s", report.summary())
        else:
            logger.info("No drift detected across %d features", len(check_features))

        return report


class PredictionMonitor:
    """Track prediction quality over time with a rolling window."""

    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self.predictions: List[float] = []
        self.actuals: List[float] = []
        self.timestamps: List[str] = []

    def log_prediction(self, predicted: float, actual: Optional[float] = None):
        """Record a prediction (and optionally the actual value)."""
        self.predictions.append(predicted)
        self.timestamps.append(datetime.now(tz=None).isoformat())
        if actual is not None:
            self.actuals.append(actual)

        # Keep rolling window
        if len(self.predictions) > self.window_size:
            self.predictions = self.predictions[-self.window_size:]
            self.timestamps = self.timestamps[-self.window_size:]
            if self.actuals:
                self.actuals = self.actuals[-self.window_size:]

    def get_stats(self) -> Dict[str, float]:
        """Get current prediction distribution stats."""
        if not self.predictions:
            return {}

        preds = np.array(self.predictions)
        stats = {
            "count": len(preds),
            "mean": float(preds.mean()),
            "std": float(preds.std()),
            "min": float(preds.min()),
            "max": float(preds.max()),
            "p25": float(np.percentile(preds, 25)),
            "p50": float(np.percentile(preds, 50)),
            "p75": float(np.percentile(preds, 75)),
        }

        if len(self.actuals) >= 10:
            actuals = np.array(self.actuals[-len(self.predictions):])
            pred_subset = preds[:len(actuals)]
            errors = actuals - pred_subset
            stats["mae"] = float(np.abs(errors).mean())
            stats["rmse"] = float(np.sqrt((errors ** 2).mean()))

        return stats
