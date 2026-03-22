"""MLflow experiment tracking and model registry for Voltix.

Provides a thin wrapper around MLflow to:
- Track hyperparameters, metrics, and artifacts per training run
- Register and version models automatically
- Compare runs side by side
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENT = "voltix-energy-forecast"
DEFAULT_TRACKING_URI = "mlruns"
MODEL_NAME = "voltix-xgboost"


def init_mlflow(
    experiment_name: str = DEFAULT_EXPERIMENT,
    tracking_uri: str = DEFAULT_TRACKING_URI,
):
    """Initialize MLflow tracking URI and experiment."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    logger.info(
        "MLflow initialized — experiment: '%s', tracking: '%s'",
        experiment_name,
        tracking_uri,
    )


def log_data_quality(report) -> None:
    """Log data quality report metrics to the active MLflow run."""
    total = len(report.checks)
    passed = sum(1 for c in report.checks if c.passed)
    errors = len(report.errors)
    warnings = len(report.warnings)

    mlflow.log_metrics({
        f"dq_{report.dataset_name}_total_rows": report.total_rows,
        f"dq_{report.dataset_name}_checks_total": total,
        f"dq_{report.dataset_name}_checks_passed": passed,
        f"dq_{report.dataset_name}_errors": errors,
        f"dq_{report.dataset_name}_warnings": warnings,
    })


def log_training_run(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_params: Dict[str, Any],
    usage_min: float,
    usage_max: float,
    grid_search=None,
    run_name: Optional[str] = None,
    tags: Optional[Dict[str, str]] = None,
) -> str:
    """Log a full training run to MLflow.

    Logs: hyperparameters, train/test metrics, feature importance,
    dataset info, and the model artifact.

    Returns the MLflow run_id.
    """
    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        logger.info("MLflow run started: %s (id: %s)", run_name or "unnamed", run_id)

        # Tags
        default_tags = {"model_type": "xgboost", "pipeline": "voltix"}
        if tags:
            default_tags.update(tags)
        mlflow.set_tags(default_tags)

        # Hyperparameters
        mlflow.log_params(best_params)
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("train_samples", X_train.shape[0])
        mlflow.log_param("test_samples", X_test.shape[0])
        mlflow.log_param("usage_min", usage_min)
        mlflow.log_param("usage_max", usage_max)

        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        # Normalized metrics
        train_metrics = _compute_metrics(y_train, y_pred_train, prefix="train")
        test_metrics = _compute_metrics(y_test, y_pred_test, prefix="test")
        mlflow.log_metrics({**train_metrics, **test_metrics})

        # Denormalized metrics (real kW scale)
        y_test_real = y_test * (usage_max - usage_min) + usage_min
        y_pred_real = y_pred_test * (usage_max - usage_min) + usage_min
        real_metrics = _compute_metrics(y_test_real, y_pred_real, prefix="test_real_kw")
        mlflow.log_metrics(real_metrics)

        # Grid search CV score
        if grid_search is not None:
            mlflow.log_metric("cv_best_score", -grid_search.best_score_)

        # Feature importance
        _log_feature_importance(model, X_train.columns.tolist())

        # Log model with MLflow's XGBoost flavor
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
        )

        logger.info("MLflow run completed: %s", run_id)
        logger.info("Test metrics (real kW): %s", real_metrics)
        return run_id


def log_forecast_run(
    df_forecast: pd.DataFrame,
    model_run_id: str,
    weather_source: str = "openweather",
    run_name: Optional[str] = None,
) -> str:
    """Log a forecast run with metadata about the prediction."""
    with mlflow.start_run(run_name=run_name or "forecast") as run:
        run_id = run.info.run_id

        mlflow.set_tags({
            "pipeline": "voltix",
            "run_type": "forecast",
            "model_run_id": model_run_id,
            "weather_source": weather_source,
        })

        mlflow.log_metrics({
            "forecast_points": len(df_forecast),
            "forecast_mean_kw": float(df_forecast["Usage_kW"].mean()),
            "forecast_max_kw": float(df_forecast["Usage_kW"].max()),
            "forecast_min_kw": float(df_forecast["Usage_kW"].min()),
            "forecast_std_kw": float(df_forecast["Usage_kW"].std()),
        })

        # Save forecast CSV as artifact
        forecast_path = "forecasts/latest_forecast.csv"
        Path("forecasts").mkdir(parents=True, exist_ok=True)
        df_forecast.to_csv(forecast_path, index=False)
        mlflow.log_artifact(forecast_path)

        logger.info("Forecast run logged: %s", run_id)
        return run_id


def get_best_run(
    experiment_name: str = DEFAULT_EXPERIMENT,
    metric: str = "test_real_kw_mae",
    ascending: bool = True,
) -> Optional[Dict[str, Any]]:
    """Get the best run from an experiment by a given metric."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        logger.warning("Experiment '%s' not found", experiment_name)
        return None

    order = "ASC" if ascending else "DESC"
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"metrics.{metric} > 0",
        order_by=[f"metrics.{metric} {order}"],
        max_results=1,
    )

    if not runs:
        logger.warning("No runs found with metric '%s'", metric)
        return None

    best = runs[0]
    return {
        "run_id": best.info.run_id,
        "run_name": best.data.tags.get("mlflow.runName", ""),
        "metrics": best.data.metrics,
        "params": best.data.params,
    }


def compare_runs(
    experiment_name: str = DEFAULT_EXPERIMENT,
    metric: str = "test_real_kw_mae",
    top_n: int = 5,
) -> pd.DataFrame:
    """Compare top N runs from an experiment, sorted by a metric."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        logger.warning("Experiment '%s' not found", experiment_name)
        return pd.DataFrame()

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"metrics.{metric} > 0",
        order_by=[f"metrics.{metric} ASC"],
        max_results=top_n,
    )

    rows = []
    for r in runs:
        row = {
            "run_id": r.info.run_id[:8],
            "run_name": r.data.tags.get("mlflow.runName", ""),
            **{f"param_{k}": v for k, v in r.data.params.items()},
            **r.data.metrics,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    logger.info("Compared %d runs on metric '%s'", len(df), metric)
    return df


def load_production_model(model_name: str = MODEL_NAME, stage: str = "latest"):
    """Load the latest registered model version."""
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise ValueError(f"No versions found for model '{model_name}'")

    latest = sorted(versions, key=lambda v: int(v.version), reverse=True)[0]
    model_uri = f"models:/{model_name}/{latest.version}"
    logger.info("Loading model %s version %s", model_name, latest.version)
    return mlflow.xgboost.load_model(model_uri)


# ──────────────────────────────
# Internal helpers
# ──────────────────────────────

def _compute_metrics(y_true, y_pred, prefix: str) -> Dict[str, float]:
    """Compute regression metrics with a given prefix."""
    return {
        f"{prefix}_mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        f"{prefix}_r2": float(r2_score(y_true, y_pred)),
    }


def _log_feature_importance(model, feature_names: list):
    """Log feature importance as a JSON artifact."""
    importance = model.feature_importances_
    fi = dict(sorted(zip(feature_names, importance.tolist()), key=lambda x: x[1], reverse=True))

    fi_path = "feature_importance.json"
    with open(fi_path, "w") as f:
        json.dump(fi, f, indent=2)
    mlflow.log_artifact(fi_path)
    Path(fi_path).unlink()

    # Log top 10 as metrics
    for i, (name, val) in enumerate(list(fi.items())[:10]):
        mlflow.log_metric(f"fi_top{i+1}_{name}", val)
