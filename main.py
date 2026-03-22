"""Voltix CLI — Orchestrates the full energy prediction pipeline."""

import argparse
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Ensure src/ is in the path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from voltix.data_loader import load_energy_data, load_weather_data, merge_energy_weather
from voltix.data_quality import validate_energy, validate_weather, validate_merged
from voltix.experiment import (
    init_mlflow,
    log_data_quality,
    log_training_run,
    log_forecast_run,
    compare_runs,
    get_best_run,
)
from voltix.feature_engineering import engineer_features, preprocess_for_training, split_train_test
from voltix.model import evaluate_on_test_months, load_model, train_xgboost
from voltix.forecasting import (
    get_weather_forecast,
    plot_week_with_forecast,
    predict_next_48h,
    prepare_last_known,
    prepare_weather_hourly,
    fill_missing_weather,
)


def setup_logging(log_dir: str = "logs"):
    """Configure logging with console output and rotating file handler."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)

    # Rotating file handler (5 MB per file, keep 3 backups)
    file_handler = RotatingFileHandler(
        f"{log_dir}/voltix.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(console)
    root.addHandler(file_handler)


setup_logging()
logger = logging.getLogger("voltix")


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def cmd_train(cfg: dict):
    """Run phases 1-6: load data, engineer features, train model, evaluate.

    All hyperparameters, metrics, and artifacts are tracked in MLflow.
    """
    # Initialize MLflow
    mlflow_cfg = cfg.get("mlflow", {})
    init_mlflow(
        experiment_name=mlflow_cfg.get("experiment_name", "voltix-energy-forecast"),
        tracking_uri=mlflow_cfg.get("tracking_uri", "mlruns"),
    )

    import mlflow
    with mlflow.start_run(run_name=mlflow_cfg.get("run_name")) as run:
        run_id = run.info.run_id
        logger.info("MLflow run: %s", run_id)

        # ── PHASE 1: Data Loading ──
        logger.info("=" * 50)
        logger.info("PHASE 1: Data Loading & Cleaning")
        logger.info("=" * 50)
        df_energy = load_energy_data(cfg["data"]["energy_csv"])
        df_weather = load_weather_data(cfg["data"]["weather_json"])
        df_merged = merge_energy_weather(df_energy, df_weather)

        # Data quality validation + log to MLflow
        logger.info("Running data quality checks...")
        report_energy = validate_energy(df_energy)
        report_weather = validate_weather(df_weather)
        report_merged = validate_merged(df_merged)

        log_data_quality(report_energy)
        log_data_quality(report_weather)
        log_data_quality(report_merged)

        report_energy.raise_on_errors()
        report_weather.raise_on_errors()
        report_merged.raise_on_errors()
        logger.info("All data quality checks passed")

        # ── PHASE 2: Feature Engineering ──
        logger.info("=" * 50)
        logger.info("PHASE 2: Feature Engineering")
        logger.info("=" * 50)
        df_features, usage_min, usage_max = engineer_features(df_merged)

        # ── PHASE 3: Preprocessing ──
        logger.info("=" * 50)
        logger.info("PHASE 3: Preprocessing")
        logger.info("=" * 50)
        X, y, df_clean = preprocess_for_training(df_features)

        # ── PHASE 4: Train/Test Split ──
        logger.info("=" * 50)
        logger.info("PHASE 4: Train/Test Split")
        logger.info("=" * 50)
        train_range = (cfg["split"]["train_start"], cfg["split"]["train_end"])
        test_range = (cfg["split"]["test_start"], cfg["split"]["test_end"])
        X_train, y_train, X_test, y_test, df_train, df_test = split_train_test(
            df_clean, train_range, test_range
        )

        mlflow.log_params({
            "train_start": cfg["split"]["train_start"],
            "train_end": cfg["split"]["train_end"],
            "test_start": cfg["split"]["test_start"],
            "test_end": cfg["split"]["test_end"],
        })

        # ── PHASE 5: Model Training ──
        logger.info("=" * 50)
        logger.info("PHASE 5: Model Training (XGBoost)")
        logger.info("=" * 50)
        model, grid_search = train_xgboost(
            X_train,
            y_train,
            param_grid=cfg["model"]["param_grid"],
            n_splits=cfg["model"]["cv_splits"],
            model_output_path=cfg["model"]["output_path"],
            return_grid_search=True,
        )

        # Log hyperparameters and metrics
        mlflow.log_params({f"best_{k}": v for k, v in grid_search.best_params_.items()})
        mlflow.log_metric("cv_best_score_rmse", float(-grid_search.best_score_) ** 0.5)

        # ── PHASE 6: Evaluation ──
        logger.info("=" * 50)
        logger.info("PHASE 6: Model Evaluation")
        logger.info("=" * 50)
        summary = evaluate_on_test_months(
            model, X_test, y_test, df_test, usage_min, usage_max,
            save_dir=cfg["output"].get("eval_plots_dir"),
        )

        # Log evaluation metrics
        mlflow.log_metrics({
            "eval_avg_mae_kw": summary["avg_mae"],
            "eval_max_mae_kw": summary["max_mae"],
            "eval_avg_rmse_kw": summary["avg_rmse"],
            "eval_max_rmse_kw": summary["max_rmse"],
        })
        mlflow.log_params({"usage_min": usage_min, "usage_max": usage_max})

        # Log model artifact with registry
        import mlflow.xgboost
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name="voltix-xgboost",
        )

        # Log feature importance
        import json
        fi = dict(sorted(
            zip(X_train.columns.tolist(), model.feature_importances_.tolist()),
            key=lambda x: x[1], reverse=True,
        ))
        fi_path = "feature_importance.json"
        with open(fi_path, "w") as f:
            json.dump(fi, f, indent=2)
        mlflow.log_artifact(fi_path)
        Path(fi_path).unlink()

        logger.info("Final metrics: %s", summary)
        logger.info("MLflow run completed: %s", run_id)
        logger.info("View results: mlflow ui  (then open http://localhost:5000)")


def cmd_forecast(cfg: dict):
    """Run phase 7: 48-hour forecast using a trained model."""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        logger.error("OPENWEATHER_API_KEY not set in .env")
        sys.exit(1)

    # Initialize MLflow
    mlflow_cfg = cfg.get("mlflow", {})
    init_mlflow(
        experiment_name=mlflow_cfg.get("experiment_name", "voltix-energy-forecast"),
        tracking_uri=mlflow_cfg.get("tracking_uri", "mlruns"),
    )

    import mlflow
    with mlflow.start_run(run_name="forecast-48h") as run:
        mlflow.set_tag("run_type", "forecast")

        logger.info("=" * 50)
        logger.info("PHASE 7: 48h Forecast")
        logger.info("=" * 50)

        # Load model and data
        model = load_model(cfg["model"]["output_path"])
        df_energy = load_energy_data(cfg["data"]["energy_csv"])
        df_weather = load_weather_data(cfg["data"]["weather_json"])

        usage_min = df_energy["Usage_kW"].min()
        usage_max = df_energy["Usage_kW"].max()

        # Prepare last known features
        df_last_known = prepare_last_known(
            df_energy, buffer_minutes=cfg["forecast"]["buffer_minutes"]
        )

        # Get weather forecast
        lat = cfg["location"]["lat"]
        lon = cfg["location"]["lon"]
        weather_raw = get_weather_forecast(lat, lon, api_key)
        weather_hourly = prepare_weather_hourly(weather_raw.get("hourly", []))

        weather_features = ["temp", "humidity", "clouds"]
        weather_filled = fill_missing_weather(weather_hourly, df_weather, weather_features)

        # Predict
        df_48h = predict_next_48h(model, df_last_known, usage_min, usage_max, weather_filled)

        # Log forecast stats
        mlflow.log_metrics({
            "forecast_points": len(df_48h),
            "forecast_mean_kw": float(df_48h["Usage_kW"].mean()),
            "forecast_max_kw": float(df_48h["Usage_kW"].max()),
            "forecast_min_kw": float(df_48h["Usage_kW"].min()),
        })

        # Save and log artifact
        Path(cfg["output"]["forecasts_dir"]).mkdir(parents=True, exist_ok=True)
        csv_path = f"{cfg['output']['forecasts_dir']}/forecast_48h.csv"
        df_48h.to_csv(csv_path, index=False)
        mlflow.log_artifact(csv_path)

        # Plot
        plot_week_with_forecast(
            df_energy, df_48h,
            output_dir=cfg["output"]["forecasts_dir"],
            timezone_str=cfg["forecast"]["timezone"],
        )

        logger.info("Forecast complete. Results in %s/", cfg["output"]["forecasts_dir"])


def cmd_compare(cfg: dict):
    """Compare top training runs side by side."""
    mlflow_cfg = cfg.get("mlflow", {})
    init_mlflow(
        experiment_name=mlflow_cfg.get("experiment_name", "voltix-energy-forecast"),
        tracking_uri=mlflow_cfg.get("tracking_uri", "mlruns"),
    )

    df = compare_runs(
        experiment_name=mlflow_cfg.get("experiment_name", "voltix-energy-forecast"),
        metric="eval_avg_mae_kw",
        top_n=10,
    )

    if df.empty:
        logger.info("No training runs found. Run 'python main.py train' first.")
        return

    # Display key columns
    display_cols = [c for c in df.columns if any(
        k in c for k in ["run_id", "run_name", "eval_", "best_", "cv_"]
    )]
    print("\n" + "=" * 80)
    print("TOP TRAINING RUNS (sorted by eval_avg_mae_kw)")
    print("=" * 80)
    print(df[display_cols].to_string(index=False))
    print()

    best = get_best_run(
        experiment_name=mlflow_cfg.get("experiment_name", "voltix-energy-forecast"),
        metric="eval_avg_mae_kw",
    )
    if best:
        print(f"Best run: {best['run_id'][:8]} — MAE: {best['metrics'].get('eval_avg_mae_kw', 'N/A'):.4f} kW")


def cmd_full(cfg: dict):
    """Run the complete pipeline: train + forecast."""
    cmd_train(cfg)
    cmd_forecast(cfg)


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Voltix — Smart short-term energy predictor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  train      Load data, engineer features, train XGBoost, evaluate (tracked in MLflow)
  forecast   Generate 48h forecast using trained model
  compare    Compare top training runs side by side
  full       Run complete pipeline (train + forecast)

Examples:
  python main.py train
  python main.py forecast
  python main.py compare
  python main.py full --config config/config.yaml

MLflow UI:
  mlflow ui    (then open http://localhost:5000)
        """,
    )
    parser.add_argument(
        "command", choices=["train", "forecast", "compare", "full"],
        help="Pipeline step to run",
    )
    parser.add_argument("--config", default="config/config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)

    commands = {
        "train": cmd_train,
        "forecast": cmd_forecast,
        "compare": cmd_compare,
        "full": cmd_full,
    }
    commands[args.command](cfg)


if __name__ == "__main__":
    main()
