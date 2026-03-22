"""XGBoost model training and evaluation."""

import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

logger = logging.getLogger(__name__)

DEFAULT_PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5],
    "learning_rate": [0.01, 0.1],
    "subsample": [0.8],
    "colsample_bytree": [0.8],
}


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: dict = None,
    n_splits: int = 5,
    model_output_path: str = "models/xgboost_best_model.joblib",
    return_grid_search: bool = False,
):
    """Train XGBoost regressor with TimeSeriesSplit and GridSearchCV.

    Saves best model to disk.
    Returns (model, grid_search) if return_grid_search=True, else just model.
    """
    if param_grid is None:
        param_grid = DEFAULT_PARAM_GRID

    logger.info("Starting XGBoost training with %d CV splits", n_splits)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    model = xgb.XGBRegressor(objective="reg:squarederror", verbosity=0, eval_metric="rmse")

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="neg_mean_squared_error",
        cv=tscv,
        verbose=1,
        n_jobs=-1,
        return_train_score=True,
    )

    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_

    logger.info("Best parameters: %s", grid_search.best_params_)

    # Save model
    Path(model_output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_output_path)
    logger.info("Model saved to %s", model_output_path)

    if return_grid_search:
        return best_model, grid_search
    return best_model


def plot_grid_search_results(grid_search: GridSearchCV, save_path: str = None):
    """Plot CV performance across parameter combinations."""
    results = grid_search.cv_results_
    mean_train_score = -np.array(results["mean_train_score"])
    mean_test_score = -np.array(results["mean_test_score"])

    plt.figure(figsize=(10, 5))
    plt.plot(mean_train_score, label="Train RMSE")
    plt.plot(mean_test_score, label="CV Mean RMSE")
    plt.title("Grid Search Cross-Validation Performance")
    plt.xlabel("Parameter combination index")
    plt.ylabel("RMSE")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()


def evaluate_on_test_months(
    model: xgb.XGBRegressor,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    df_test: pd.DataFrame,
    usage_min: float,
    usage_max: float,
    save_dir: str = None,
) -> dict:
    """Evaluate model per month on test set. Returns summary metrics dict."""
    y_pred = model.predict(X_test)
    y_pred_real = y_pred * (usage_max - usage_min) + usage_min
    y_test_real = y_test * (usage_max - usage_min) + usage_min

    df_plot = df_test.copy()
    df_plot["Predicted_kW"] = y_pred_real
    df_plot["Actual_kW"] = y_test_real.values
    df_plot["Month"] = df_plot["Date & Time"].dt.to_period("M")

    mae_list, rmse_list = [], []

    for month in df_plot["Month"].unique():
        df_month = df_plot[df_plot["Month"] == month]
        mae = mean_absolute_error(df_month["Actual_kW"], df_month["Predicted_kW"])
        rmse = mean_squared_error(df_month["Actual_kW"], df_month["Predicted_kW"]) ** 0.5
        mae_list.append(mae)
        rmse_list.append(rmse)

        plt.figure(figsize=(12, 4))
        plt.plot(df_month["Date & Time"], df_month["Actual_kW"], label="Actual", alpha=0.7)
        plt.plot(df_month["Date & Time"], df_month["Predicted_kW"], label="Predicted", alpha=0.7)
        plt.title(f"{month} — MAE: {mae:.2f} kW, RMSE: {rmse:.2f} kW")
        plt.xlabel("Date")
        plt.ylabel("Consumption [kW]")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            plt.savefig(f"{save_dir}/eval_{month}.png")
        plt.show()

    summary = {
        "avg_mae": float(np.mean(mae_list)),
        "max_mae": float(np.max(mae_list)),
        "avg_rmse": float(np.mean(rmse_list)),
        "max_rmse": float(np.max(rmse_list)),
    }
    logger.info("Evaluation summary: %s", summary)
    return summary


def load_model(path: str) -> xgb.XGBRegressor:
    """Load a saved XGBoost model from disk."""
    logger.info("Loading model from %s", path)
    return joblib.load(path)
