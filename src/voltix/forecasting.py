"""48-hour energy consumption forecasting utilities."""

import logging
import os
from datetime import datetime, timedelta, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytz
import requests
import xgboost as xgb

from .feature_engineering import LAG_STEPS, ROLLING_WINDOWS, engineer_features

logger = logging.getLogger(__name__)


def get_weather_forecast(lat: float, lon: float, api_key: str, units: str = "metric") -> dict:
    """Query OpenWeather One Call API 3.0 for hourly forecast."""
    url = "https://api.openweathermap.org/data/3.0/onecall"
    params = {
        "lat": lat,
        "lon": lon,
        "appid": api_key,
        "units": units,
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def prepare_weather_hourly(hourly_data: list) -> pd.DataFrame:
    """Convert OpenWeather hourly forecast into DataFrame with datetime index."""
    df = pd.DataFrame(hourly_data)
    df["Date & Time"] = pd.to_datetime(df["dt"], unit="s")
    df["weather_main"] = df["weather"].apply(
        lambda x: x[0]["main"] if isinstance(x, list) and len(x) > 0 else None
    )
    dummies = pd.get_dummies(df["weather_main"], prefix="weather")
    df = pd.concat([df, dummies], axis=1)
    cols = ["Date & Time", "temp", "humidity", "clouds"] + list(dummies.columns)
    df_result = df[cols].copy()
    df_result.set_index("Date & Time", inplace=True)
    return df_result


def fill_missing_weather(
    df_forecast: pd.DataFrame,
    df_hist_weather: pd.DataFrame,
    weather_features: list,
) -> pd.DataFrame:
    """Fill missing weather values in forecast using historical month/hour averages."""

    def ensure_datetime_index(df):
        if not isinstance(df.index, pd.DatetimeIndex):
            if "Date & Time" in df.columns:
                df = df.set_index("Date & Time")
            df.index = pd.to_datetime(df.index)
        return df

    df_hist = ensure_datetime_index(df_hist_weather.copy())
    df_hist["month"] = df_hist.index.month
    df_hist["hour"] = df_hist.index.hour

    df = ensure_datetime_index(df_forecast.copy())
    df["month"] = df.index.month
    df["hour"] = df.index.hour

    available_features = [f for f in weather_features if f in df.columns and f in df_hist.columns]
    avg_by_mh = df_hist.groupby(["month", "hour"])[available_features].mean()

    full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq="1h")
    df = df.reindex(full_range)
    df["month"] = df.index.month
    df["hour"] = df.index.hour

    for feature in available_features:
        missing = df[feature].isna()
        if missing.any():
            logger.info("Filling %d missing values for '%s'", missing.sum(), feature)
            df.loc[missing, feature] = df.loc[missing].apply(
                lambda row: avg_by_mh.loc[(row["month"], row["hour"])][feature]
                if (row["month"], row["hour"]) in avg_by_mh.index
                else np.nan,
                axis=1,
            )

    return df.drop(columns=["month", "hour"])


def prepare_last_known(df_energy: pd.DataFrame, buffer_minutes: int = 1440, max_attempts: int = 5) -> pd.DataFrame:
    """Build feature DataFrame from last known consumption, expanding window if needed."""
    df = df_energy.copy()
    df["Date & Time"] = pd.to_datetime(df["Date & Time"])
    df = df.sort_values("Date & Time")

    for attempt in range(max_attempts):
        cutoff = df["Date & Time"].max() - pd.Timedelta(minutes=buffer_minutes)
        df_window = df[df["Date & Time"] > cutoff]

        logger.info("Attempt %d: buffer %d min — %d rows", attempt + 1, buffer_minutes, len(df_window))

        if not df_window.empty:
            df_feat, _, _ = engineer_features(df_window)
            df_feat = df_feat.dropna().copy()
            if not df_feat.empty:
                logger.info("Last known data ready: %d rows", len(df_feat))
                return df_feat

        buffer_minutes *= 2

    raise ValueError("Failed to prepare last known data after multiple attempts.")


def predict_next_48h(
    model: xgb.XGBRegressor,
    df_last_known: pd.DataFrame,
    usage_min: float,
    usage_max: float,
    weather_forecast: pd.DataFrame,
) -> pd.DataFrame:
    """Generate 48-hour ahead forecast using trained model, step by step."""
    target_col = "Usage_kW"
    df_hist = df_last_known.copy().set_index("Date & Time")
    forecast_start = df_hist.index.max() + pd.Timedelta(minutes=15)
    forecast_range = pd.date_range(start=forecast_start, periods=48 * 4, freq="15min")

    predictions = []

    for timestamp in forecast_range:
        row = {
            "Date & Time": timestamp,
            "hour": timestamp.hour,
            "minute": timestamp.minute,
            "dayofweek": timestamp.dayofweek,
            "is_weekend": int(timestamp.dayofweek in [5, 6]),
            "hour_sin": np.sin(2 * np.pi * timestamp.hour / 24),
            "hour_cos": np.cos(2 * np.pi * timestamp.hour / 24),
            "is_night": 1 if timestamp.hour < 6 or timestamp.hour >= 22 else 0,
        }

        df_temp = pd.concat([df_hist, pd.DataFrame([row]).set_index("Date & Time")])
        df_temp = df_temp.sort_index()

        for lag in LAG_STEPS:
            row[f"lag_{lag}"] = (
                df_temp[target_col].shift(1).iloc[-lag] if len(df_temp) >= lag else np.nan
            )

        for window in ROLLING_WINDOWS:
            row[f"rolling_mean_{window}"] = df_temp[target_col].shift(1).rolling(window).mean().iloc[-1]
            row[f"rolling_std_{window}"] = df_temp[target_col].shift(1).rolling(window).std().iloc[-1]

        if timestamp in weather_forecast.index:
            for col in weather_forecast.columns:
                row[col] = weather_forecast.loc[timestamp, col]

        row_df = pd.DataFrame([row]).ffill().bfill()
        X_pred = row_df.drop(columns=["Date & Time"])
        X_pred = X_pred.reindex(columns=model.get_booster().feature_names, fill_value=0)

        y_pred_norm = model.predict(X_pred)[0]
        y_pred = y_pred_norm * (usage_max - usage_min) + usage_min

        row["Usage_kW"] = y_pred
        df_hist.loc[timestamp] = row
        predictions.append({"Date & Time": timestamp, "Usage_kW": y_pred})

    logger.info("48h forecast complete: %d predictions", len(predictions))
    return pd.DataFrame(predictions)


def plot_week_with_forecast(
    df_real: pd.DataFrame,
    df_forecast: pd.DataFrame,
    output_dir: str = "forecasts",
    timezone_str: str = "America/Costa_Rica",
):
    """Plot past 5 days of real data and 2 days of forecast. Save as PNG."""
    tz = pytz.timezone(timezone_str)
    now = datetime.now(tz)

    df_real_plot = df_real.copy()
    df_real_plot["Date & Time"] = pd.to_datetime(df_real_plot["Date & Time"])
    past_start = now - timedelta(days=5)
    df_real_plot = df_real_plot[df_real_plot["Date & Time"] >= past_start]

    df_forecast_plot = df_forecast.copy()
    df_forecast_plot["Date & Time"] = pd.to_datetime(df_forecast_plot["Date & Time"])
    future_end = now + timedelta(days=2)
    df_forecast_plot = df_forecast_plot[df_forecast_plot["Date & Time"] <= future_end]

    plt.figure(figsize=(12, 5))
    plt.plot(df_real_plot["Date & Time"], df_real_plot["Usage_kW"], label="Real (past 5 days)", color="blue")
    plt.plot(df_forecast_plot["Date & Time"], df_forecast_plot["Usage_kW"], label="Forecast (next 48h)", color="orange")
    plt.axvline(now, color="red", linestyle="--", label="Now")
    plt.title("Consumption History and 48h Forecast")
    plt.xlabel("Date")
    plt.ylabel("Consumption [kW]")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    timestamp_str = now.strftime("%Y-%m-%d_%H-%M-%S")
    save_path = os.path.join(output_dir, f"forecast_plot_{timestamp_str}.png")
    plt.savefig(save_path)
    logger.info("Forecast plot saved: %s", save_path)
    plt.show()
