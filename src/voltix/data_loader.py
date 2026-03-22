"""Data loading and merging utilities for energy and weather datasets."""

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class DataLoadError(Exception):
    """Raised when data loading fails."""

    pass


def load_energy_data(csv_path: str) -> pd.DataFrame:
    """Load energy consumption CSV and parse datetime column.

    Raises:
        DataLoadError: If file not found or required columns missing.
    """
    logger.info("Loading energy dataset from %s", csv_path)
    path = Path(csv_path)
    if not path.exists():
        raise DataLoadError(f"Energy CSV not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path, usecols=["Date & Time", "Usage [kW]"])
    except ValueError as e:
        raise DataLoadError(f"Required columns missing in {csv_path}: {e}") from e

    df.rename(columns={"Usage [kW]": "Usage_kW"}, inplace=True)
    df["Date & Time"] = pd.to_datetime(df["Date & Time"], errors="coerce")

    n_bad_dates = df["Date & Time"].isna().sum()
    if n_bad_dates > 0:
        logger.warning("Dropped %d rows with unparseable dates", n_bad_dates)
        df.dropna(subset=["Date & Time"], inplace=True)

    df.sort_values("Date & Time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info("Energy data loaded: %d rows", len(df))
    return df


def load_weather_data(json_path: str) -> pd.DataFrame:
    """Parse weather data from OpenWeather JSON format into a flat DataFrame.

    Raises:
        DataLoadError: If file not found or JSON parsing fails.
    """
    logger.info("Loading weather dataset from %s", json_path)
    path = Path(json_path)
    if not path.exists():
        raise DataLoadError(f"Weather JSON not found: {json_path}")

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise DataLoadError(f"Invalid JSON in {json_path}: {e}") from e

    if not isinstance(data, list):
        raise DataLoadError(f"Expected JSON array in {json_path}, got {type(data).__name__}")

    records = []
    parse_errors = 0
    for entry in data:
        main = entry.get("main", {})
        clouds = entry.get("clouds", {})
        wind = entry.get("wind", {})
        dt_iso = entry.get("dt_iso", "").split(" +")[0]

        if dt_iso:
            try:
                records.append({
                    "Date & Time": pd.to_datetime(dt_iso),
                    "temp": main.get("temp"),
                    "feels_like": main.get("feels_like"),
                    "pressure": main.get("pressure"),
                    "humidity": main.get("humidity"),
                    "dew_point": main.get("dew_point"),
                    "cloud_coverage": clouds.get("all"),
                    "wind_speed": wind.get("speed"),
                    "wind_deg": wind.get("deg"),
                })
            except Exception:
                parse_errors += 1

    if parse_errors > 0:
        logger.warning("Skipped %d weather entries with parse errors", parse_errors)

    df_weather = pd.DataFrame(records)
    df_weather.dropna(subset=["Date & Time"], inplace=True)
    df_weather.sort_values("Date & Time", inplace=True)
    df_weather.reset_index(drop=True, inplace=True)
    logger.info("Weather data loaded: %d rows", len(df_weather))
    return df_weather


def merge_energy_weather(df_energy: pd.DataFrame, df_weather: pd.DataFrame) -> pd.DataFrame:
    """Merge energy and weather data on 'Date & Time' with forward fill.

    Raises:
        DataLoadError: If either DataFrame is empty.
    """
    if df_energy.empty:
        raise DataLoadError("Cannot merge: energy DataFrame is empty")
    if df_weather.empty:
        raise DataLoadError("Cannot merge: weather DataFrame is empty")

    logger.info("Merging energy and weather datasets")
    df = pd.merge_asof(df_energy, df_weather, on="Date & Time", direction="backward")
    df = df.ffill()
    logger.info("Merged dataset shape: %s", df.shape)
    return df
