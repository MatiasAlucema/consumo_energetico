"""Shared fixtures for Voltix test suite."""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_energy_df():
    """Minimal energy consumption DataFrame for testing."""
    dates = pd.date_range("2024-01-01", periods=200, freq="15min")
    np.random.seed(42)
    usage = np.abs(np.random.normal(2.5, 0.8, len(dates)))
    return pd.DataFrame({"Date & Time": dates, "Usage_kW": usage})


@pytest.fixture
def sample_weather_df():
    """Minimal weather DataFrame for testing."""
    dates = pd.date_range("2024-01-01", periods=50, freq="1h")
    np.random.seed(42)
    return pd.DataFrame({
        "Date & Time": dates,
        "temp": np.random.normal(25, 5, len(dates)),
        "feels_like": np.random.normal(26, 5, len(dates)),
        "pressure": np.random.normal(1013, 5, len(dates)),
        "humidity": np.random.uniform(40, 95, len(dates)),
        "dew_point": np.random.normal(18, 3, len(dates)),
        "cloud_coverage": np.random.uniform(0, 100, len(dates)),
        "wind_speed": np.random.uniform(0, 15, len(dates)),
        "wind_deg": np.random.uniform(0, 360, len(dates)),
    })


@pytest.fixture
def sample_energy_csv(sample_energy_df, tmp_path):
    """Write sample energy data to a temp CSV and return its path."""
    df = sample_energy_df.rename(columns={"Usage_kW": "Usage [kW]"})
    path = tmp_path / "energy.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def sample_weather_json(sample_weather_df, tmp_path):
    """Write sample weather data to OpenWeather-like JSON and return its path."""
    records = []
    for _, row in sample_weather_df.iterrows():
        records.append({
            "dt_iso": row["Date & Time"].strftime("%Y-%m-%d %H:%M:%S") + " +0000",
            "main": {
                "temp": row["temp"],
                "feels_like": row["feels_like"],
                "pressure": row["pressure"],
                "humidity": row["humidity"],
                "dew_point": row["dew_point"],
            },
            "clouds": {"all": row["cloud_coverage"]},
            "wind": {"speed": row["wind_speed"], "deg": row["wind_deg"]},
        })
    path = tmp_path / "weather.json"
    with open(path, "w") as f:
        json.dump(records, f)
    return str(path)


@pytest.fixture
def merged_df(sample_energy_df, sample_weather_df):
    """Pre-merged energy + weather DataFrame."""
    from voltix.data_loader import merge_energy_weather
    return merge_energy_weather(sample_energy_df, sample_weather_df)
