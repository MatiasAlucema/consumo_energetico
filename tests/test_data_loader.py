"""Tests for voltix.data_loader module."""

import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from voltix.data_loader import load_energy_data, load_weather_data, merge_energy_weather


class TestLoadEnergyData:
    def test_loads_csv_correctly(self, sample_energy_csv):
        df = load_energy_data(sample_energy_csv)
        assert isinstance(df, pd.DataFrame)
        assert "Date & Time" in df.columns
        assert "Usage_kW" in df.columns
        assert len(df) == 200

    def test_datetime_parsed(self, sample_energy_csv):
        df = load_energy_data(sample_energy_csv)
        assert pd.api.types.is_datetime64_any_dtype(df["Date & Time"])

    def test_sorted_by_datetime(self, sample_energy_csv):
        df = load_energy_data(sample_energy_csv)
        assert df["Date & Time"].is_monotonic_increasing

    def test_missing_file_raises(self):
        with pytest.raises(Exception):
            load_energy_data("nonexistent_file.csv")


class TestLoadWeatherData:
    def test_loads_json_correctly(self, sample_weather_json):
        df = load_weather_data(sample_weather_json)
        assert isinstance(df, pd.DataFrame)
        assert "Date & Time" in df.columns
        assert "temp" in df.columns
        assert len(df) == 50

    def test_datetime_parsed(self, sample_weather_json):
        df = load_weather_data(sample_weather_json)
        assert pd.api.types.is_datetime64_any_dtype(df["Date & Time"])

    def test_all_weather_columns_present(self, sample_weather_json):
        df = load_weather_data(sample_weather_json)
        expected_cols = ["temp", "feels_like", "pressure", "humidity", "wind_speed", "wind_deg"]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"


class TestMergeEnergyWeather:
    def test_merge_produces_correct_shape(self, sample_energy_df, sample_weather_df):
        df = merge_energy_weather(sample_energy_df, sample_weather_df)
        assert len(df) == len(sample_energy_df)
        assert "temp" in df.columns
        assert "Usage_kW" in df.columns

    def test_merge_preserves_energy_rows(self, sample_energy_df, sample_weather_df):
        df = merge_energy_weather(sample_energy_df, sample_weather_df)
        assert len(df) == len(sample_energy_df)

    def test_merge_no_null_datetime(self, sample_energy_df, sample_weather_df):
        df = merge_energy_weather(sample_energy_df, sample_weather_df)
        assert df["Date & Time"].isna().sum() == 0
