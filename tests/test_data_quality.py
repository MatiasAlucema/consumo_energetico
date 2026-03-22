"""Tests for voltix.data_quality module."""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from voltix.data_quality import (
    DataQualityReport,
    DataQualityError,
    check_not_empty,
    check_no_duplicates,
    check_nulls,
    check_value_range,
    check_temporal_gaps,
    check_monotonic,
    validate_energy,
    validate_weather,
    validate_merged,
)


class TestCheckNotEmpty:
    def test_empty_df_fails(self):
        result = check_not_empty(pd.DataFrame(), "test")
        assert not result.passed

    def test_nonempty_df_passes(self, sample_energy_df):
        result = check_not_empty(sample_energy_df, "energy")
        assert result.passed


class TestCheckNoDuplicates:
    def test_no_dups_passes(self, sample_energy_df):
        result = check_no_duplicates(sample_energy_df, ["Date & Time"])
        assert result.passed

    def test_with_dups_fails(self, sample_energy_df):
        df = pd.concat([sample_energy_df, sample_energy_df.iloc[:5]])
        result = check_no_duplicates(df, ["Date & Time"])
        assert not result.passed


class TestCheckNulls:
    def test_no_nulls_passes(self, sample_energy_df):
        results = check_nulls(sample_energy_df, critical_cols=["Date & Time", "Usage_kW"])
        assert all(r.passed for r in results)

    def test_with_nulls_fails(self, sample_energy_df):
        df = sample_energy_df.copy()
        df.loc[0, "Usage_kW"] = np.nan
        results = check_nulls(df, critical_cols=["Usage_kW"])
        assert not results[0].passed

    def test_missing_column_fails(self, sample_energy_df):
        results = check_nulls(sample_energy_df, critical_cols=["nonexistent"])
        assert not results[0].passed


class TestCheckValueRange:
    def test_in_range_passes(self):
        df = pd.DataFrame({"val": [1, 2, 3, 4, 5]})
        result = check_value_range(df, "val", 0, 10)
        assert result.passed

    def test_out_of_range_fails(self):
        df = pd.DataFrame({"val": [1, 2, 300]})
        result = check_value_range(df, "val", 0, 10)
        assert not result.passed


class TestCheckTemporalGaps:
    def test_no_gaps_passes(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="15min")
        df = pd.DataFrame({"Date & Time": dates})
        result = check_temporal_gaps(df, "Date & Time", expected_freq_minutes=15)
        assert result.passed

    def test_large_gap_fails(self):
        dates = list(pd.date_range("2024-01-01", periods=50, freq="15min"))
        dates.append(pd.Timestamp("2024-01-10"))  # 9-day gap
        df = pd.DataFrame({"Date & Time": dates})
        result = check_temporal_gaps(df, "Date & Time", expected_freq_minutes=15)
        assert not result.passed


class TestCheckMonotonic:
    def test_sorted_passes(self, sample_energy_df):
        result = check_monotonic(sample_energy_df, "Date & Time")
        assert result.passed

    def test_unsorted_fails(self, sample_energy_df):
        df = sample_energy_df.iloc[::-1].reset_index(drop=True)
        result = check_monotonic(df, "Date & Time")
        assert not result.passed


class TestDomainValidators:
    def test_validate_energy_passes_on_good_data(self, sample_energy_df):
        report = validate_energy(sample_energy_df)
        assert report.passed

    def test_validate_weather_passes_on_good_data(self, sample_weather_df):
        report = validate_weather(sample_weather_df)
        assert report.passed

    def test_validate_merged_passes_on_good_data(self, merged_df):
        report = validate_merged(merged_df)
        assert report.passed


class TestDataQualityReport:
    def test_raise_on_errors(self):
        report = DataQualityReport(dataset_name="test", total_rows=10)
        report.checks.append(check_not_empty(pd.DataFrame(), "test"))
        with pytest.raises(DataQualityError):
            report.raise_on_errors()

    def test_summary_format(self, sample_energy_df):
        report = validate_energy(sample_energy_df)
        summary = report.summary()
        assert "Data Quality" in summary
        assert "energy" in summary
