"""Tests for voltix.feature_engineering module."""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from voltix.feature_engineering import engineer_features, preprocess_for_training, split_by_date


class TestEngineerFeatures:
    def test_adds_temporal_columns(self, merged_df):
        df, _, _ = engineer_features(merged_df)
        for col in ["hour", "minute", "dayofweek", "is_weekend", "hour_sin", "hour_cos", "is_night"]:
            assert col in df.columns, f"Missing temporal column: {col}"

    def test_adds_lag_columns(self, merged_df):
        df, _, _ = engineer_features(merged_df)
        from voltix.feature_engineering import LAG_STEPS
        for lag in LAG_STEPS:
            assert f"lag_{lag}" in df.columns, f"Missing lag_{lag}"

    def test_adds_rolling_columns(self, merged_df):
        df, _, _ = engineer_features(merged_df)
        from voltix.feature_engineering import ROLLING_WINDOWS
        for w in ROLLING_WINDOWS:
            assert f"rolling_mean_{w}" in df.columns
            assert f"rolling_std_{w}" in df.columns

    def test_normalized_target_in_range(self, merged_df):
        df, _, _ = engineer_features(merged_df)
        norm = df["Usage_kW_norm"].dropna()
        assert norm.min() >= 0.0
        assert norm.max() <= 1.0

    def test_returns_usage_minmax(self, merged_df):
        _, usage_min, usage_max = engineer_features(merged_df)
        assert usage_min < usage_max
        assert isinstance(usage_min, (int, float, np.floating))

    def test_is_weekend_binary(self, merged_df):
        df, _, _ = engineer_features(merged_df)
        assert set(df["is_weekend"].unique()).issubset({0, 1})

    def test_cyclic_encoding_range(self, merged_df):
        df, _, _ = engineer_features(merged_df)
        assert df["hour_sin"].between(-1, 1).all()
        assert df["hour_cos"].between(-1, 1).all()


class TestPreprocessForTraining:
    def test_removes_nans(self, merged_df):
        df_feat, _, _ = engineer_features(merged_df)
        X, y, df_clean = preprocess_for_training(df_feat)
        assert X.isna().sum().sum() == 0
        assert y.isna().sum() == 0

    def test_excludes_target_from_features(self, merged_df):
        df_feat, _, _ = engineer_features(merged_df)
        X, y, _ = preprocess_for_training(df_feat)
        assert "Usage_kW" not in X.columns
        assert "Usage_kW_norm" not in X.columns
        assert "Date & Time" not in X.columns

    def test_x_y_same_length(self, merged_df):
        df_feat, _, _ = engineer_features(merged_df)
        X, y, _ = preprocess_for_training(df_feat)
        assert len(X) == len(y)


class TestSplitByDate:
    def test_filters_correctly(self, merged_df):
        start = merged_df["Date & Time"].min().strftime("%Y-%m-%d")
        mid = (merged_df["Date & Time"].min() + pd.Timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
        subset = split_by_date(merged_df, start, mid)
        assert len(subset) > 0
        assert len(subset) < len(merged_df)

    def test_empty_range_returns_empty(self, merged_df):
        subset = split_by_date(merged_df, "2099-01-01", "2099-12-31")
        assert len(subset) == 0
