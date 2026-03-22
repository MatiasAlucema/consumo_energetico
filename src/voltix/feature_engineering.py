"""Feature engineering for energy consumption prediction."""

import logging
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LAG_STEPS = [1, 4, 12, 96, 192, 672]  # 15m, 1h, 3h, 1d, 2d, 1w
ROLLING_WINDOWS = [4, 12, 96, 192, 672]


def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, float, float]:
    """Add temporal, lag, rolling, cyclic, and night indicator features.

    Returns the enriched DataFrame plus usage_min and usage_max for denormalization.
    """
    logger.info("Engineering features on %d rows", len(df))
    df = df.copy()

    # Time-based features
    df["hour"] = df["Date & Time"].dt.hour
    df["minute"] = df["Date & Time"].dt.minute
    df["dayofweek"] = df["Date & Time"].dt.dayofweek
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)

    # Cyclical time encodings
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # Night indicator
    df["is_night"] = df["hour"].apply(lambda h: 1 if h < 6 or h >= 22 else 0)

    # Lag features
    for lag in LAG_STEPS:
        df[f"lag_{lag}"] = df["Usage_kW"].shift(lag)

    # Rolling statistics
    for window in ROLLING_WINDOWS:
        df[f"rolling_mean_{window}"] = df["Usage_kW"].shift(1).rolling(window).mean()
        df[f"rolling_std_{window}"] = df["Usage_kW"].shift(1).rolling(window).std()

    # Normalize target
    usage_min = df["Usage_kW"].min()
    usage_max = df["Usage_kW"].max()
    df["Usage_kW_norm"] = (df["Usage_kW"] - usage_min) / (usage_max - usage_min)

    logger.info("Features engineered. Shape: %s", df.shape)
    return df, usage_min, usage_max


def preprocess_for_training(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Remove NaN rows from lags/rolling and return X, y, df_clean."""
    df_clean = df.dropna().copy()

    target_col = "Usage_kW_norm"
    ignore_cols = ["Date & Time", "Usage_kW", target_col]
    feature_cols = [col for col in df_clean.columns if col not in ignore_cols]

    X = df_clean[feature_cols]
    y = df_clean[target_col]

    logger.info("Preprocessing complete. Clean shape: %s, Features: %d", df_clean.shape, len(feature_cols))
    return X, y, df_clean


def split_by_date(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    """Filter DataFrame between two datetime strings [start_date, end_date)."""
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    return df[(df["Date & Time"] >= start) & (df["Date & Time"] < end)].copy()


def split_train_test(df_clean: pd.DataFrame, train_range: tuple, test_range: tuple):
    """Split dataset by custom train and test date ranges.

    Returns X_train, y_train, X_test, y_test, df_train, df_test.
    """
    df_train = split_by_date(df_clean, *train_range)
    df_test = split_by_date(df_clean, *test_range)

    drop_cols = ["Date & Time", "Usage_kW", "Usage_kW_norm"]
    X_train = df_train.drop(columns=drop_cols)
    y_train = df_train["Usage_kW_norm"]
    X_test = df_test.drop(columns=drop_cols)
    y_test = df_test["Usage_kW_norm"]

    logger.info(
        "Train/test split — Train: %s (%s to %s), Test: %s (%s to %s)",
        X_train.shape,
        df_train["Date & Time"].min(),
        df_train["Date & Time"].max(),
        X_test.shape,
        df_test["Date & Time"].min(),
        df_test["Date & Time"].max(),
    )
    return X_train, y_train, X_test, y_test, df_train, df_test
