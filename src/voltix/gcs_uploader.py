"""Google Cloud Storage upload utilities for energy datasets."""

import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd
import pytz
from gcsfs import GCSFileSystem
from tqdm import tqdm

logger = logging.getLogger(__name__)


def upload_full_dataset_parquet(
    df: pd.DataFrame,
    bucket_path: str,
    credentials: str,
    dataset_name: str,
    force_overwrite: bool = False,
):
    """Upload historical dataset to GCS in daily Parquet files, partitioned by year/month/day."""
    df = df.copy()
    df["Date & Time"] = pd.to_datetime(df["Date & Time"])
    df["type"] = "real"
    df["year"] = df["Date & Time"].dt.year.astype(str)
    df["month"] = df["Date & Time"].dt.strftime("%m")
    df["day"] = df["Date & Time"].dt.strftime("%d")

    fs = GCSFileSystem(token=credentials)
    day_groups = df.groupby(["year", "month", "day"])

    for (year, month, day), df_day in tqdm(day_groups, desc=f"Uploading {dataset_name}", unit="day"):
        folder = f"{bucket_path}/{year}/{month}/{day}"
        filename = f"{folder}/{dataset_name}.parquet"

        if fs.exists(filename) and not force_overwrite:
            continue

        if fs.exists(filename) and force_overwrite:
            fs.rm(filename)

        df_upload = df_day.drop(columns=["year", "month", "day"])
        df_upload.to_parquet(filename, index=False, storage_options={"token": credentials})

    logger.info("Upload complete for %s", dataset_name)


def upload_forecast_parquet(
    df_forecast: pd.DataFrame,
    bucket_path: str,
    credentials: str,
    dataset_name: str = "usage_forecast",
    local_path: str = "forecasts/forecast_48h.csv",
    timezone_str: str = "America/Costa_Rica",
):
    """Upload 48h forecast to GCS partitioned by date. Save local CSV copy."""
    fs = GCSFileSystem(token=credentials)
    tz = pytz.timezone(timezone_str)
    now = datetime.now(tz)

    df = df_forecast.copy()
    if "Date & Time" not in df.columns:
        df = df.reset_index()
        datetime_cols = [col for col in df.columns if pd.api.types.is_datetime64_any_dtype(df[col])]
        if datetime_cols:
            df.rename(columns={datetime_cols[0]: "Date & Time"}, inplace=True)

    df["Date & Time"] = pd.to_datetime(df["Date & Time"], utc=True).dt.tz_convert(tz)
    df = df.dropna(subset=["Date & Time"])
    df["type"] = np.where(df["Date & Time"] < now, "real", "predicted")

    df["year"] = df["Date & Time"].dt.year.astype(str)
    df["month"] = df["Date & Time"].dt.strftime("%m")
    df["day"] = df["Date & Time"].dt.strftime("%d")

    grouped = df.groupby(["year", "month", "day"])
    local_parts = []

    for (year, month, day), df_day in tqdm(grouped, desc="Uploading forecast"):
        folder = f"{bucket_path}/{year}/{month}/{day}"
        filename = f"{folder}/{dataset_name}.parquet"

        if fs.exists(filename):
            df_existing = pd.read_parquet(filename, storage_options={"token": credentials})
            df_existing["Date & Time"] = pd.to_datetime(df_existing["Date & Time"], utc=True).dt.tz_convert(tz)
            df_existing_clean = df_existing[
                ~((df_existing["type"] == "predicted") & df_existing["Date & Time"].isin(df_day["Date & Time"]))
            ]
            df_final = pd.concat([df_existing_clean, df_day], ignore_index=True).sort_values("Date & Time")
        else:
            df_final = df_day.sort_values("Date & Time")

        df_upload = df_final.drop(columns=["year", "month", "day"], errors="ignore")
        df_upload.to_parquet(filename, index=False, storage_options={"token": credentials})
        local_parts.append(df_day.drop(columns=["year", "month", "day"], errors="ignore"))

    if local_parts:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        pd.concat(local_parts, ignore_index=True).to_csv(local_path, index=False)
        logger.info("Local forecast saved: %s", local_path)
