"""Feature engineering for the benchmark in IMPROVEMENTS.md section 6.

Every feature uses only data available at time t; the target is the congestion label at t+1.
Run directly to print data-quality diagnostics:

    python benchmark/build_features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO_ROOT / "processed_data_2023.csv"


def build_features(csv_path=DEFAULT_DATA):
    """Load the camera data and return one row per observation with every candidate feature."""
    df = pd.read_csv(csv_path, usecols=["timestamp", "camera_id", "vehicle_count"])

    # Singapore wall-clock time: what tune_model.py's pd.to_datetime() yields for "+08:00" timestamps
    df["timestamp"] = (pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
                       .dt.tz_convert("Asia/Singapore").dt.tz_localize(None))
    df = df.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
    df["congestion_label"] = pd.cut(df["vehicle_count"], bins=[-1, 2, 5, np.inf], labels=[0, 1, 2]).astype(int)
    g = df.groupby("camera_id", sort=False)

    df["target"] = g["congestion_label"].shift(-1)  # label at t+1

    # Original feature set: the newest observation it uses is t-1
    for lag in (1, 2, 3):
        df[f"vehicle_count_lag_{lag}"] = g["vehicle_count"].shift(lag)
        df[f"congestion_label_lag_{lag}"] = g["congestion_label"].shift(lag)
    df["vehicle_count_rolling_avg"] = g["vehicle_count"].transform(lambda s: s.shift(1).rolling(3).mean())

    # Rolling level, volatility and momentum, with windows ending at t (inclusive)
    for w in (6, 24):
        df[f"roll_mean_{w}"] = g["vehicle_count"].transform(lambda s, w=w: s.rolling(w, min_periods=2).mean())
        df[f"roll_std_{w}"] = g["vehicle_count"].transform(lambda s, w=w: s.rolling(w, min_periods=2).std())
    df["delta_1"] = df["vehicle_count"] - df["vehicle_count_lag_1"]
    df["dev_from_roll24"] = df["vehicle_count"] - df["roll_mean_24"]

    # Seasonal lags aligned to the target hour (t+1). A time-based lookup, because gaps in the data
    # make row shifts land on the wrong hour.
    df["hour_key"] = df["timestamp"].dt.round("h")
    lookup = (df[["camera_id", "hour_key", "vehicle_count", "congestion_label"]]
              .drop_duplicates(["camera_id", "hour_key"], keep="last"))
    for name, hours_back in (("yesterday", 23), ("last_week", 167)):
        key = pd.DataFrame({"camera_id": df["camera_id"],
                            "hour_key": df["hour_key"] - pd.Timedelta(hours=hours_back)})
        matched = key.merge(lookup, on=["camera_id", "hour_key"], how="left")
        df[f"count_same_hour_{name}"] = matched["vehicle_count"].to_numpy()
        df[f"label_same_hour_{name}"] = matched["congestion_label"].to_numpy()

    # Time features, in local time of t
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["day_of_year"] = ts.dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    df = df.dropna(subset=["target"]).drop(columns="hour_key").reset_index(drop=True)
    df["target"] = df["target"].astype(int)
    return df


def row_shift_misalignment(df, n_rows):
    """Share of rows where a shift of n_rows lands more than 30 minutes away from n_rows hours earlier."""
    gap_hours = (df["timestamp"] - df.groupby("camera_id")["timestamp"].shift(n_rows)).dt.total_seconds() / 3600
    gap_hours = gap_hours.dropna()
    return float(((gap_hours - n_rows).abs() > 0.5).mean())


if __name__ == "__main__":
    features = build_features()
    print(f"{len(features):,} rows, {features.shape[1]} columns")
    for n in (24, 168):
        print(f"shift({n}) lands more than 30 min away from {n} h earlier: "
              f"{row_shift_misalignment(features, n):.1%} of rows")
