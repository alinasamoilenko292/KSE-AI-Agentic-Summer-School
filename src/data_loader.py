"""
data_loader.py
--------------
Loads and cleans the Vadimkin ukrainian-air-raid-sirens-dataset.

Key cleaning decisions:
  - Records > 7 days duration are dropped as unclosed system artefacts.
  - Records 24h–7d are kept (real sustained alerts; end-time uncertain — noted in
    LIMITATIONS.md).
  - Every record is split across calendar-day boundaries so alert-minutes land on
    the correct day.
  - Overlapping intervals per (date, oblast) are merged before summing.
  - Each oblast-day is capped at 1 440 min (one full day).
  - Luhanska oblast is excluded: its permanent-alert status (only 2 valid records)
    makes it structurally incomparable to all other oblasts.
"""

import pandas as pd
import numpy as np

DATASET_URL = (
    "https://raw.githubusercontent.com/Vadimkin/"
    "ukrainian-air-raid-sirens-dataset/main/datasets/official_data_en.csv"
)

DROP_THRESHOLD_DAYS = 7   # records longer than this are treated as unclosed
CAP_MINUTES         = 1440  # one calendar day
EXCLUDE_OBLASTS     = {"Luhanska oblast"}


def load_raw(url: str = DATASET_URL) -> pd.DataFrame:
    """Download the CSV and parse timestamps."""
    df = pd.read_csv(url)
    df["started_at"]  = pd.to_datetime(df["started_at"],  utc=True)
    df["finished_at"] = pd.to_datetime(df["finished_at"], utc=True)
    df["duration_min"] = (
        (df["finished_at"] - df["started_at"]).dt.total_seconds() / 60
    )
    return df


def _split_across_midnight(row: pd.Series) -> list[tuple]:
    """Split one alert interval into per-calendar-day segments (UTC)."""
    segments = []
    cur, end = row["started_at"], row["finished_at"]
    while True:
        midnight = (cur + pd.Timedelta(days=1)).normalize()
        if end <= midnight:
            segments.append((cur.date(), cur, end))
            break
        segments.append((cur.date(), cur, midnight))
        cur = midnight
    return segments


def _merge_intervals(group: pd.DataFrame) -> pd.Series:
    """Merge overlapping alert intervals and sum, capped at CAP_MINUTES."""
    intervals = sorted(zip(group["started_at"], group["finished_at"]))
    cur_s, cur_e = intervals[0]
    merged = []
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    minutes = sum((e - s).total_seconds() / 60 for s, e in merged)
    return pd.Series({"alert_minutes": min(minutes, CAP_MINUTES)})


def build_daily_table(url: str = DATASET_URL) -> pd.DataFrame:
    """
    Full pipeline: load → filter → split → merge → aggregate.

    Returns a DataFrame with columns:
        date            datetime64[ns]
        oblast          str
        alert_minutes   float  (0–1440)
    """
    df = load_raw(url)

    # 1. Drop unclosed records (> 7 days)
    good = df[
        (df["duration_min"] <= DROP_THRESHOLD_DAYS * CAP_MINUTES)
        & (~df["oblast"].isin(EXCLUDE_OBLASTS))
    ].copy()

    # 2. Split every record across midnight boundaries
    records = []
    for _, row in good.iterrows():
        for date, s, e in _split_across_midnight(row):
            records.append(
                {"date": date, "oblast": row["oblast"], "started_at": s, "finished_at": e}
            )
    df_split = pd.DataFrame(records)

    # 3. Merge overlapping intervals per (date, oblast)
    daily = (
        df_split.groupby(["date", "oblast"])
        .apply(_merge_intervals, include_groups=False)
        .reset_index()
    )
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


def build_national_series(daily: pd.DataFrame) -> pd.Series:
    """
    Daily count of distinct oblasts with at least one alert.
    Returns a DatetimeIndex Series named 'oblasts_alerted', filled to daily freq.
    """
    series = (
        daily.groupby("date")["oblast"]
        .count()
        .rename("oblasts_alerted")
    )
    series.index = pd.to_datetime(series.index)
    series = series.asfreq("D", fill_value=0)
    return series
