"""
features.py
-----------
Builds the 4-feature per-oblast table used for clustering and hypothesis tests.

Features
--------
mean_min_day      float   Mean alert-minutes per calendar day (zero-days included).
median_min_day    float   Median alert-minutes over days when the oblast WAS alerted.
pct_days_alerted  float   Percentage of all calendar days with at least one alert.
slope_per_year    float   Linear trend slope in alert-minutes per year (OLS on daily series).
"""

import numpy as np
import pandas as pd
from scipy import stats


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the 4 clustering features per oblast.

    Parameters
    ----------
    daily : DataFrame with columns [date, oblast, alert_minutes]
            as produced by data_loader.build_daily_table()

    Returns
    -------
    DataFrame indexed by oblast with columns:
        mean_min_day, median_min_day, pct_days_alerted, slope_per_year
    """
    all_dates   = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    n_total     = len(all_dates)
    rows        = []

    for oblast, grp in daily.groupby("oblast"):
        grp = grp.set_index("date").sort_index()

        mean_min   = grp["alert_minutes"].sum() / n_total
        median_min = grp["alert_minutes"].median()
        pct_days   = len(grp) / n_total * 100

        # Slope: reindex to full date range so zero-days are included
        full          = grp["alert_minutes"].reindex(all_dates, fill_value=0)
        slope, *_     = stats.linregress(np.arange(n_total), full.values)
        slope_per_yr  = slope * 365

        rows.append({
            "oblast":           oblast,
            "mean_min_day":     round(mean_min, 2),
            "median_min_day":   round(median_min, 2),
            "pct_days_alerted": round(pct_days, 2),
            "slope_per_year":   round(slope_per_yr, 2),
        })

    return pd.DataFrame(rows).set_index("oblast")
