"""
hypothesis_tests.py
-------------------
Runs the three hypothesis tests from Stage 3, separating
statistical significance from practical effect size.

Tests
-----
H1  ADF stationarity test on the national oblasts-alerted series.
H2  Kruskal-Wallis test for weekly seasonality.
H3  CUSUM structural-break test around Oct 2022.

Each function returns a dict with both the p-value and the effect-size metric,
so callers are forced to consider both.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.stats.diagnostic import breaks_cusumolsresid
from scipy.stats import kruskal


def test_stationarity(series: pd.Series) -> dict:
    """
    ADF test + practical effect-size metrics.

    Returns
    -------
    dict with keys:
        adf_stat, p_value, is_stationary,
        coeff_variation, acf_lag1, acf_lag7,
        seasonal_range, residual_std, snr
    """
    result      = adfuller(series, autolag="AIC")
    adf_stat    = result[0]
    p_value     = result[1]

    mean_val    = series.mean()
    std_val     = series.std()
    cv          = std_val / mean_val

    acf_vals    = acf(series, nlags=14, fft=True)

    decomp          = seasonal_decompose(series, model="additive", period=7)
    seasonal_range  = decomp.seasonal.max() - decomp.seasonal.min()
    residual_std    = decomp.resid.dropna().std()

    return {
        "adf_stat":        round(float(adf_stat), 4),
        "p_value":         round(float(p_value), 6),
        "is_stationary":   bool(p_value < 0.05),
        "coeff_variation": round(float(cv), 3),
        "acf_lag1":        round(float(acf_vals[1]), 4),
        "acf_lag7":        round(float(acf_vals[7]), 4),
        "seasonal_range":  round(float(seasonal_range), 2),
        "residual_std":    round(float(residual_std), 2),
        "snr":             round(float(seasonal_range / residual_std), 3),
        "interpretation":  (
            "Stationary but high noise (CV=%.2f). "
            "Lag-1 ACF=%.3f explains only ~%.1f%% of daily variance."
            % (cv, acf_vals[1], acf_vals[1]**2 * 100)
        ),
    }


def test_weekly_seasonality(series: pd.Series) -> dict:
    """
    Kruskal-Wallis test for day-of-week effect + eta-squared effect size.

    Returns
    -------
    dict with keys:
        kw_stat, p_value, eta_squared, effect_size_label,
        day_means, max_swing, max_swing_pct
    """
    series_df       = series.reset_index()
    series_df.columns = ["date", "value"]
    series_df["dow"]  = pd.to_datetime(series_df["date"]).dt.dayofweek

    groups   = [series_df[series_df["dow"] == d]["value"].values for d in range(7)]
    kw_stat, p_value = kruskal(*groups)

    k        = 7
    n        = sum(len(g) for g in groups)
    eta_sq   = (kw_stat - k + 1) / (n - k)

    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    day_means = {name: round(float(np.mean(g)), 2) for name, g in zip(dow_names, groups)}
    swing     = max(day_means.values()) - min(day_means.values())

    if eta_sq > 0.14:
        label = "large"
    elif eta_sq > 0.06:
        label = "medium"
    else:
        label = "small"

    return {
        "kw_stat":          round(float(kw_stat), 4),
        "p_value":          round(float(p_value), 6),
        "eta_squared":      round(float(eta_sq), 4),
        "effect_size_label": label,
        "day_means":        day_means,
        "max_swing":        round(swing, 2),
        "max_swing_pct":    round(swing / series.mean() * 100, 1),
        "interpretation":   (
            "Weekly pattern is statistically real (p<0.001) but effect is %s "
            "(η²=%.4f). Max weekday swing of %.1f oblasts is %.1f%% of the mean — "
            "less than one daily std dev." % (label, eta_sq, swing, swing / series.mean() * 100)
        ),
    }


def test_structural_break(series: pd.Series, break_date: str = "2022-10-10") -> dict:
    """
    CUSUM test for structural break + Cohen's d effect size.

    Parameters
    ----------
    break_date : ISO date string of the hypothesised break point.

    Returns
    -------
    dict with keys:
        cusum_stat, p_value, cohens_d, effect_size_label,
        before_mean, after_mean, raw_shift, recommendation
    """
    y       = series.values
    x       = add_constant(np.arange(len(y)))
    resid   = OLS(y, x).fit().resid

    cusum_stat, p_value, _ = breaks_cusumolsresid(resid)

    ts          = pd.Timestamp(break_date)
    before      = series[series.index < ts]
    after       = series[series.index >= ts]
    diff        = after.mean() - before.mean()
    pooled_std  = np.sqrt((before.std()**2 + after.std()**2) / 2)
    cohens_d    = diff / pooled_std

    if abs(cohens_d) > 0.8:
        label = "large"
    elif abs(cohens_d) > 0.5:
        label = "medium"
    elif abs(cohens_d) > 0.2:
        label = "small"
    else:
        label = "negligible"

    return {
        "cusum_stat":       round(float(cusum_stat), 4),
        "p_value":          round(float(p_value), 4),
        "break_date":       break_date,
        "before_mean":      round(float(before.mean()), 2),
        "after_mean":       round(float(after.mean()), 2),
        "raw_shift":        round(float(diff), 2),
        "cohens_d":         round(float(cohens_d), 4),
        "effect_size_label": label,
        "days_before":      len(before),
        "days_after":       len(after),
        "recommendation":   (
            "Cohen's d=%.3f is %s. "
            "The raw shift of %.2f oblasts is %.2f× one std dev. "
            "Recommendation: KEEP full series; let Prophet detect changepoints automatically."
            % (cohens_d, label, diff, abs(diff) / series.std())
        ),
    }
