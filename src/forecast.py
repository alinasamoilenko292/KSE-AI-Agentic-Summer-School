"""
forecast.py
-----------
Prophet-based forecasting for the national oblasts-alerted series.

Key modelling decisions (all evidence-based — see notebooks/):
  - Full series used (structural break Cohen's d = 0.12, negligible).
  - yearly_seasonality=False: cross-validation showed it hurts all metrics
    (MAE 4.666→4.451, coverage 84%→91%). Only 4 years of data + war-phase
    disruptions make yearly patterns unreliable.
  - weekly_seasonality=True: Kruskal-Wallis p<0.001, consistent across 1 560 days.
  - Forecast is a statistical baseline, NOT a tactical prediction. Daily MAE ≈ 4.5
    oblasts; use the calibrated uncertainty band, not the point estimate.
"""

import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")


def prepare_prophet_df(series: pd.Series) -> pd.DataFrame:
    """Convert a DatetimeIndex Series to Prophet's required ds/y format."""
    df = series.reset_index()
    df.columns = ["ds", "y"]
    df["ds"] = pd.to_datetime(df["ds"]).dt.tz_localize(None)
    return df


def fit_model(prophet_df: pd.DataFrame):
    """
    Fit the final Prophet model.

    Returns a fitted Prophet instance.
    """
    try:
        from prophet import Prophet
    except ImportError:
        raise ImportError("Install prophet: pip install prophet")

    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=False,   # evidence-based: hurts CV metrics
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10,
        uncertainty_samples=1000,
    )
    model.fit(prophet_df)
    return model


def make_forecast(model, periods: int = 90) -> pd.DataFrame:
    """
    Generate a forecast and clip to valid range [0, 25].

    Returns a DataFrame with columns: ds, yhat, yhat_lower, yhat_upper.
    """
    future   = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)

    for col in ["yhat", "yhat_lower", "yhat_upper"]:
        forecast[col] = forecast[col].clip(0, 25)

    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]


def cross_validate_model(model, initial: str = "365 days",
                          period: str = "90 days",
                          horizon: str = "30 days") -> dict:
    """
    Run Prophet cross-validation and return accuracy metrics.

    Returns
    -------
    dict with keys: mae, rmse, mape, coverage
    """
    from prophet.diagnostics import cross_validation, performance_metrics

    cv  = cross_validation(model, initial=initial, period=period,
                           horizon=horizon, parallel=None)
    pm  = performance_metrics(cv)

    return {
        "mae":      round(float(pm["mae"].mean()), 3),
        "rmse":     round(float(pm["rmse"].mean()), 3),
        "mape":     round(float(pm["mape"].mean() * 100), 2),
        "coverage": round(float(pm["coverage"].mean() * 100), 1),
    }
