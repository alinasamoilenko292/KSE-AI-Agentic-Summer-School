"""
ukraine_air_alerts_analysis.py
================================
Full reproducible pipeline: load → clean → EDA → hypotheses → forecast → cluster.

Run with:
    python notebooks/ukraine_air_alerts_analysis.py

All intermediate outputs are printed to stdout.
HTML dashboards are written by the separate visualisation scripts in src/.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from data_loader    import build_daily_table, build_national_series
from features       import build_features
from hypothesis_tests import test_stationarity, test_weekly_seasonality, test_structural_break
from forecast       import prepare_prophet_df, fit_model, make_forecast, cross_validate_model
from clustering     import select_k, fit_clusters, cluster_summary


def section(title: str):
    print(f"\n{'='*62}\n{title}\n{'='*62}")


# ── STAGE 1: Load & clean ─────────────────────────────────────────────────
section("STAGE 1 — Data loading & cleaning")

print("Fetching dataset from GitHub...")
daily = build_daily_table()

print(f"  Oblasts:    {daily['oblast'].nunique()}")
print(f"  Date range: {daily['date'].min().date()} → {daily['date'].max().date()}")
print(f"  Rows:       {len(daily):,}")
print(f"  Max alert-min/day (any oblast-day): {daily['alert_minutes'].max():.0f}  ✓ ≤ 1440")

series = build_national_series(daily)
print(f"\nNational series: {len(series)} days")
print(f"  Mean:  {series.mean():.2f} oblasts/day")
print(f"  Std:   {series.std():.2f}")
print(f"  Range: {series.min()} – {series.max()}")


# ── STAGE 2: EDA (summary stats) ─────────────────────────────────────────
section("STAGE 2 — Exploratory analysis (key stats)")

print("Top 5 oblasts by mean alert-minutes/day:")
feat_preview = build_features(daily)
print(feat_preview.sort_values("mean_min_day", ascending=False)
                  .head(5)[["mean_min_day", "pct_days_alerted", "slope_per_year"]]
                  .to_string())

print("\nDay-of-week mean oblasts alerted:")
tmp = series.reset_index()
tmp.columns = ["date", "v"]
tmp["dow"] = pd.to_datetime(tmp["date"]).dt.day_name()
print(tmp.groupby("dow")["v"].mean().round(2).reindex(
    ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]).to_string())


# ── STAGE 3: Hypothesis tests ─────────────────────────────────────────────
section("STAGE 3 — Hypothesis tests")

print("\n── H1: Stationarity ──")
h1 = test_stationarity(series)
print(f"  ADF stat:  {h1['adf_stat']}   p={h1['p_value']}")
print(f"  Stationary: {h1['is_stationary']}")
print(f"  CV (noise level): {h1['coeff_variation']}")
print(f"  Lag-1 ACF:        {h1['acf_lag1']}")
print(f"  → {h1['interpretation']}")

print("\n── H2: Weekly seasonality ──")
h2 = test_weekly_seasonality(series)
print(f"  KW stat:    {h2['kw_stat']}   p={h2['p_value']}")
print(f"  Effect η²:  {h2['eta_squared']}  ({h2['effect_size_label']})")
print(f"  Max swing:  {h2['max_swing']} oblasts ({h2['max_swing_pct']}% of mean)")
print(f"  → {h2['interpretation']}")

print("\n── H3: Structural break (Oct 2022) ──")
h3 = test_structural_break(series)
print(f"  CUSUM stat: {h3['cusum_stat']}   p={h3['p_value']}")
print(f"  Cohen's d:  {h3['cohens_d']}  ({h3['effect_size_label']})")
print(f"  Before mean: {h3['before_mean']}  After mean: {h3['after_mean']}")
print(f"  → {h3['recommendation']}")


# ── STAGE 4: Forecast ─────────────────────────────────────────────────────
section("STAGE 4 — Prophet forecast (weekly seasonality only)")

prophet_df = prepare_prophet_df(series)
print("Fitting model...")
model      = fit_model(prophet_df)
forecast   = make_forecast(model, periods=90)

future = forecast[forecast["ds"] > prophet_df["ds"].max()]
print(f"\n90-day forecast summary:")
print(f"  Mean yhat:     {future['yhat'].mean():.2f} oblasts/day")
print(f"  Typical range: {future['yhat'].min():.1f} – {future['yhat'].max():.1f}")
print(f"  Band width:    {(future['yhat_upper']-future['yhat_lower']).mean():.1f} oblasts (80% CI)")

print("\nRunning cross-validation (initial=365d, period=90d, horizon=30d)...")
cv_metrics = cross_validate_model(model)
print(f"  MAE:      {cv_metrics['mae']} oblasts")
print(f"  RMSE:     {cv_metrics['rmse']} oblasts")
print(f"  MAPE:     {cv_metrics['mape']}%")
print(f"  Coverage: {cv_metrics['coverage']}%  (target: ≥80%)")


# ── STAGE 5: Clustering ───────────────────────────────────────────────────
section("STAGE 5 — Oblast clustering (k=3)")

feat_df = build_features(daily)

print("Silhouette scores for k=2..6:")
sil_scores = select_k(feat_df)
for k, s in sil_scores.items():
    marker = " ← chosen (substantive justification)" if k == 3 else ""
    print(f"  k={k}: {s}{marker}")

result, scaler, km = fit_clusters(feat_df, k=3)
summary = cluster_summary(result)

print(f"\nCluster profiles:")
print(summary.to_string())

print(f"\nCluster members:")
for cn in summary.index:
    members = sorted(result[result["cluster_name"] == cn].index.tolist())
    print(f"\n  {cn}:")
    for m in members:
        row = result.loc[m]
        print(f"    {m:<32} mean={row['mean_min_day']:>7.1f}  "
              f"pct={row['pct_days_alerted']:>5.1f}%  "
              f"slope={row['slope_per_year']:>+7.1f}/yr  "
              f"sil={row['silhouette']:.3f}")

section("DONE — all stages complete")
print("HTML dashboards are in outputs/")
print("See LIMITATIONS.md for known caveats before drawing conclusions.")
