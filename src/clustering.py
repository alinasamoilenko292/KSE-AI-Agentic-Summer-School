"""
clustering.py
-------------
K-means clustering of oblasts by behavioural profile.

Design decisions
----------------
- Luhanska oblast is excluded before clustering (permanent alert; only 2 valid
  records; structurally incomparable). Handled upstream in data_loader.py.
- Features are standardised (StandardScaler) before clustering so no single
  feature dominates by scale.
- k=3 is chosen over the silhouette-winner k=2 for substantive reasons:
    k=2 reproduces the known frontline/rear split with no new information.
    k=3 cleanly separates a mid-tier group (mean 242 min/day, 90% days alerted,
    escalating at +82 min/yr) from a western rear group (mean 58 min/day,
    50% days, flat trend) — a distinction with real analytical and operational value.
    Silhouette gap k=2 vs k=3: 0.584 vs 0.523 — acceptable cost for added granularity.
    k=4 isolates Dnipropetrovska alone (singleton cluster); no interpretive gain.

Cluster names (assigned by descending mean_min_day)
----------------------------------------------------
0  Frontline — near-continuous   ~730 min/day  98% days  +289 min/yr
1  Mid-tier — high episodic      ~242 min/day  90% days   +82 min/yr
2  Rear — low episodic            ~58 min/day  50% days    -1 min/yr
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples


CLUSTER_NAMES_BY_RANK = [
    "Frontline — near-continuous",
    "Mid-tier — high episodic",
    "Rear — low episodic",
    "Far rear — minimal",      # available if k>3 is ever used
]

FEATURE_COLS = [
    "mean_min_day",
    "median_min_day",
    "pct_days_alerted",
    "slope_per_year",
]


def select_k(feat_df: pd.DataFrame, k_range: range = range(2, 7),
             random_state: int = 42) -> dict:
    """
    Evaluate k-means for each k in k_range, return silhouette scores.

    Returns
    -------
    dict {k: silhouette_score}
    """
    X = StandardScaler().fit_transform(feat_df[FEATURE_COLS].values)
    scores = {}
    for k in k_range:
        km     = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels = km.fit_predict(X)
        scores[k] = round(silhouette_score(X, labels), 4)
    return scores


def fit_clusters(feat_df: pd.DataFrame, k: int = 3,
                 random_state: int = 42) -> pd.DataFrame:
    """
    Fit k-means with k clusters and annotate feat_df.

    Returns feat_df with added columns:
        cluster        int
        cluster_name   str
        silhouette     float
        (all 4 feature cols preserved)
    Also returns the fitted scaler and KMeans object as a tuple.
    """
    scaler = StandardScaler()
    X      = scaler.fit_transform(feat_df[FEATURE_COLS].values)

    km     = KMeans(n_clusters=k, random_state=random_state, n_init=20)
    labels = km.fit_predict(X)

    result = feat_df.copy()
    result["cluster"]    = labels
    result["silhouette"] = silhouette_samples(X, labels).round(3)

    # Name clusters by descending mean intensity
    rank_order = (
        result.groupby("cluster")["mean_min_day"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    name_map = {c: CLUSTER_NAMES_BY_RANK[i] for i, c in enumerate(rank_order)}
    result["cluster_name"] = result["cluster"].map(name_map)

    return result, scaler, km


def cluster_summary(result: pd.DataFrame) -> pd.DataFrame:
    """Return per-cluster mean feature profiles, sorted by descending intensity."""
    summary = (
        result.groupby("cluster_name")[FEATURE_COLS]
        .mean()
        .round(2)
        .sort_values("mean_min_day", ascending=False)
    )
    summary["n_oblasts"] = result.groupby("cluster_name").size()
    return summary
