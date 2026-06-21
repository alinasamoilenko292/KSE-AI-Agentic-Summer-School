# Limitations

This document records known constraints, data quality issues, and analytical
boundaries. Read before drawing conclusions or extending the work.

---

## Data quality

### Unclosed alert records
Records between 24 h and 7 days are kept in the dataset because they represent
real sustained alert presence (frontline oblasts routinely stay under alert for
multiple days). Their **end time is uncertain** — the "all clear" signal was
never officially received. This affects `alert_minutes` for those records but
**not alert presence**: the oblast was genuinely alerted on every day the record
spans.

Records longer than 7 days (19 total, concentrated in Dnipropetrovska and
Kharkivska) are dropped as system artefacts — the longest runs to 604 days,
which is physically impossible as a continuous siren activation.

### Luhanska oblast
Luhanska has only 2 valid records after cleaning (median duration 1 440 min
= full day). The oblast has been under effective occupation / continuous alert
since early April 2022 and stopped generating siren data through normal channels.
It is **excluded from all analysis** because its profile cannot be compared to
any other oblast.

### December 2025 methodology shift
From December 2025, Ukraine moved from oblast-level to raion/hromada-level alert
granularity. The dataset captures this correctly, but it means:
- Pre-December 2025 data is primarily at `level=oblast`.
- Post-December 2025 data is primarily at `level=raion` or `level=hromada`.

The pipeline aggregates all levels to the parent `oblast` column (present on
every row), preserving consistency. However, **counting raw alert records before
and after this date is misleading** — use `alert_minutes` rather than row counts
for any temporal comparison.

### Duplicate rows
Some periods contain exact duplicate rows (same oblast, same started_at,
same finished_at). The interval-merge step in `data_loader.py` eliminates these
correctly before summing, but their presence is a reminder that the source data
is not perfectly clean.

---

## Analytical limitations

### Forecasting accuracy ceiling
The national oblasts-alerted series has a coefficient of variation of 0.32 and
lag-1 autocorrelation of 0.19. This means ~95% of daily variance is
**unpredictable from the time series alone**. The Prophet model achieves
MAE ≈ 4.5 oblasts, only marginally better than a naive mean predictor
(MAE ≈ 4.9). The 90% coverage of the 80% uncertainty band is the model's most
reliable output — use the band, not the point estimate.

**The model is a statistical baseline and anomaly-detection tool, not a
tactical prediction system.** It cannot anticipate new offensives, ceasefires,
or changes in Russian targeting strategy.

### Yearly seasonality
With only 4 years of data, and each year containing distinct war phases
(infrastructure campaign, Kharkiv offensive, frontline shifts), there is no
reliable repeating annual cycle. Yearly seasonality was tested and dropped after
cross-validation showed it degraded all accuracy metrics (see `notebooks/`).

### Cluster stability
The k=3 clustering is reproducible (fixed `random_state=42`) but
**not validated on external data**. Cluster membership could shift if the
analysis were re-run after a major military escalation or ceasefire. The cluster
boundaries should be treated as descriptive, not predictive.

### Causal inference
Nothing in this analysis establishes causation. The trend slopes and cluster
profiles describe what happened; they do not explain why, and they do not
support statements like "X caused Y".

---

## Scope boundaries

| In scope | Out of scope |
|---|---|
| National and oblast-level alert patterns | Sub-oblast (raion/hromada) analysis |
| Alert presence and duration | Attack type (drone vs missile vs artillery) |
| Statistical baseline and anomaly detection | Individual attack prediction |
| Behavioural clustering for resource planning | Real-time alert system integration |
| Civilian exposure modelling | Military targeting analysis |

---

## Potential extensions (not implemented)

- **Sub-oblast analysis**: the post-December 2025 raion-level data enables
  city-level exposure profiling. The pipeline handles it — rerun `build_daily_table()`
  without rolling up to oblast.
- **Alert propagation model**: timestamps reveal the spatial sequence of alerts
  within a wave. A propagation velocity model could give downstream oblasts
  5–15 minutes of additional warning.
- **Alert fatigue proxy**: correlate `pct_days_alerted` from clustering with
  external shelter-usage or survey data to model civilian compliance over time.
- **Ceasefire detection**: run the CUSUM test in a rolling window on fresh data
  to detect sustained deescalation quantitatively.
- **Threat-type proxy**: short alert durations may correlate with intercepted
  drones; long durations with cruise missile barrages. Testable against public
  OSINT attack-type databases.
