# Real-World Problem Framing

This document describes defensible applications of the analysis to real-world
defence and civil protection problems. Each application is scoped to what the
model can and cannot support.

---

## What the model can and cannot do

**Reliable outputs:**
- Statistical baseline for any oblast on any weekday (±5 oblasts MAE)
- Which oblasts are escalating vs stable, with quantified slopes
- Whether any given day's alert count is anomalous relative to history
- Calibrated uncertainty band (84→91% coverage after dropping yearly seasonality)

**Not supported:**
- Predicting specific attacks (95% of daily variance is military-strategic noise)
- Anticipating new offensives or ceasefires
- Distinguishing false alarms from genuine threats at the individual event level

---

## Application 1 — Anomaly detection (strongest use case)

**Problem**: Identifying coordinated mass attacks or unusual suppression of alert
activity in near-real time, without requiring classified intelligence.

**How**: The forecast model produces a daily expected range per oblast. Days where
the actual national count falls far outside the 80% band are statistical anomalies:
- **Far above band**: coordinated mass attack wave (e.g., if model expects 15–20
  oblasts and 24 are alerted, that's not noise — it's a structural event).
- **Far below band**: unusual suppression of alert activity — potentially
  equipment failure, communication disruption, or changed threat pattern.

**Tractability**: Does not require predicting the future. Requires only a fresh
data feed and a running Prophet model — both achievable with the existing pipeline.

**Limitation**: Cannot distinguish between "mass attack" and "false alarm
propagation" without additional data.

---

## Application 2 — Civil defence resource allocation

**Problem**: Civil defence resources (siren maintenance, shelter capacity,
emergency personnel, psychological support) are typically allocated by
administrative unit or population, not by actual alert burden.

**How**: The three clusters provide a data-driven tiering:

| Cluster | Alert burden | Resource implication |
|---|---|---|
| Frontline (4 oblasts) | 732 min/day, 98% days, escalating | Continuous staffing, pre-positioned reserves |
| Mid-tier (9 oblasts) | 242 min/day, 90% days, rising | Elevated readiness, capacity planning |
| Rear (11 oblasts) | 58 min/day, 50% days, flat | Standard provision |

The slope feature adds a forward-looking dimension: oblasts with +250 min/year
escalation need resource pre-positioning now, not after the situation peaks.

**Limitation**: Cluster boundaries are descriptive, not predictive. A major
offensive could move an oblast between clusters within weeks.

---

## Application 3 — Population fatigue modelling

**Problem**: Alert fatigue — people ignoring sirens — degrades the protective
value of the alert system. It is a known documented problem in Ukraine after
4 years of near-continuous alerts in some oblasts.

**How**: The `pct_days_alerted` feature from clustering is a proxy for cumulative
psychological exposure. Oblasts in the frontline cluster have been alerted on
98% of days for 4 years — far beyond anything modelled in peacetime civil
defence literature. This exposure profile is the input side of a fatigue model.

**Extension**: Correlate our exposure profiles with compliance metrics from
external sources (shelter usage logs, survey data, mobile movement patterns
during alerts). Even without external data, the exposure tiers provide a
principled basis for targeting fatigue-mitigation interventions.

**Limitation**: The model cannot measure fatigue directly — only exposure.
External data is required to close the loop.

---

## Application 4 — Planning calendar

**Problem**: Maintenance, logistics, and staffing decisions for civil and
military infrastructure need to account for likely alert intensity, even if
exact timing is unknown.

**How**: The forecast's stable weekly rhythm (Sunday trough, Thursday/Friday peak)
and flat trend (~17.5 oblasts/day expected through September 2026) are reliable
enough for:
- Scheduling critical infrastructure maintenance during statistically quieter
  periods (Sunday, western oblasts).
- Planning civilian logistics (evacuations, supply convoys) around periods where
  the alert probability in target oblasts is historically lower.
- Medical and psychological support staffing in high-exposure oblasts, where
  sustained demand is predictable even if individual days aren't.

**Appropriate horizon**: planning decisions where ±5 oblasts of error is
acceptable. Not for decisions requiring day-level precision.

---

## Application 5 — Ceasefire / deescalation detection

**Problem**: Official reporting of ceasefire compliance may be slow or
politically complicated. An open-data quantitative definition is valuable.

**How**: If a ceasefire or significant deescalation occurs, the national
oblasts-alerted series would show a sustained anomaly below the baseline.
The CUSUM test (already implemented in `src/hypothesis_tests.py`) is the right
tool: run it in a rolling 30-day window on fresh data. A significant CUSUM
result below the current baseline — sustained for >2 weeks — is a quantitative
signal of genuine deescalation.

**Advantage**: Works from open public data alone, with no dependence on
official statements. Results available within days of a genuine change.

**Limitation**: Cannot distinguish ceasefire from temporary operational pause,
bad weather grounding aircraft, or data collection failures. Requires
corroboration from other sources.

---

## Potential extensions not implemented

### Alert propagation (highest impact)
Missile alerts propagate spatially: eastern oblasts alert first, then central,
then western, as a missile travels its trajectory. The `started_at` timestamps
we never used for spatial analysis contain this propagation signal. A model of
alert propagation velocity and direction could give downstream oblasts 5–15
minutes of additional warning once an upstream alert fires.

Technically tractable with our data. Would require:
1. Building a time-lagged cross-correlation matrix between oblast alert series.
2. Fitting a propagation velocity model.
3. Running it on a live data feed.

### Alert duration as threat-type proxy
Short alerts (<10 min) may correlate with drone threats intercepted quickly.
Long alerts (>4 h) may correlate with sustained missile barrages or cruise
missile routes.

Testable: cross-reference our duration distributions against public OSINT
databases of attack types (drones vs ballistic vs cruise) by date and oblast.

### Sub-oblast analysis
The December 2025 shift to raion/hromada granularity enables city-level
exposure profiling. The pipeline handles this data — rerun `build_daily_table()`
without rolling up to oblast level.

---

## What this analysis should never be used for

- **Predicting specific attacks**: the model has 28% MAPE and is dominated by
  military-strategic noise. Tactical decisions must not be based on it.
- **Presenting as an attack prediction system**: this would be epistemically
  dishonest and potentially dangerous if acted upon.
- **Assessing individual threat levels**: the model operates at oblast-day
  granularity. It says nothing about any specific location or time within a day.
