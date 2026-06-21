# Ukraine Air Raid Alert — Time Series Analysis

A Python time series analysis of air raid alerts in Ukraine (March 2022 – present),
covering data cleaning, exploratory analysis, hypothesis testing, national-level
forecasting, and oblast-level behavioural clustering.

---

## Project structure

```
ukraine-alerts/
├── src/
│   ├── data_loader.py        # Load, clean, split, merge → daily alert table
│   ├── features.py           # 4-feature per-oblast table for clustering
│   ├── hypothesis_tests.py   # H1 stationarity, H2 weekly cycle, H3 struct. break
│   ├── forecast.py           # Prophet model (weekly seasonality only)
│   └── clustering.py         # k-means with silhouette selection
│
├── notebooks/
│   └── ukraine_air_alerts_analysis.py  # End-to-end reproducible pipeline
│
├── outputs/
│   ├── 01_eda.html                  # EDA dashboard (heatmap, national series, DoW×hour)
│   ├── 02_hypothesis_tests.html     # Hypothesis re-examination with effect sizes
│   ├── 03_forecast.html             # Final Prophet forecast (90-day)
│   └── 04_clustering.html           # Oblast clustering dashboard
│
├── docs/
│   └── problem_framing.md           # Real-world defence applications
│
├── data/
│   └── .gitkeep                     # Data is fetched live; not committed to repo
│
├── LIMITATIONS.md                   # Known caveats — read before drawing conclusions
├── requirements.txt
└── README.md
```

---

## Data source

**Vadimkin / ukrainian-air-raid-sirens-dataset**
- GitHub: https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset
- Licence: MIT
- Coverage: 15 March 2022 → present (updated daily)
- Columns used: `oblast`, `started_at`, `finished_at`

Data is fetched directly from the raw GitHub URL at runtime. Nothing is
committed to this repository. If you need a frozen snapshot for reproducibility,
download `official_data_en.csv` and pass the local path to `build_daily_table()`.

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/ukraine-alerts.git
cd ukraine-alerts

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python notebooks/ukraine_air_alerts_analysis.py

# 4. Open any HTML dashboard in your browser
open outputs/01_eda.html
```

---

## Stages

### Stage 1 — Data cleaning
Raw data has several quality issues: unclosed alert records (finished_at never
set), duplicate rows, and a December 2025 methodology shift from oblast-level to
raion/hromada-level granularity. The pipeline:

1. Drops records longer than 7 days (19 total; system artefacts, not real alerts).
2. Keeps 24 h–7 day records (real sustained alerts; end-time uncertain — see
   [LIMITATIONS.md](LIMITATIONS.md)).
3. Splits every record across calendar-day boundaries so minutes land on the
   correct day.
4. Merges overlapping intervals per `(date, oblast)` before summing.
5. Caps each oblast-day at 1 440 minutes.
6. Excludes Luhanska oblast (permanent alert; only 2 valid records).

### Stage 2 — EDA
Three visualisations (see `outputs/01_eda.html`):
- **Oblast × month heatmap**: mean alert-minutes/day — reveals frontline
  escalation and rear stability across 4 years.
- **National breadth series**: oblasts-under-alert per day with 30-day rolling
  average — shows the series oscillates around a stable mean (~17.5).
- **Day-of-week × hour heatmap**: alert-launch timing (UTC) — Thursday/Friday
  18–19 UTC is the peak; 03 UTC is the trough.

### Stage 3 — Hypothesis tests
Three hypotheses tested with **both p-value and effect size** (p-value alone is
inflated by 1 560 days of data):

| Hypothesis | Test | p-value | Effect size | Decision |
|---|---|---|---|---|
| H1: Series is stationary | ADF | <0.001 | CV=0.32 (high noise) | Confirmed, but mostly noise |
| H2: Weekly seasonality | Kruskal-Wallis | <0.001 | η²=0.014 (small) | Real but modest |
| H3: Structural break Oct 2022 | CUSUM | 0.020 | Cohen's d=−0.12 (negligible) | Confirmed but irrelevant |

**Key insight**: the structural break (H3) is statistically real but negligible
in magnitude (0.12 std devs). Training on the full series is correct; the rolling
mean returned to pre-break levels by mid-2023.

### Stage 4 — Forecasting
Prophet with **weekly seasonality only** (yearly seasonality tested and dropped —
it degraded all CV metrics). Full series used.

| Metric | Value |
|---|---|
| MAE | 4.45 oblasts |
| RMSE | 5.08 oblasts |
| MAPE | 28.0% |
| 80% coverage | 91.2% ✓ |
| Naive baseline MAE | 4.89 oblasts |

The model beats naive by ~9%. The calibrated uncertainty band is the most
valuable output. See [LIMITATIONS.md](LIMITATIONS.md) for why day-level
prediction accuracy is inherently bounded.

### Stage 5 — Clustering
K-means on 4 features (mean alert-min/day, median alert-min/day, % days alerted,
trend slope), with StandardScaler normalisation.

k=3 chosen over the silhouette-winner k=2 (0.584 vs 0.523) because k=2 only
reproduces the known frontline/rear split. k=3 reveals a meaningful mid-tier group:

| Cluster | Oblasts | Mean min/day | % days alerted | Slope |
|---|---|---|---|---|
| Frontline — near-continuous | 4 | 732 | 98% | +289 min/yr |
| Mid-tier — high episodic | 9 | 242 | 90% | +82 min/yr |
| Rear — low episodic | 11 | 58 | 50% | −1 min/yr |

**Frontline cluster**: Dnipropetrovska, Donetska, Kharkivska, Sumska — all
escalating steeply, all alerted on virtually every day.

**Mid-tier cluster**: Zaporizka, Chernihivska, Poltavska, Mykolaivska,
Khersonska, Kirovohradska, Kyivska, Cherkaska, Odeska — buffer oblasts within
strike range, still escalating but at a slower rate.

**Rear cluster**: 11 oblasts including all of western Ukraine, Kyiv City, and
Vinnytska — low exposure, flat trend.

---

## Real-world applications

See [`docs/problem_framing.md`](docs/problem_framing.md) for a detailed
discussion of five defensible use cases:

1. **Anomaly detection** — deviation from the calibrated baseline signals
   coordinated mass attacks or unusual suppression of alert activity.
2. **Resource allocation** — cluster profiles justify differentiated civil
   defence resourcing rather than uniform per-capita distribution.
3. **Population fatigue modelling** — `pct_days_alerted` is the exposure input
   for alert-compliance models when combined with shelter-usage data.
4. **Planning calendar** — the forecast's weekly rhythm and stable mean support
   maintenance scheduling and logistics planning at appropriate horizons.
5. **Ceasefire / deescalation detection** — rolling CUSUM on fresh data
   quantitatively detects sustained deescalation from open data alone.

---

## Requirements

```
pandas>=2.0
numpy>=1.24
scipy>=1.10
statsmodels>=0.14
scikit-learn>=1.3
prophet>=1.1
```

Install: `pip install -r requirements.txt`

Prophet requires a C++ compiler. On Ubuntu: `apt install build-essential`.
On macOS: `xcode-select --install`.

---

## Reproducibility

The dataset is fetched live from GitHub and updates daily. Results will
therefore differ slightly if re-run on a later date. To reproduce exact results:

1. Download `official_data_en.csv` from the Vadimkin repo at a specific commit.
2. Pass the local file path as the `url` argument to `build_daily_table()`.

All random operations use `random_state=42`.

---

## Licence

MIT. Data licence: MIT (Vadimkin/ukrainian-air-raid-sirens-dataset).

Attribution: Vadimkin et al., *Ukrainian Air Raid Sirens Dataset*,
https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset
