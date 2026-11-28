# PulseOne: End-to-End Product, Experimentation & Churn Analytics Platform

A **FAANG-caliber Data Analyst / Product Analyst portfolio project** built end-to-end in Python (`NumPy`, `Pandas`, `Polars`, `SciPy`, `Scikit-Learn`, `XGBoost`, `SHAP`, `Matplotlib`, `Seaborn`, `OpenPyXL`) and `SQLite` SQL.

Instead of a single flat CSV notebook, this project models the full analytics lifecycle of **PulseOne**, a B2C subscription & digital marketplace platform (`25,000` users, `18` months of telemetry, billing cycles, support tickets, and A/B experiments).

---

## Key Analytical Capabilities Showcased

1. **Automated ETL, Data Quality Guardrails & Relational Warehouse (`src/etl_pipeline.py`)**
   - Detects and remediates real-world upstream instrumentation bugs: duplicate IDs, null geo/UTM fields, negative billing records, negative session durations, and bot-like session outliers (`>240 mins`).
   - Loads cleaned tables into an indexed **SQLite Analytics Warehouse** (`data/pulseone_warehouse.db`) and logs a structured `data_quality_report.json`.

2. **Production SQL + Pandas vs. Polars Benchmarking (`sql/analytics_queries.sql`, `src/kpi_cohort_analysis.py`)**
   - Multi-CTE & Window Function SQL queries (`LAG`, `RANK`, `SUM() OVER`) for monthly MRR, ARPU, MoM growth, cohort retention (`M0`–`M11`), and channel unit economics (`LTV:CAC`).
   - Benchmarks **Polars Lazy Execution** against **Pandas** on multi-table session aggregations.
   - **Simpson's Paradox & Kitagawa Mix-Shift Decomposition:** Proves how a rising share of lower-intent Paid Social traffic pulls down aggregate conversion even when individual channels improve.

3. **FAANG-Grade A/B Experimentation (`src/ab_testing.py`)**
   - Pre-experiment **Power & MDE** sample size calculation.
   - **Sample Ratio Mismatch (SRM)** Chi-Square diagnostic (`p >= 0.001`).
   - **CUPED** variance reduction using pre-experiment baseline engagement.
   - **Two-proportion Z-test**, **Welch's t-test**, **Mann-Whitney U**, and **Vectorized Bootstrap 95% CIs** for skewed 30-day revenue + **Guardrail Latency Check**.
   - **Heterogeneous Treatment Effects (HTE)** across persona & device segments with **Benjamini-Hochberg FDR** correction.

4. **Customer Segmentation & Fixed-Horizon Churn Modeling (`src/segmentation_churn.py`)**
   - **K-Means RFM + Telemetry Clustering** validated with Silhouette Score.
   - **Leakage-free 90-Day Fixed-Horizon Churn Prediction** (excludes right-censored recent cohorts): compares Logistic Regression baseline vs. **XGBoost** (`ROC-AUC`, `PR-AUC`, `Top-Decile Lift`, `Brier Score`).
   - **SHAP TreeExplainer** driver attribution + **ROI-optimal targeting threshold** for proactive retention offers.

5. **Executive Deliverables (`src/visualizations.py`, `src/excel_exporter.py`)**
   - 6 publication-grade charts in `reports/figures/` with action-oriented titles.
   - Multi-tab styled Excel Scorecard (`reports/PulseOne_Executive_Scorecard.xlsx`).
   - Auto-generated Executive Memo (`reports/executive_summary.md`).

---

## Project Structure

```text
├── main.py                              # End-to-end pipeline orchestrator
├── requirements.txt
├── sql/
│   └── analytics_queries.sql            # CTE & Window-Function SQL warehouse queries
├── src/
│   ├── config.py                        # Paths, simulation & unit economics constants
│   ├── data_generator.py                # Multi-table synthetic telemetry + anomaly injection
│   ├── etl_pipeline.py                  # Data quality checks, remediation & SQLite loader
│   ├── kpi_cohort_analysis.py           # SQL runner, Polars benchmark, Cohort & Simpson's Paradox
│   ├── ab_testing.py                    # SRM, Power, CUPED, Bootstrap, HTE + BH FDR
│   ├── segmentation_churn.py            # K-Means RFM, Fixed-Horizon XGBoost, SHAP & ROI curve
│   ├── visualizations.py                # 6 executive Matplotlib/Seaborn figures
│   └── excel_exporter.py                # Styled OpenPyXL executive workbook
├── tests/
│   └── test_pipeline.py                 # Unit & data-integrity tests
├── data/                                # Generated raw, processed CSVs & SQLite DB
└── reports/                             # Executive memo, JSON metrics, Excel & figures
```

---

## Quickstart

```bash
pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```
