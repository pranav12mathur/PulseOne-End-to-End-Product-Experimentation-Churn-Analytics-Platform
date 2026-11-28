# PulseOne Product & Growth Analytics — Executive Memo

**Prepared by:** Product & Growth Data Analytics  
**Scope:** 18-Month Platform Telemetry (`2025-01` to `2026-06`), 25,000 Users, SQLite Warehouse + Python (`NumPy`, `Pandas`, `Polars`, `SciPy`, `Scikit-Learn`, `XGBoost`, `SHAP`)

---

## 1. Executive Summary & Strategic Recommendations

| Pillar | Key Empirical Finding | Quantified Impact / Action |
| :--- | :--- | :--- |
| **Growth & Funnel** | Latest MRR reached **\$64,055.72** across **2,927** paying users (ARPU **\$21.88**). | Prioritize early-cycle retention (M0 -> M3) where cohort drop-off is steepest. |
| **Acquisition Mix (Simpson's Paradox)** | Overall conversion shifted **+2.65 pp** (`24.22%` -> `26.86%`), *even though* within-channel rate effect was **+3.48 pp** — masked by a **-0.83 pp** channel mix-shift toward lower-intent Paid Social. | Reallocate 20–25% of Paid Social budget (`LTV:CAC = 0.43x`) into Referral/Organic/SEO (`organic_search: 3.35x`). |
| **Experimentation (`exp_smart_onboarding_v2`)** | Treatment lifted 14-day paid conversion by **+3.90 pp** (**+17.0%** relative, `p=0.000038`), with CUPED reducing metric variance by **4.3%**. | **SHIP TO 100% (Stat-Sig Positive Lift, Guardrail Acceptable)**. |
| **Churn & Save ROI** | Fixed-horizon 90-day XGBoost churn model achieved **ROC-AUC 0.8647** (**2.89x** top-decile lift) vs Logistic baseline (0.8415). | Target paid users with `p >= 0.51` for proactive save offers (**\$958.40** projected net ROI on holdout). |

---

## 2. Data Engineering, Quality Audit & Polars Benchmark

Automated ETL validations caught and remediated upstream instrumentation anomalies before loading the SQLite analytics warehouse (`data/pulseone_warehouse.db`):
- **Users Deduplicated:** 100 duplicate user rows removed (`25,100` -> `25,000`).
- **Missing Dimension Imputation:** 374 missing `country` values & 198 blank `acquisition_channel` entries standardized.
- **Telemetry Sanitization:** 657 duplicate sessions removed, 10 invalid negative durations dropped, and 25 bot-like sessions (`>240 mins`) capped.
- **Billing Integrity:** 10 corrupted negative billing records quarantined; referential integrity across all 5 tables **PASSED**.
- **Engine Benchmark (`Sessions x Users` multi-group aggregation):** Pandas `470.44 ms` vs Polars Lazy `58.52 ms` (**8.04x faster**).

---

## 3. Channel Economics & Simpson's Paradox Deep Dive

- **Early Period (`H1 2025`) Overall Conversion:** `24.22%`
- **Recent Period (`Dec 2025 – May 2026`) Overall Conversion:** `26.86%`
- **Net Aggregate Delta:** `+2.65 pp`
  - **Within-Channel Rate Effect (Kitagawa Decomposition):** `+3.48 pp`
  - **Channel Mix-Shift Effect:** `-0.83 pp`

![Channel Unit Economics & Simpson's Paradox](figures/03_channel_unit_economics_simpsons.png)

---

## 4. A/B Experiment Scorecard (`exp_smart_onboarding_v2`)

- **Sample Size & SRM Check:** Control `n=4,127` vs Treatment `n=4,235` | Chi-Square `p=0.2376` (**SRM Passed: True**). Required sample per arm at 80% power (2.5 pp MDE): `4,609`.
- **Primary Metric (14d Paid Conversion):** `22.97%` -> `26.87%` (`+3.90 pp`, 95% CI `[2.05, 5.75] pp`, `p=0.000038`).
- **CUPED Variance Reduction:** `4.3%` variance reduction using pre-experiment engagement (`p_cuped=0.000020`, 95% CI `[2.14, 5.76] pp`).
- **30-Day Revenue per User (RPU):** `\$5.38` -> `\$6.87` (`+\$1.49`, Bootstrap 95% CI `[\$0.99, \$1.99]`, Mann-Whitney `p=0.000001`).
- **Guardrail (Onboarding Latency):** `+26.5 ms` (`420.6 ms` -> `447.1 ms`), well within the `<50 ms` latency budget.

![A/B Experiment & HTE](figures/04_ab_experiment_cuped_hte.png)

---

## 5. Behavioral Segmentation & Fixed-Horizon Churn Modeling

- **K-Means RFM + Telemetry Clustering (`k=4`):** Achieved **Silhouette Score = 0.266**, cleanly separating high-LTV *Power Creators & Teams* from *Dormant & Low-Intent Casuals*.
- **Fixed-Horizon 90-Day Churn Prediction (`n=5,208` mature paid users, base 90d churn `30.86%`):**
  - Logistic Regression Baseline: ROC-AUC `0.8415` | PR-AUC `0.7170`
  - **XGBoost Classifier:** ROC-AUC `0.8647` | PR-AUC `0.7401` | Brier Score `0.1348` | Top-Decile Lift `2.89x`
- **Top SHAP Drivers of 90-Day Churn:**
  1. `unique_features_used` (Mean |SHAP| = `0.7258`, *Protective (Reduces Risk)*)
  2. `error_rate_per_session` (Mean |SHAP| = `0.7162`, *Increases Churn Risk*)
  3. `engagement_velocity` (Mean |SHAP| = `0.3721`, *Protective (Reduces Risk)*)

![SHAP & Retention ROI](figures/06_churn_shap_and_roi.png)
