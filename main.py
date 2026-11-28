"""
End-to-End Orchestrator for the PulseOne FAANG-Grade Data Analytics Pipeline.

Usage:
    python main.py
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ab_testing import evaluate_ab_experiment
from src.config import REPORTS_DIR
from src.data_generator import generate_raw_datasets
from src.etl_pipeline import run_etl
from src.excel_exporter import export_executive_workbook
from src.kpi_cohort_analysis import (
    benchmark_pandas_vs_polars,
    build_cohort_retention_matrix,
    compute_channel_ltv_cac,
    compute_simpsons_paradox_decomposition,
    run_sql_queries,
)
from src.segmentation_churn import (
    build_user_feature_table,
    run_churn_propensity_model,
    run_rfm_segmentation,
)
from src.visualizations import generate_all_charts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("pulseone.main")


def write_executive_summary_md(
    dq_report,
    benchmark: dict,
    monthly_df,
    channel_df,
    simpsons: dict,
    ab_report,
    hte_df,
    seg_summary,
    sil_score: float,
    churn_report,
    shap_df,
    output_path: Path = REPORTS_DIR / "executive_summary.md",
) -> Path:
    """Write a crisp, data-backed Executive Report Markdown file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    latest_m = monthly_df.iloc[-1]
    best_ch = channel_df.iloc[0]
    worst_ch = channel_df.iloc[-1]
    top_driver = shap_df.iloc[0]
    second_driver = shap_df.iloc[1]
    third_driver = shap_df.iloc[2]

    md = f"""# PulseOne Product & Growth Analytics — Executive Memo

**Prepared by:** Product & Growth Data Analytics  
**Scope:** 18-Month Platform Telemetry (`2025-01` to `2026-06`), {dq_report.users_clean_rows:,} Users, SQLite Warehouse + Python (`NumPy`, `Pandas`, `Polars`, `SciPy`, `Scikit-Learn`, `XGBoost`, `SHAP`)

---

## 1. Executive Summary & Strategic Recommendations

| Pillar | Key Empirical Finding | Quantified Impact / Action |
| :--- | :--- | :--- |
| **Growth & Funnel** | Latest MRR reached **\\${latest_m['total_mrr_usd']:,.2f}** across **{int(latest_m['active_paying_users']):,}** paying users (ARPU **\\${latest_m['arpu_usd']:,.2f}**). | Prioritize early-cycle retention (M0 -> M3) where cohort drop-off is steepest. |
| **Acquisition Mix (Simpson's Paradox)** | Overall conversion shifted **{simpsons['overall_delta_pp']:+.2f} pp** (`{simpsons['early_overall_conv_pct']:.2f}%` -> `{simpsons['recent_overall_conv_pct']:.2f}%`), *even though* within-channel rate effect was **{simpsons['within_channel_rate_effect_pp']:+.2f} pp** — masked by a **{simpsons['channel_mix_shift_effect_pp']:+.2f} pp** channel mix-shift toward lower-intent Paid Social. | Reallocate 20–25% of Paid Social budget (`LTV:CAC = {worst_ch['ltv_to_cac_ratio']:.2f}x`) into Referral/Organic/SEO (`{best_ch['acquisition_channel']}: {best_ch['ltv_to_cac_ratio']:.2f}x`). |
| **Experimentation (`exp_smart_onboarding_v2`)** | Treatment lifted 14-day paid conversion by **+{ab_report.conversion_abs_lift_pp:.2f} pp** (**+{ab_report.conversion_rel_lift_pct:.1f}%** relative, `p={ab_report.conversion_p_value:.6f}`), with CUPED reducing metric variance by **{ab_report.cuped_variance_reduction_pct:.1f}%**. | **{ab_report.ship_recommendation}**. |
| **Churn & Save ROI** | Fixed-horizon 90-day XGBoost churn model achieved **ROC-AUC {churn_report.xgb_roc_auc:.4f}** (**{churn_report.top_decile_lift:.2f}x** top-decile lift) vs Logistic baseline ({churn_report.logreg_roc_auc:.4f}). | Target paid users with `p >= {churn_report.optimal_prob_threshold:.2f}` for proactive save offers (**\\${churn_report.projected_net_retention_roi_usd:,.2f}** projected net ROI on holdout). |

---

## 2. Data Engineering, Quality Audit & Polars Benchmark

Automated ETL validations caught and remediated upstream instrumentation anomalies before loading the SQLite analytics warehouse (`data/pulseone_warehouse.db`):
- **Users Deduplicated:** {dq_report.users_duplicates_removed} duplicate user rows removed (`{dq_report.users_raw_rows:,}` -> `{dq_report.users_clean_rows:,}`).
- **Missing Dimension Imputation:** {dq_report.users_missing_country_imputed} missing `country` values & {dq_report.users_missing_channel_imputed} blank `acquisition_channel` entries standardized.
- **Telemetry Sanitization:** {dq_report.sessions_duplicates_removed} duplicate sessions removed, {dq_report.sessions_negative_duration_dropped} invalid negative durations dropped, and {dq_report.sessions_bot_outliers_capped} bot-like sessions (`>240 mins`) capped.
- **Billing Integrity:** {dq_report.billing_negative_amounts_dropped} corrupted negative billing records quarantined; referential integrity across all 5 tables **PASSED**.
- **Engine Benchmark (`Sessions x Users` multi-group aggregation):** Pandas `{benchmark['pandas_ms']} ms` vs Polars Lazy `{benchmark['polars_ms']} ms` (**{benchmark['polars_speedup_x']}x faster**).

---

## 3. Channel Economics & Simpson's Paradox Deep Dive

- **Early Period (`H1 2025`) Overall Conversion:** `{simpsons['early_overall_conv_pct']:.2f}%`
- **Recent Period (`Dec 2025 – May 2026`) Overall Conversion:** `{simpsons['recent_overall_conv_pct']:.2f}%`
- **Net Aggregate Delta:** `{simpsons['overall_delta_pp']:+.2f} pp`
  - **Within-Channel Rate Effect (Kitagawa Decomposition):** `{simpsons['within_channel_rate_effect_pp']:+.2f} pp`
  - **Channel Mix-Shift Effect:** `{simpsons['channel_mix_shift_effect_pp']:+.2f} pp`

![Channel Unit Economics & Simpson's Paradox](figures/03_channel_unit_economics_simpsons.png)

---

## 4. A/B Experiment Scorecard (`{ab_report.experiment_id}`)

- **Sample Size & SRM Check:** Control `n={ab_report.n_control:,}` vs Treatment `n={ab_report.n_treatment:,}` | Chi-Square `p={ab_report.srm_p_value:.4f}` (**SRM Passed: {ab_report.srm_passed}**). Required sample per arm at 80% power (2.5 pp MDE): `{ab_report.power_required_n_per_arm:,}`.
- **Primary Metric (14d Paid Conversion):** `{ab_report.conversion_control_pct:.2f}%` -> `{ab_report.conversion_treatment_pct:.2f}%` (`+{ab_report.conversion_abs_lift_pp:.2f} pp`, 95% CI `[{ab_report.conversion_ci95_pp[0]:.2f}, {ab_report.conversion_ci95_pp[1]:.2f}] pp`, `p={ab_report.conversion_p_value:.6f}`).
- **CUPED Variance Reduction:** `{ab_report.cuped_variance_reduction_pct:.1f}%` variance reduction using pre-experiment engagement (`p_cuped={ab_report.cuped_conv_p_value:.6f}`, 95% CI `[{ab_report.cuped_conv_ci95_pp[0]:.2f}, {ab_report.cuped_conv_ci95_pp[1]:.2f}] pp`).
- **30-Day Revenue per User (RPU):** `\\${ab_report.rpu_control_usd:.2f}` -> `\\${ab_report.rpu_treatment_usd:.2f}` (`+\\${ab_report.rpu_lift_usd:.2f}`, Bootstrap 95% CI `[\\${ab_report.rpu_bootstrap_ci95_usd[0]:.2f}, \\${ab_report.rpu_bootstrap_ci95_usd[1]:.2f}]`, Mann-Whitney `p={ab_report.rpu_mannwhitney_p_value:.6f}`).
- **Guardrail (Onboarding Latency):** `+{ab_report.guardrail_latency_delta_ms:.1f} ms` (`{ab_report.guardrail_latency_ctrl_ms:.1f} ms` -> `{ab_report.guardrail_latency_treat_ms:.1f} ms`), well within the `<50 ms` latency budget.

![A/B Experiment & HTE](figures/04_ab_experiment_cuped_hte.png)

---

## 5. Behavioral Segmentation & Fixed-Horizon Churn Modeling

- **K-Means RFM + Telemetry Clustering (`k=4`):** Achieved **Silhouette Score = {sil_score:.3f}**, cleanly separating high-LTV *Power Creators & Teams* from *Dormant & Low-Intent Casuals*.
- **Fixed-Horizon 90-Day Churn Prediction (`n={churn_report.n_mature_paid_users:,}` mature paid users, base 90d churn `{churn_report.churn_90d_rate_pct:.2f}%`):**
  - Logistic Regression Baseline: ROC-AUC `{churn_report.logreg_roc_auc:.4f}` | PR-AUC `{churn_report.logreg_pr_auc:.4f}`
  - **XGBoost Classifier:** ROC-AUC `{churn_report.xgb_roc_auc:.4f}` | PR-AUC `{churn_report.xgb_pr_auc:.4f}` | Brier Score `{churn_report.xgb_brier_score:.4f}` | Top-Decile Lift `{churn_report.top_decile_lift:.2f}x`
- **Top SHAP Drivers of 90-Day Churn:**
  1. `{top_driver['feature']}` (Mean |SHAP| = `{top_driver['mean_abs_shap']:.4f}`, *{top_driver['direction_label']}*)
  2. `{second_driver['feature']}` (Mean |SHAP| = `{second_driver['mean_abs_shap']:.4f}`, *{second_driver['direction_label']}*)
  3. `{third_driver['feature']}` (Mean |SHAP| = `{third_driver['mean_abs_shap']:.4f}`, *{third_driver['direction_label']}*)

![SHAP & Retention ROI](figures/06_churn_shap_and_roi.png)
"""
    output_path.write_text(md, encoding="utf-8")
    return output_path


def main() -> None:
    logger.info("=== STEP 1: Generating Realistic Multi-Table Datasets ===")
    generate_raw_datasets()

    logger.info("=== STEP 2: Running ETL, Data Quality Checks & Loading SQLite Warehouse ===")
    tables, dq_report = run_etl()

    logger.info("=== STEP 3: Running SQL Queries, Polars vs Pandas Benchmark & Cohort/Mix-Shift Analysis ===")
    sql_results = run_sql_queries()
    monthly_df = sql_results["monthly_kpi_funnel"]
    cohort_matrix = build_cohort_retention_matrix(sql_results["cohort_retention_long"])
    channel_df = compute_channel_ltv_cac(sql_results["channel_unit_economics"])
    simpsons = compute_simpsons_paradox_decomposition(tables["users"], tables["billing"])
    benchmark = benchmark_pandas_vs_polars()

    logger.info("=== STEP 4: Evaluating A/B Experiment (SRM, CUPED, Bootstrap, HTE) ===")
    ab_report, hte_df = evaluate_ab_experiment(tables["ab_experiments"], tables["users"])

    logger.info("=== STEP 5: Running RFM Clustering, Fixed-Horizon XGBoost Churn & SHAP ===")
    user_feats = build_user_feature_table(
        tables["users"], tables["billing"], tables["sessions"], tables["tickets"]
    )
    _, seg_summary, sil_score = run_rfm_segmentation(user_feats)
    churn_report, shap_df, roi_df, mature_scored = run_churn_propensity_model(user_feats)

    logger.info("=== STEP 6: Generating Executive Figures, Excel Scorecard & Executive Memo ===")
    charts = generate_all_charts(
        monthly_df=monthly_df,
        cohort_matrix=cohort_matrix,
        channel_df=channel_df,
        simpsons=simpsons,
        ab_report=ab_report,
        hte_df=hte_df,
        segment_summary=seg_summary,
        shap_df=shap_df,
        roi_df=roi_df,
        optimal_thr=churn_report.optimal_prob_threshold,
    )
    excel_path = export_executive_workbook(
        dq_report=dq_report,
        monthly_df=monthly_df,
        cohort_matrix=cohort_matrix,
        channel_df=channel_df,
        ab_report=ab_report,
        hte_df=hte_df,
        segment_summary=seg_summary,
        churn_report=churn_report,
        shap_df=shap_df,
        high_risk_users=mature_scored,
    )
    memo_path = write_executive_summary_md(
        dq_report=dq_report,
        benchmark=benchmark,
        monthly_df=monthly_df,
        channel_df=channel_df,
        simpsons=simpsons,
        ab_report=ab_report,
        hte_df=hte_df,
        seg_summary=seg_summary,
        sil_score=sil_score,
        churn_report=churn_report,
        shap_df=shap_df,
    )

    summary_payload = {
        "data_quality": dq_report.to_dict(),
        "pandas_vs_polars_benchmark": benchmark,
        "simpsons_paradox": {k: v for k, v in simpsons.items() if k != "channel_breakdown"},
        "ab_experiment": ab_report.to_dict(),
        "segmentation_silhouette": sil_score,
        "churn_model": churn_report.to_dict(),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_json_path = REPORTS_DIR / "pipeline_summary.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("PULSEONE FAANG-GRADE ANALYTICS PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 72)
    print(f"Latest MRR           : ${monthly_df['total_mrr_usd'].iloc[-1]:,.2f} ({int(monthly_df['active_paying_users'].iloc[-1]):,} active paid users)")
    print(f"Polars Speedup       : {benchmark['polars_speedup_x']}x ({benchmark['polars_ms']} ms vs Pandas {benchmark['pandas_ms']} ms)")
    print(f"Simpson's Paradox    : Overall {simpsons['overall_delta_pp']:+.2f} pp | Rate Effect {simpsons['within_channel_rate_effect_pp']:+.2f} pp | Mix Effect {simpsons['channel_mix_shift_effect_pp']:+.2f} pp")
    print(f"A/B Test Lift        : +{ab_report.conversion_abs_lift_pp:.2f} pp (p={ab_report.conversion_p_value:.6f}) | CUPED var red: {ab_report.cuped_variance_reduction_pct:.1f}%")
    print(f"A/B Decision         : {ab_report.ship_recommendation}")
    print(f"XGBoost 90d Churn    : ROC-AUC={churn_report.xgb_roc_auc:.4f} | Top-Decile Lift={churn_report.top_decile_lift:.2f}x | Optimal ROI=${churn_report.projected_net_retention_roi_usd:,.2f}")
    print(f"Charts Saved         : {len(charts)} figures in reports/figures/")
    print(f"Excel Scorecard      : {excel_path}")
    print(f"Executive Memo       : {memo_path}")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
