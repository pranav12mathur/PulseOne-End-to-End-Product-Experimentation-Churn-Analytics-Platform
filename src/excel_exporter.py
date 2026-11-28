"""
Automated Executive Excel Scorecard Exporter (OpenPyXL).

Produces a board-ready workbook (`reports/PulseOne_Executive_Scorecard.xlsx`) with:
- Executive KPI & Experiment Summary
- Monthly Funnel & MRR Table
- Cohort Retention Matrix (conditional-style header formatting)
- Channel Unit Economics (LTV:CAC)
- A/B Experiment & HTE Breakdown
- Top Churn Drivers (SHAP) & High-Risk Paid User Action List
"""
from __future__ import annotations

from pathlib import Path
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

from src.ab_testing import ExperimentReport
from src.config import REPORTS_DIR
from src.etl_pipeline import DataQualityReport
from src.segmentation_churn import ChurnModelReport

HEADER_FILL = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
SUBHEADER_FILL = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10.5)
BOLD_FONT = Font(bold=True, size=10.5)


def export_executive_workbook(
    dq_report: DataQualityReport,
    monthly_df: pd.DataFrame,
    cohort_matrix: pd.DataFrame,
    channel_df: pd.DataFrame,
    ab_report: ExperimentReport,
    hte_df: pd.DataFrame,
    segment_summary: pd.DataFrame,
    churn_report: ChurnModelReport,
    shap_df: pd.DataFrame,
    high_risk_users: pd.DataFrame,
    output_path: Path = REPORTS_DIR / "PulseOne_Executive_Scorecard.xlsx",
) -> Path:
    """Create formatted multi-sheet Excel executive report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    # 1. Executive Summary Sheet
    ws_sum = wb.create_sheet("Executive_Summary")
    summary_rows = [
        ("PulseOne Product & Growth Analytics — Executive Scorecard", ""),
        ("Metric Category / KPI", "Observed Value"),
        ("Total Clean Users Analyzed", f"{dq_report.users_clean_rows:,}"),
        ("Latest Monthly Recurring Revenue (MRR)", f"${monthly_df['total_mrr_usd'].iloc[-1]:,.2f}"),
        ("Latest Active Paying Users", f"{int(monthly_df['active_paying_users'].iloc[-1]):,}"),
        ("Latest ARPU", f"${monthly_df['arpu_usd'].iloc[-1]:,.2f}"),
        ("A/B Test: 14d Conversion Control -> Treatment", f"{ab_report.conversion_control_pct:.2f}% -> {ab_report.conversion_treatment_pct:.2f}% (+{ab_report.conversion_abs_lift_pp:.2f} pp)"),
        ("A/B Test: CUPED Variance Reduction & p-value", f"{ab_report.cuped_variance_reduction_pct:.1f}% var red | p={ab_report.cuped_conv_p_value:.6f}"),
        ("A/B Test: Ship Decision", ab_report.ship_recommendation),
        ("90-Day Churn Model (XGBoost ROC-AUC / PR-AUC)", f"{churn_report.xgb_roc_auc:.4f} / {churn_report.xgb_pr_auc:.4f}"),
        ("Top-Decile Churn Capture Lift", f"{churn_report.top_decile_lift:.2f}x baseline"),
        ("Optimal Save Campaign Threshold & Holdout Net ROI", f"p >= {churn_report.optimal_prob_threshold:.2f} | ${churn_report.projected_net_retention_roi_usd:,.2f}"),
        ("Data Quality: Duplicates Removed (Users / Sessions)", f"{dq_report.users_duplicates_removed} / {dq_report.sessions_duplicates_removed}"),
        ("Data Quality: Referential Integrity", "PASSED" if dq_report.referential_integrity_passed else "FAILED"),
    ]
    for r_idx, row in enumerate(summary_rows, start=1):
        ws_sum.append(list(row))
        if r_idx == 1:
            ws_sum.cell(r_idx, 1).font = Font(bold=True, size=13, color="1E3A8A")
        elif r_idx == 2:
            for c_idx in (1, 2):
                cell = ws_sum.cell(r_idx, c_idx)
                cell.fill = HEADER_FILL
                cell.font = HEADER_FONT
        else:
            ws_sum.cell(r_idx, 1).font = BOLD_FONT
    _autofit_columns(ws_sum)

    # 2. DataFrame Sheets
    _write_df_sheet(wb, "Monthly_KPIs", monthly_df)
    _write_df_sheet(wb, "Cohort_Retention", cohort_matrix.reset_index())
    _write_df_sheet(wb, "Channel_Economics", channel_df)
    _write_df_sheet(wb, "AB_Experiment_HTE", hte_df)
    _write_df_sheet(wb, "Behavioral_Segments", segment_summary)
    _write_df_sheet(wb, "Churn_Drivers_SHAP", shap_df)
    _write_df_sheet(
        wb,
        "High_Risk_Users_Top500",
        high_risk_users.sort_values("churn_risk_prob", ascending=False).head(500),
    )

    wb.save(output_path)
    return output_path


def _write_df_sheet(wb: openpyxl.Workbook, title: str, df: pd.DataFrame) -> None:
    ws = wb.create_sheet(title)
    ws.freeze_panes = "A2"
    headers = list(df.columns)
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(1, col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for row in df.itertuples(index=False, name=None):
        clean_row = [None if pd.isna(v) else v for v in row]
        ws.append(clean_row)

    _autofit_columns(ws)


def _autofit_columns(ws) -> None:
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val_str = str(cell.value) if cell.value is not None else ""
            max_len = max(max_len, len(val_str))
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 48)
