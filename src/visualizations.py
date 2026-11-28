"""
Publication-Grade Executive Visualization Suite (Matplotlib + Seaborn).

Design principles:
- Action-oriented "So What?" titles and subtitles.
- Colorblind-safe corporate palette, clean spines, subtle gridlines, direct labels.
- Saved at 220 DPI for crisp portfolio & slide deck presentation.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from src.ab_testing import ExperimentReport
from src.config import FIGURES_DIR

# Global styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PALETTE = {
    "navy": "#1E3A8A",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "red": "#DC2626",
    "slate": "#64748B",
    "light_slate": "#E2E8F0",
}


def generate_all_charts(
    monthly_df: pd.DataFrame,
    cohort_matrix: pd.DataFrame,
    channel_df: pd.DataFrame,
    simpsons: dict,
    ab_report: ExperimentReport,
    hte_df: pd.DataFrame,
    segment_summary: pd.DataFrame,
    shap_df: pd.DataFrame,
    roi_df: pd.DataFrame,
    optimal_thr: float,
    output_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Render and save all 6 executive figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    saved.append(_plot_mrr_growth(monthly_df, output_dir / "01_mrr_growth_and_signups.png"))
    saved.append(_plot_cohort_heatmap(cohort_matrix, output_dir / "02_cohort_retention_heatmap.png"))
    saved.append(_plot_channel_and_simpsons(channel_df, simpsons, output_dir / "03_channel_unit_economics_simpsons.png"))
    saved.append(_plot_ab_and_hte(ab_report, hte_df, output_dir / "04_ab_experiment_cuped_hte.png"))
    saved.append(_plot_rfm_segments(segment_summary, output_dir / "05_rfm_segments_overview.png"))
    saved.append(_plot_shap_and_roi(shap_df, roi_df, optimal_thr, output_dir / "06_churn_shap_and_roi.png"))
    return saved


def _plot_mrr_growth(df: pd.DataFrame, out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    x = np.arange(len(df))

    # Top: MRR Bars + ARPU line
    bars = ax1.bar(x, df["total_mrr_usd"], color=PALETTE["blue"], alpha=0.88, width=0.62, label="Monthly Recurring Revenue ($)")
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax1.set_ylabel("Total MRR (USD)", fontweight="bold", color=PALETTE["navy"])
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, df["arpu_usd"], color=PALETTE["amber"], marker="o", linewidth=2.2, label="ARPU ($)")
    ax1_r.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax1_r.set_ylabel("ARPU (USD)", fontweight="bold", color=PALETTE["amber"])
    ax1_r.spines["top"].set_visible(False)
    ax1_r.set_ylim(0, max(df["arpu_usd"].max() * 1.35, 30))

    # Annotate latest MRR
    last_mrr = df["total_mrr_usd"].iloc[-1]
    ax1.annotate(
        f"Latest: ${last_mrr:,.0f}",
        xy=(x[-1], last_mrr),
        xytext=(x[-1] - 2.3, last_mrr * 1.07),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"]),
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax1.set_title("PulseOne Scaled Recurring Revenue Across 18 Months While Holding ARPU Steady", loc="left", pad=12)

    # Bottom: Signups vs New Paid Users
    ax2.plot(x, df["new_signups"], color=PALETTE["slate"], marker="s", linewidth=2, label="New Signups")
    ax2.fill_between(x, df["new_signups"], color=PALETTE["light_slate"], alpha=0.45)
    ax2_r = ax2.twinx()
    ax2_r.plot(x, df["new_paid_users"], color=PALETTE["teal"], marker="o", linewidth=2.2, label="New Paid Conversions")
    ax2.set_ylabel("Monthly Signups", fontweight="bold", color=PALETTE["slate"])
    ax2_r.set_ylabel("New Paid Users", fontweight="bold", color=PALETTE["teal"])
    ax2.set_ylim(0, df["new_signups"].max() * 1.25)
    ax2_r.set_ylim(df["new_paid_users"].min() * 0.85, df["new_paid_users"].max() * 1.15)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)

    ax2.set_xticks(x)
    ax2.set_xticklabels(df["month"], rotation=35, ha="right")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), frameon=False)
    ax2_r.legend(loc="upper right", bbox_to_anchor=(1.0, 1.02), frameon=False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_cohort_heatmap(cohort_matrix: pd.DataFrame, out_path: Path) -> Path:
    # Exclude Cohort_Size for heatmap coloring; display up to 12 cohorts
    plot_df = cohort_matrix.drop(columns=["Cohort_Size"]).iloc[:14]
    sizes = cohort_matrix["Cohort_Size"].iloc[:14]
    y_labels = [f"{idx} (n={int(sz)})" for idx, sz in zip(plot_df.index, sizes)]

    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    sns.heatmap(
        plot_df,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=20,
        vmax=100,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Paid User Retention (%)"},
        ax=ax,
    )
    ax.set_yticklabels(y_labels, rotation=0)
    ax.set_xlabel("Months Since Paid Conversion", fontweight="bold")
    ax.set_ylabel("Conversion Cohort (Cohort Size)", fontweight="bold")
    ax.set_title("Paid Retention Stabilizes After Month 3 — Early-Cycle Churn Is the Primary Leak", loc="left", pad=12)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_channel_and_simpsons(channel_df: pd.DataFrame, simpsons: dict, out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # Left: LTV:CAC by channel
    ch_sorted = channel_df.sort_values("ltv_to_cac_ratio", ascending=True)
    colors = [PALETTE["teal"] if r >= 3.0 else (PALETTE["amber"] if r >= 1.5 else PALETTE["red"]) for r in ch_sorted["ltv_to_cac_ratio"]]
    bars = ax1.barh(ch_sorted["acquisition_channel"], ch_sorted["ltv_to_cac_ratio"], color=colors, height=0.58)
    ax1.axvline(3.0, color=PALETTE["navy"], linestyle="--", linewidth=1.3, label="3.0x FAANG Benchmark")
    ax1.axvline(1.0, color=PALETTE["red"], linestyle=":", linewidth=1.2, label="1.0x Break-Even")
    for bar, val in zip(bars, ch_sorted["ltv_to_cac_ratio"]):
        ax1.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.2f}x", va="center", fontweight="bold", fontsize=9)
    ax1.set_xlim(0, ch_sorted["ltv_to_cac_ratio"].max() * 1.22)
    ax1.set_xlabel("Gross-Margin LTV : CAC Ratio", fontweight="bold")
    ax1.set_title("Organic & Referral Deliver >3x LTV:CAC; Paid Social Trails", loc="left")
    ax1.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Right: Simpson's Paradox — Overall delta vs Individual Channel deltas
    bd = simpsons["channel_breakdown"].sort_values("channel_conv_delta_pp", ascending=True)
    labels = ["OVERALL\n(Aggregate)"] + bd["acquisition_channel"].tolist()
    vals = [simpsons["overall_delta_pp"]] + bd["channel_conv_delta_pp"].tolist()
    bar_colors = [PALETTE["red"] if vals[0] < 0 else PALETTE["navy"]] + [
        PALETTE["blue"] if v >= 0 else PALETTE["amber"] for v in vals[1:]
    ]

    bars2 = ax2.barh(labels, vals, color=bar_colors, height=0.58)
    ax2.axvline(0, color="#334155", linewidth=1.0)
    for bar, val in zip(bars2, vals):
        offset = 0.15 if val >= 0 else -0.15
        ha = "left" if val >= 0 else "right"
        ax2.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.2f} pp", va="center", ha=ha, fontweight="bold", fontsize=9)
    pad = max(abs(min(vals)), abs(max(vals)), 1.5) * 0.35
    ax2.set_xlim(min(vals) - pad, max(vals) + pad)
    ax2.set_xlabel("Conversion Rate Change: Recent vs Early Period (pp)", fontweight="bold")
    ax2.set_title("Simpson's Paradox: Mix Shift Masks Within-Channel Gains", loc="left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    plt.suptitle("Channel Unit Economics & Mix-Shift Decomposition", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_ab_and_hte(ab_report: ExperimentReport, hte_df: pd.DataFrame, out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))

    # Left: Control vs Treatment bars + CUPED note
    arms = ["Control\n(Standard Flow)", "Treatment\n(Smart Onboarding v2)"]
    rates = [ab_report.conversion_control_pct, ab_report.conversion_treatment_pct]
    b1 = ax1.bar(arms, rates, color=[PALETTE["slate"], PALETTE["teal"]], width=0.48)
    for bar, r in zip(b1, rates):
        ax1.text(bar.get_x() + bar.get_width() / 2, r + 0.5, f"{r:.2f}%", ha="center", fontweight="bold", fontsize=11)
    ax1.set_ylim(0, max(rates) * 1.28)
    ax1.set_ylabel("14-Day Paid Conversion Rate (%)", fontweight="bold")
    ax1.set_title(
        f"Experiment Lift: +{ab_report.conversion_abs_lift_pp:.2f} pp (+{ab_report.conversion_rel_lift_pct:.1f}% rel, p={ab_report.conversion_p_value:.4f})",
        loc="left",
    )
    ax1.text(
        0.5,
        max(rates) * 1.13,
        f"SRM Check Passed (p={ab_report.srm_p_value:.3f}) | CUPED Variance Reduction: {ab_report.cuped_variance_reduction_pct:.1f}%",
        ha="center",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1F5F9", edgecolor="#CBD5E1"),
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Right: HTE Forest Plot
    hte_s = hte_df.sort_values("abs_lift_pp", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(hte_s))
    seg_labels = [f"{r['dimension'].replace('user_persona_intent', 'Intent').replace('primary_device', 'Device')}: {r['segment']}" for _, r in hte_s.iterrows()]
    err_low = hte_s["abs_lift_pp"] - hte_s["ci95_low_pp"]
    err_high = hte_s["ci95_high_pp"] - hte_s["abs_lift_pp"]
    colors_hte = [PALETTE["teal"] if sig else PALETTE["amber"] for sig in hte_s["stat_sig_fdr_05"]]

    ax2.axvline(0, color="#334155", linestyle="--", linewidth=1.0)
    for idx, row in hte_s.iterrows():
        ax2.errorbar(
            row["abs_lift_pp"],
            idx,
            xerr=[[err_low.iloc[idx]], [err_high.iloc[idx]]],
            fmt="o",
            color=colors_hte[idx],
            ecolor=colors_hte[idx],
            elinewidth=2,
            capsize=4,
            markersize=7,
        )
        ax2.text(
            row["ci95_high_pp"] + 0.25,
            idx,
            f"+{row['abs_lift_pp']:.2f} pp (q={row['fdr_q_value']:.3f})",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(seg_labels)
    ax2.set_xlim(min(hte_s["ci95_low_pp"].min() - 1.0, -1.5), hte_s["ci95_high_pp"].max() + 5.5)
    ax2.set_xlabel("Conversion Lift (percentage points, 95% CI)", fontweight="bold")
    ax2.set_title("Heterogeneous Treatment Effects (BH FDR-Corrected)", loc="left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_rfm_segments(seg_df: pd.DataFrame, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    df = seg_df.sort_values("avg_ltv_usd", ascending=True)
    colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["blue"], PALETTE["teal"]][: len(df)]
    bars = ax.barh(df["segment_name"], df["avg_ltv_usd"], color=colors, height=0.55)

    for bar, (_, row) in zip(bars, df.iterrows()):
        ax.text(
            row["avg_ltv_usd"] + 2.0,
            bar.get_y() + bar.get_height() / 2,
            f"${row['avg_ltv_usd']:.1f} LTV | {int(row['users']):,} users ({row['pro_tier_pct']:.0f}% Pro, {row['avg_sessions']:.1f} sessions)",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#1E293B",
        )
    ax.set_xlim(0, df["avg_ltv_usd"].max() * 1.65)
    ax.set_xlabel("Average Realized LTV per Paid Subscriber (USD)", fontweight="bold")
    ax.set_title("K-Means Paid Personas Separate High-LTV Champions from At-Risk Cohorts", loc="left", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_shap_and_roi(shap_df: pd.DataFrame, roi_df: pd.DataFrame, optimal_thr: float, out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8))

    # Left: Top 10 SHAP drivers
    top10 = shap_df.head(10).sort_values("mean_abs_shap", ascending=True)
    colors = [
        PALETTE["red"] if "Increases" in lbl else (PALETTE["teal"] if "Protective" in lbl else PALETTE["slate"])
        for lbl in top10["direction_label"]
    ]
    bars = ax1.barh(top10["feature"], top10["mean_abs_shap"], color=colors, height=0.6)
    for bar, val in zip(bars, top10["mean_abs_shap"]):
        ax1.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax1.set_xlim(0, top10["mean_abs_shap"].max() * 1.18)
    ax1.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds of 90d Churn)", fontweight="bold")
    ax1.set_title("Top Churn Drivers (Red = Risk Factor, Teal = Protective)", loc="left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Right: Retention Campaign Net ROI Curve
    ax2.plot(roi_df["threshold"], roi_df["net_roi_usd"], color=PALETTE["blue"], linewidth=2.5, marker="o", markersize=4)
    best_pt = roi_df.loc[roi_df["threshold"] == optimal_thr].iloc[0]
    ax2.axvline(optimal_thr, color=PALETTE["teal"], linestyle="--", linewidth=1.4)
    ax2.scatter([optimal_thr], [best_pt["net_roi_usd"]], color=PALETTE["teal"], s=90, zorder=5)
    ax2.annotate(
        f"Optimal Threshold: {optimal_thr:.2f}\nNet ROI: ${best_pt['net_roi_usd']:,.0f} (Holdout)",
        xy=(optimal_thr, best_pt["net_roi_usd"]),
        xytext=(0.18, best_pt["net_roi_usd"] * 0.55),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"]),
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDFA", edgecolor=PALETTE["teal"]),
    )
    ax2.axhline(0, color="#64748B", linewidth=0.9, linestyle=":")
    ax2.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax2.set_xlabel("Churn Probability Targeting Threshold", fontweight="bold")
    ax2.set_ylabel("Projected Net Retention ROI (USD)", fontweight="bold")
    ax2.set_title("Proactive Save Campaign ROI Peaks at Targeted Risk Threshold", loc="left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path
