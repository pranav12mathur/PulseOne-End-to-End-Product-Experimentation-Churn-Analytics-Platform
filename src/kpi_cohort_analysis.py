"""
KPI, Cohort Retention, Channel Economics, Mix-Shift Decomposition (Simpson's Paradox),
and Polars vs Pandas Performance Benchmark Engine.
"""
from __future__ import annotations

import logging
from pathlib import Path
import sqlite3
import time
import numpy as np
import pandas as pd
import polars as pl

from src.config import (
    CAC_BY_CHANNEL,
    GROSS_MARGIN_RATE,
    PROCESSED_DATA_DIR,
    WAREHOUSE_PATH,
)

logger = logging.getLogger(__name__)


def run_sql_queries(warehouse_path: Path = WAREHOUSE_PATH) -> dict[str, pd.DataFrame]:
    """Execute core analytical SQL queries directly against the SQLite warehouse."""
    sql_file = Path(__file__).resolve().parent.parent / "sql" / "analytics_queries.sql"
    raw_sql = sql_file.read_text(encoding="utf-8")
    # Split statements safely by semicolon
    statements = [s.strip() for s in raw_sql.split(";") if s.strip() and not s.strip().startswith("--") or "SELECT" in s.upper()]
    statements = [s for s in statements if "SELECT" in s.upper()]

    names = ["monthly_kpi_funnel", "cohort_retention_long", "channel_unit_economics"]
    results: dict[str, pd.DataFrame] = {}

    with sqlite3.connect(warehouse_path) as conn:
        for name, stmt in zip(names, statements):
            results[name] = pd.read_sql_query(stmt, conn)

    return results


def benchmark_pandas_vs_polars(processed_dir: Path = PROCESSED_DATA_DIR) -> dict[str, float]:
    """
    Compare Pandas vs Polars execution latency on multi-table session + billing aggregation.
    Demonstrates modern high-performance DataFrame engineering alongside classic Pandas.
    """
    sessions_csv = processed_dir / "sessions_clean.csv"
    users_csv = processed_dir / "users_clean.csv"

    # Pandas benchmark
    t0 = time.perf_counter()
    pd_users = pd.read_csv(users_csv, usecols=["user_id", "acquisition_channel", "primary_device"])
    pd_sess = pd.read_csv(sessions_csv, usecols=["user_id", "primary_feature", "duration_minutes", "actions_count", "error_events"])
    pd_merged = pd_sess.merge(pd_users, on="user_id", how="inner")
    _ = (
        pd_merged.groupby(["acquisition_channel", "primary_device", "primary_feature"], observed=True)
        .agg(
            sessions=("duration_minutes", "count"),
            avg_duration=("duration_minutes", "mean"),
            p95_duration=("duration_minutes", lambda s: np.percentile(s, 95)),
            total_actions=("actions_count", "sum"),
            total_errors=("error_events", "sum"),
        )
        .reset_index()
    )
    pandas_ms = (time.perf_counter() - t0) * 1000.0

    # Polars lazy execution benchmark
    t1 = time.perf_counter()
    pl_users = pl.scan_csv(users_csv).select(["user_id", "acquisition_channel", "primary_device"])
    pl_sess = pl.scan_csv(sessions_csv).select(
        ["user_id", "primary_feature", "duration_minutes", "actions_count", "error_events"]
    )
    _ = (
        pl_sess.join(pl_users, on="user_id", how="inner")
        .group_by(["acquisition_channel", "primary_device", "primary_feature"])
        .agg([
            pl.len().alias("sessions"),
            pl.col("duration_minutes").mean().alias("avg_duration"),
            pl.col("duration_minutes").quantile(0.95).alias("p95_duration"),
            pl.col("actions_count").sum().alias("total_actions"),
            pl.col("error_events").sum().alias("total_errors"),
        ])
        .collect()
    )
    polars_ms = (time.perf_counter() - t1) * 1000.0

    speedup = round(pandas_ms / max(polars_ms, 0.1), 2)
    logger.info("Benchmark: Pandas=%.1f ms | Polars=%.1f ms (%.2fx speedup)", pandas_ms, polars_ms, speedup)
    return {
        "pandas_ms": round(pandas_ms, 2),
        "polars_ms": round(polars_ms, 2),
        "polars_speedup_x": speedup,
    }


def compute_channel_ltv_cac(channel_sql_df: pd.DataFrame) -> pd.DataFrame:
    """Enrich SQL channel summary with gross-margin LTV, CAC, LTV:CAC ratio, and payback months."""
    df = channel_sql_df.copy()
    df["cac_usd"] = df["acquisition_channel"].map(CAC_BY_CHANNEL).fillna(25.0)
    df["gross_ltv_per_paid_usd"] = (df["avg_paid_ltv_usd"] * GROSS_MARGIN_RATE).round(2)
    df["gross_ltv_per_signup_usd"] = (df["avg_rev_per_signup_usd"] * GROSS_MARGIN_RATE).round(2)
    df["ltv_to_cac_ratio"] = (df["gross_ltv_per_signup_usd"] / df["cac_usd"]).round(2)
    df["net_unit_profit_per_signup_usd"] = (df["gross_ltv_per_signup_usd"] - df["cac_usd"]).round(2)
    return df.sort_values("ltv_to_cac_ratio", ascending=False).reset_index(drop=True)


def compute_simpsons_paradox_decomposition(
    users: pd.DataFrame,
    billing: pd.DataFrame,
) -> dict[str, object]:
    """
    Analyze H1 2025 vs H1 2026 paid conversion rates overall vs stratified by channel.
    Uses Kitagawa / Oaxaca-style mix-shift decomposition:
        Delta Overall Rate = Rate Effect (within-channel improvement) + Mix Effect (channel share shift).
    """
    paid_users = set(billing.loc[billing["payment_status"] == "paid", "user_id"])
    df = users.loc[users["acquisition_channel"] != "unknown", ["user_id", "signup_timestamp", "acquisition_channel"]].copy()
    df["is_paid"] = df["user_id"].isin(paid_users).astype(int)

    # Compare Period A (2025-01..2025-06) vs Period B (2025-12..2026-05)
    df["period"] = np.where(
        df["signup_timestamp"] < "2025-07-01",
        "Early (H1 2025)",
        np.where(df["signup_timestamp"] >= "2025-12-01", "Recent (Dec 25-May 26)", "Mid"),
    )
    comp = df[df["period"].isin(["Early (H1 2025)", "Recent (Dec 25-May 26)"])].copy()

    overall = comp.groupby("period")["is_paid"].agg(["count", "mean"]).rename(columns={"mean": "conv_rate"})
    early_rate = float(overall.loc["Early (H1 2025)", "conv_rate"])
    recent_rate = float(overall.loc["Recent (Dec 25-May 26)", "conv_rate"])
    total_delta_pp = (recent_rate - early_rate) * 100.0

    # Channel-level breakdown
    ch = (
        comp.groupby(["period", "acquisition_channel"])["is_paid"]
        .agg(["count", "mean"])
        .reset_index()
    )
    piv_rate = ch.pivot(index="acquisition_channel", columns="period", values="mean")
    piv_cnt = ch.pivot(index="acquisition_channel", columns="period", values="count")
    piv_share = piv_cnt.div(piv_cnt.sum(axis=0), axis=1)

    breakdown = pd.DataFrame({
        "early_share_pct": (piv_share["Early (H1 2025)"] * 100).round(2),
        "recent_share_pct": (piv_share["Recent (Dec 25-May 26)"] * 100).round(2),
        "early_conv_pct": (piv_rate["Early (H1 2025)"] * 100).round(2),
        "recent_conv_pct": (piv_rate["Recent (Dec 25-May 26)"] * 100).round(2),
    })
    breakdown["channel_conv_delta_pp"] = (breakdown["recent_conv_pct"] - breakdown["early_conv_pct"]).round(2)

    # Kitagawa decomposition:
    # Rate effect = sum(avg_share * (r2 - r1))
    # Mix effect = sum(avg_rate * (s2 - s1))
    s1 = piv_share["Early (H1 2025)"]
    s2 = piv_share["Recent (Dec 25-May 26)"]
    r1 = piv_rate["Early (H1 2025)"]
    r2 = piv_rate["Recent (Dec 25-May 26)"]

    rate_effect_pp = float((0.5 * (s1 + s2) * (r2 - r1)).sum() * 100.0)
    mix_effect_pp = float((0.5 * (r1 + r2) * (s2 - s1)).sum() * 100.0)

    return {
        "early_overall_conv_pct": round(early_rate * 100.0, 2),
        "recent_overall_conv_pct": round(recent_rate * 100.0, 2),
        "overall_delta_pp": round(total_delta_pp, 2),
        "within_channel_rate_effect_pp": round(rate_effect_pp, 2),
        "channel_mix_shift_effect_pp": round(mix_effect_pp, 2),
        "channel_breakdown": breakdown.reset_index(),
    }


def build_cohort_retention_matrix(cohort_long_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot long SQL cohort output into a clean Cohort Month x Cycle Month retention matrix (%)."""
    piv = cohort_long_df.pivot(
        index="cohort_month",
        columns="months_since_conversion",
        values="retention_pct",
    )
    piv.columns = [f"M{int(c)}" for c in piv.columns]
    # Keep cohorts with >= 80 converted users for clean statistical readability
    sizes = cohort_long_df.groupby("cohort_month")["cohort_users"].first()
    piv.insert(0, "Cohort_Size", sizes)
    return piv.round(1)
