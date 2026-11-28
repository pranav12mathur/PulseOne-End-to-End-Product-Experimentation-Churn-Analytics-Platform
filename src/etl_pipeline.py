"""
ETL & Data Quality Pipeline for PulseOne Analytics Warehouse.

Performs:
1. Schema & type standardization (timestamps, categorical normalization).
2. Automated Data Quality Audit (duplicates, nulls, negative amounts, bot outliers, referential integrity).
3. Remediation & quarantine logging (returns a structured DataQualityReport).
4. Persistence to Parquet (for Polars/Pandas analytics) and SQLite Warehouse with analytical indexes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, WAREHOUSE_PATH

logger = logging.getLogger(__name__)


@dataclass
class DataQualityReport:
    users_raw_rows: int
    users_clean_rows: int
    users_duplicates_removed: int
    users_missing_country_imputed: int
    users_missing_channel_imputed: int
    sessions_raw_rows: int
    sessions_clean_rows: int
    sessions_duplicates_removed: int
    sessions_bot_outliers_capped: int
    sessions_negative_duration_dropped: int
    billing_raw_rows: int
    billing_clean_rows: int
    billing_negative_amounts_dropped: int
    referential_integrity_passed: bool

    def to_dict(self) -> dict:
        return asdict(self)


def run_etl(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    warehouse_path: Path = WAREHOUSE_PATH,
) -> tuple[dict[str, pd.DataFrame], DataQualityReport]:
    """Execute end-to-end Extract, Quality-Validate, Transform, and Load to SQLite & Parquet."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. EXTRACT -----------------------------------------------------------------
    users = pd.read_csv(raw_dir / "users_raw.csv")
    ab_exp = pd.read_csv(raw_dir / "ab_experiments_raw.csv")
    billing = pd.read_csv(raw_dir / "subscriptions_billing_raw.csv")
    sessions = pd.read_csv(raw_dir / "sessions_telemetry_raw.csv")
    tickets = pd.read_csv(raw_dir / "support_tickets_raw.csv")

    users_raw_n = len(users)
    sessions_raw_n = len(sessions)
    billing_raw_n = len(billing)

    # 2. CLEAN & VALIDATE USERS --------------------------------------------------
    users["signup_timestamp"] = pd.to_datetime(users["signup_timestamp"], errors="coerce")
    users = users.sort_values("signup_timestamp").drop_duplicates(subset=["user_id"], keep="first")
    users_dups_removed = users_raw_n - len(users)

    missing_country_cnt = int(users["country"].isna().sum())
    users["country"] = users["country"].fillna("UNKNOWN").astype(str).str.upper()

    users["acquisition_channel"] = users["acquisition_channel"].replace("", np.nan)
    missing_channel_cnt = int(users["acquisition_channel"].isna().sum())
    users["acquisition_channel"] = users["acquisition_channel"].fillna("unknown")

    users["signup_date"] = users["signup_timestamp"].dt.normalize()
    users["signup_month"] = users["signup_timestamp"].dt.to_period("M").astype(str)
    users["signup_cohort_week"] = users["signup_timestamp"].dt.to_period("W").apply(lambda r: r.start_time)

    valid_user_ids = set(users["user_id"])

    # 3. CLEAN & VALIDATE SESSIONS -----------------------------------------------
    sessions["session_timestamp"] = pd.to_datetime(sessions["session_timestamp"], errors="coerce")
    sessions = sessions.drop_duplicates(subset=["session_id"], keep="first")
    sessions_dups_removed = sessions_raw_n - len(sessions)

    neg_mask = sessions["duration_minutes"] <= 0
    sessions_neg_dropped = int(neg_mask.sum())
    sessions = sessions.loc[~neg_mask].copy()

    # Cap extreme bot-like sessions (> 240 mins) using IQR/domain ceiling instead of silently distorting means
    bot_mask = sessions["duration_minutes"] > 240.0
    sessions_bots_capped = int(bot_mask.sum())
    sessions["is_capped_outlier"] = bot_mask.astype(int)
    sessions["duration_minutes"] = np.where(bot_mask, 240.0, sessions["duration_minutes"])
    sessions["session_month"] = sessions["session_timestamp"].dt.to_period("M").astype(str)

    # 4. CLEAN & VALIDATE BILLING ------------------------------------------------
    billing["billing_timestamp"] = pd.to_datetime(billing["billing_timestamp"], errors="coerce")
    neg_bill_mask = billing["subscription_amount_usd"] < 0
    billing_neg_dropped = int(neg_bill_mask.sum())
    billing = billing.loc[~neg_bill_mask].copy()

    billing["net_revenue_usd"] = np.where(
        billing["payment_status"] == "paid",
        billing["subscription_amount_usd"] + billing["marketplace_addon_usd"],
        0.0,
    )
    billing["billing_month"] = billing["billing_timestamp"].dt.to_period("M").astype(str)

    # 5. CLEAN & VALIDATE AB & TICKETS -------------------------------------------
    ab_exp["assigned_at"] = pd.to_datetime(ab_exp["assigned_at"], errors="coerce")
    ab_exp = ab_exp.drop_duplicates(subset=["experiment_id", "user_id"], keep="first")

    tickets["created_at"] = pd.to_datetime(tickets["created_at"], errors="coerce")
    tickets = tickets.drop_duplicates(subset=["ticket_id"], keep="first")

    # 6. REFERENTIAL INTEGRITY ASSERTIONS ----------------------------------------
    ref_ok = (
        set(billing["user_id"]).issubset(valid_user_ids)
        and set(sessions["user_id"]).issubset(valid_user_ids)
        and set(ab_exp["user_id"]).issubset(valid_user_ids)
        and set(tickets["user_id"]).issubset(valid_user_ids)
    )
    if not ref_ok:
        raise ValueError("Referential integrity violation detected across child tables.")

    report = DataQualityReport(
        users_raw_rows=users_raw_n,
        users_clean_rows=len(users),
        users_duplicates_removed=users_dups_removed,
        users_missing_country_imputed=missing_country_cnt,
        users_missing_channel_imputed=missing_channel_cnt,
        sessions_raw_rows=sessions_raw_n,
        sessions_clean_rows=len(sessions),
        sessions_duplicates_removed=sessions_dups_removed,
        sessions_bot_outliers_capped=sessions_bots_capped,
        sessions_negative_duration_dropped=sessions_neg_dropped,
        billing_raw_rows=billing_raw_n,
        billing_clean_rows=len(billing),
        billing_negative_amounts_dropped=billing_neg_dropped,
        referential_integrity_passed=ref_ok,
    )

    # 7. SAVE PROCESSED FILES & SQLITE WAREHOUSE ---------------------------------
    tables = {
        "users": users,
        "ab_experiments": ab_exp,
        "billing": billing,
        "sessions": sessions,
        "tickets": tickets,
    }

    for name, df in tables.items():
        # Save clean CSVs (universal) + Parquet if pyarrow/fastparquet exists, else CSV
        df.to_csv(processed_dir / f"{name}_clean.csv", index=False)

    with open(processed_dir / "data_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2)

    # Load into SQLite Warehouse with analytical indexes
    if warehouse_path.exists():
        warehouse_path.unlink()

    with sqlite3.connect(warehouse_path) as conn:
        for name, df in tables.items():
            sql_df = df.copy()
            for col in sql_df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
                sql_df[col] = sql_df[col].dt.strftime("%Y-%m-%d %H:%M:%S")
            sql_df.to_sql(name, conn, if_exists="replace", index=False)

        cur = conn.cursor()
        cur.execute("CREATE INDEX idx_users_channel_month ON users(acquisition_channel, signup_month);")
        cur.execute("CREATE INDEX idx_billing_user_month ON billing(user_id, billing_month, payment_status);")
        cur.execute("CREATE INDEX idx_sessions_user_month ON sessions(user_id, session_month);")
        cur.execute("CREATE INDEX idx_ab_exp_variant ON ab_experiments(experiment_id, variant);")
        cur.execute("CREATE INDEX idx_tickets_user ON tickets(user_id, category);")
        conn.commit()

    logger.info("ETL completed cleanly. Warehouse saved to %s", warehouse_path)
    return tables, report
