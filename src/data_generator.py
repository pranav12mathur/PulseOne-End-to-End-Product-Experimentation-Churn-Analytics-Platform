"""
PulseOne Platform Data Generator.

Generates realistic, multi-table B2C SaaS + Digital Marketplace datasets with embedded
real-world analytical phenomena:
1. Seasonal acquisition surges and channel mix-shifts (driving Simpson's Paradox).
2. Realistic data quality anomalies (duplicates, missing UTMs, bot outliers, invalid timestamps)
   intentionally injected so the ETL layer must detect, log, and remediate them.
3. True A/B experiment ("Smart Onboarding & Dynamic Paywall") with pre-experiment covariates
   for CUPED variance reduction, heterogeneous treatment effects, and guardrail metrics.
4. Behavioral telemetry, billing cycles, refunds, and support interactions that drive
   meaningful churn and LTV differences across segments.
"""
from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    N_USERS,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SIMULATION_END,
    SIMULATION_START,
    TIER_PRICING_MONTHLY,
)

logger = logging.getLogger(__name__)


def generate_raw_datasets(
    n_users: int = N_USERS,
    seed: int = RANDOM_SEED,
    output_dir: Path = RAW_DATA_DIR,
) -> dict[str, Path]:
    """Generate and persist raw CSV datasets to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    start_dt = pd.Timestamp(SIMULATION_START)
    end_dt = pd.Timestamp(SIMULATION_END)
    total_days = (end_dt - start_dt).days

    # 1. USERS TABLE -------------------------------------------------------------
    # Simulate channel mix-shift over time (paid_social grows heavily in later cohorts,
    # creating a realistic Simpson's Paradox if aggregated carelessly).
    signup_offsets = np.sort(rng.integers(0, total_days - 14, size=n_users))
    signup_dates = start_dt + pd.to_timedelta(signup_offsets, unit="D")
    time_progress = signup_offsets / max(total_days, 1)

    channels_list = np.array(
        ["organic_search", "paid_search", "paid_social", "referral", "content_seo", "partner_bundle"]
    )
    assigned_channels = np.empty(n_users, dtype=object)
    for i, prog in enumerate(time_progress):
        # Early cohorts lean organic/referral; later cohorts shift toward paid_social/partner
        w = np.array([
            0.30 - 0.10 * prog,
            0.22 + 0.03 * prog,
            0.14 + 0.16 * prog,
            0.14 - 0.04 * prog,
            0.12 - 0.03 * prog,
            0.08 - 0.02 * prog,
        ])
        w = np.clip(w, 0.02, None)
        w /= w.sum()
        assigned_channels[i] = rng.choice(channels_list, p=w)

    countries = rng.choice(
        ["US", "UK", "CA", "DE", "IN", "AU", "FR"],
        size=n_users,
        p=[0.42, 0.14, 0.10, 0.10, 0.12, 0.06, 0.06],
    )
    devices = rng.choice(["ios", "android", "web"], size=n_users, p=[0.36, 0.30, 0.34])
    plans_intent = rng.choice(["creator", "team", "casual"], size=n_users, p=[0.28, 0.18, 0.54])
    age_bands = rng.choice(["18-24", "25-34", "35-44", "45-54", "55+"], size=n_users, p=[0.22, 0.38, 0.23, 0.11, 0.06])

    # Latent engagement propensity (drives activation, conversion, retention, and pre-exp metric)
    channel_quality = pd.Series(assigned_channels).map({
        "referral": 0.45,
        "organic_search": 0.35,
        "content_seo": 0.25,
        "partner_bundle": 0.15,
        "paid_search": 0.05,
        "paid_social": -0.25,
    }).to_numpy()
    intent_boost = pd.Series(plans_intent).map({"team": 0.40, "creator": 0.25, "casual": -0.15}).to_numpy()
    device_boost = np.where(devices == "web", 0.12, np.where(devices == "ios", 0.08, -0.05))
    latent_score = rng.normal(0.0, 0.85, size=n_users) + channel_quality + intent_boost + device_boost

    users_df = pd.DataFrame({
        "user_id": [f"USR_{i:06d}" for i in range(1, n_users + 1)],
        "signup_timestamp": signup_dates + pd.to_timedelta(rng.integers(0, 86400, size=n_users), unit="s"),
        "acquisition_channel": assigned_channels,
        "country": countries,
        "primary_device": devices,
        "user_persona_intent": plans_intent,
        "age_band": age_bands,
        "marketing_opt_in": rng.binomial(1, np.clip(0.55 + 0.1 * latent_score, 0.15, 0.90)),
    })

    # 2. A/B EXPERIMENT ASSIGNMENTS ("exp_smart_onboarding_v2") ----------------
    # Experiment runs for users signing up between 2025-11-01 and 2026-04-30
    exp_mask = (users_df["signup_timestamp"] >= "2025-11-01") & (users_df["signup_timestamp"] <= "2026-04-30")
    exp_users = users_df.loc[exp_mask].copy()
    n_exp = len(exp_users)

    # 50/50 randomized split (balanced, no SRM)
    variant = rng.choice(["control", "treatment"], size=n_exp, p=[0.5, 0.5])
    exp_latent = latent_score[exp_mask.to_numpy()]

    # Pre-experiment baseline engagement (Day 0 - Day 1 pre-paywall telemetry score) for CUPED
    pre_exp_engagement_mins = np.round(
        np.clip(np.exp(2.3 + 0.45 * exp_latent + rng.normal(0, 0.35, size=n_exp)), 1.0, 240.0),
        2,
    )

    # Treatment increases D7 activation & 14-day conversion, stronger for mobile/creator,
    # slight guardrail increase in onboarding latency
    is_treat = (variant == "treatment").astype(float)
    hetero_boost = np.where(exp_users["user_persona_intent"].isin(["creator", "team"]), 0.28, 0.10)
    # Time-trend: slightly higher conversion in treatment
    conv_logit = -1.55 + 0.65 * exp_latent + 0.008 * pre_exp_engagement_mins + is_treat * hetero_boost
    conv_prob = 1.0 / (1.0 + np.exp(-conv_logit))
    ab_converted_14d = rng.binomial(1, np.clip(conv_prob, 0.01, 0.95))

    # Guardrail: onboarding flow load time (ms) and error flag
    onboarding_latency_ms = np.round(
        np.clip(rng.normal(420 + 28 * is_treat, 65, size=n_exp), 150, 1400), 1
    )
    ab_revenue_30d = np.where(
        ab_converted_14d == 1,
        np.round(
            rng.choice([14.99, 29.99], size=n_exp, p=[0.72, 0.28])
            + np.clip(rng.exponential(4.0 + 2.2 * is_treat, size=n_exp), 0, 45),
            2,
        ),
        0.0,
    )

    ab_df = pd.DataFrame({
        "experiment_id": "exp_smart_onboarding_v2",
        "user_id": exp_users["user_id"].to_numpy(),
        "assigned_at": exp_users["signup_timestamp"].to_numpy(),
        "variant": variant,
        "pre_exp_engagement_mins": pre_exp_engagement_mins,
        "d7_activated": rng.binomial(
            1, np.clip(1.0 / (1.0 + np.exp(-(-0.2 + 0.75 * exp_latent + 0.32 * is_treat))), 0.05, 0.97)
        ),
        "converted_14d": ab_converted_14d,
        "revenue_30d_usd": ab_revenue_30d,
        "onboarding_latency_ms": onboarding_latency_ms,
    })

    # Lookup map for experiment conversion boost in billing table
    treat_user_set = set(ab_df.loc[ab_df["variant"] == "treatment", "user_id"])
    ab_conv_map = dict(zip(ab_df["user_id"], ab_df["converted_14d"]))

    # 3. SUBSCRIPTIONS & BILLING EVENTS ------------------------------------------
    # Determine whether each user converts to paid and their lifecycle trajectory
    billing_rows = []
    tx_counter = 1

    # Vectorized initial conversion probability for non-AB users
    base_conv_logit = -1.45 + 0.75 * latent_score + 0.04 * time_progress
    base_conv_prob = 1.0 / (1.0 + np.exp(-base_conv_logit))
    rand_u = rng.uniform(0, 1, size=n_users)

    user_ids = users_df["user_id"].to_numpy()
    signup_ts_arr = users_df["signup_timestamp"].to_numpy()

    # Track subscription span per user to correlate telemetry & support tickets
    user_is_paid = np.zeros(n_users, dtype=bool)
    user_churned = np.zeros(n_users, dtype=bool)
    user_active_months = np.zeros(n_users, dtype=int)
    user_tier = np.full(n_users, "free", dtype=object)

    for idx in range(n_users):
        uid = user_ids[idx]
        s_ts = pd.Timestamp(signup_ts_arr[idx])
        lat = latent_score[idx]
        intent = plans_intent[idx]

        # Did user convert?
        if uid in ab_conv_map:
            converted = bool(ab_conv_map[uid] == 1) or (rand_u[idx] < base_conv_prob[idx] * 0.25)
        else:
            converted = rand_u[idx] < base_conv_prob[idx]

        if not converted:
            # Free tier user active lifespan (1..6 months)
            user_active_months[idx] = int(np.clip(rng.geometric(0.42), 1, 10))
            continue

        user_is_paid[idx] = True
        # Tier choice
        pro_prob = np.clip(0.22 + 0.18 * (intent == "team") + 0.08 * lat, 0.08, 0.72)
        tier = "pro" if rng.uniform() < pro_prob else "plus"
        user_tier[idx] = tier
        price = TIER_PRICING_MONTHLY[tier]

        # Conversion delay (0 to 21 days)
        conv_delay_days = int(rng.integers(0, 15 if uid in treat_user_set else 22))
        bill_ts = s_ts + pd.Timedelta(days=conv_delay_days)

        # Monthly hazard rate decreases with latent score and tenure
        base_hazard = float(np.clip(0.16 - 0.045 * lat - (0.025 if tier == "pro" else 0.0), 0.03, 0.38))

        month_num = 0
        while bill_ts <= end_dt and month_num < 18:
            # Add marketplace add-on revenue occasionally
            addon = float(np.round(rng.exponential(6.5), 2)) if rng.uniform() < 0.18 else 0.0
            status = "paid"
            # Occasional failed payment or refund
            r_pay = rng.uniform()
            if r_pay < 0.025:
                status = "refunded"
            elif r_pay < 0.055:
                status = "payment_failed"

            billing_rows.append({
                "transaction_id": f"TX_{tx_counter:07d}",
                "user_id": uid,
                "billing_timestamp": bill_ts,
                "plan_tier": tier,
                "billing_cycle_num": month_num + 1,
                "subscription_amount_usd": price,
                "marketplace_addon_usd": addon,
                "payment_status": status,
                "currency": "USD",
            })
            tx_counter += 1
            month_num += 1

            # Check churn for next cycle (tenure decay lowers churn after month 3)
            tenure_factor = 0.72 if month_num >= 3 else 1.0
            if status == "payment_failed":
                tenure_factor *= 1.6
            if rng.uniform() < base_hazard * tenure_factor:
                user_churned[idx] = True
                break

            bill_ts = bill_ts + pd.Timedelta(days=30)

        user_active_months[idx] = max(month_num, 1)

    billing_df = pd.DataFrame(billing_rows)

    # 4. PRODUCT TELEMETRY / SESSIONS SUMMARY (User-Month / Weekly Granularity) --
    # Generate compact session telemetry events (~120k-160k rows) representing feature usage
    session_rows = []
    sess_id = 1
    feature_names = np.array(["dashboard_view", "automation_run", "report_export", "collab_share", "api_sync"])

    for idx in range(n_users):
        uid = user_ids[idx]
        s_ts = pd.Timestamp(signup_ts_arr[idx])
        lat = latent_score[idx]
        is_paid = user_is_paid[idx]
        is_churn = user_churned[idx]
        n_months = user_active_months[idx]

        # Sessions per user scales with latent engagement and paid status
        expected_sessions = np.clip(
            (3.2 + 2.4 * lat + (4.5 if is_paid else 0.0)) * np.sqrt(n_months),
            1.0,
            28.0,
        )
        n_sess = int(rng.poisson(expected_sessions))
        n_sess = max(1, min(n_sess, 35))

        max_span_days = max(int((end_dt - s_ts).days), 1)
        active_span = min(max_span_days, n_months * 30)

        day_offsets = np.sort(rng.integers(0, max(active_span, 1), size=n_sess))
        # Churned users show declining engagement in final 30% of lifespan
        for j, d_off in enumerate(day_offsets):
            prog = j / max(n_sess - 1, 1)
            decay = 0.45 if (is_churn and prog > 0.65) else 1.0
            dur_mins = float(np.round(np.clip(rng.gamma(2.2, 7.5 * decay + max(lat, -0.5) * 2.0), 0.5, 180.0), 2))
            actions = int(np.clip(rng.poisson(max(2.0, (5.0 + 3.0 * lat) * decay)), 1, 60))
            feat = rng.choice(
                feature_names,
                p=[0.34, 0.24, 0.18, 0.14, 0.10] if is_paid else [0.55, 0.15, 0.15, 0.10, 0.05],
            )
            session_rows.append({
                "session_id": f"SES_{sess_id:08d}",
                "user_id": uid,
                "session_timestamp": s_ts + pd.to_timedelta(int(d_off), unit="D") + pd.to_timedelta(int(rng.integers(0, 86400)), unit="s"),
                "primary_feature": feat,
                "duration_minutes": dur_mins,
                "actions_count": actions,
                "error_events": int(rng.binomial(2, 0.09 if is_churn else 0.025)),
            })
            sess_id += 1

    sessions_df = pd.DataFrame(session_rows)

    # 5. SUPPORT TICKETS ---------------------------------------------------------
    ticket_rows = []
    t_id = 1
    categories = ["billing_issue", "bug_report", "feature_request", "onboarding_help", "cancellation_inquiry"]
    for idx in range(n_users):
        # Churned & paid users file more tickets
        p_ticket = 0.24 if user_churned[idx] else (0.11 if user_is_paid[idx] else 0.04)
        if rng.uniform() < p_ticket:
            n_t = 2 if (user_churned[idx] and rng.uniform() < 0.35) else 1
            s_ts = pd.Timestamp(signup_ts_arr[idx])
            max_d = max(min(int((end_dt - s_ts).days), user_active_months[idx] * 30), 2)
            for _ in range(n_t):
                cat = rng.choice(
                    categories,
                    p=[0.28, 0.25, 0.10, 0.12, 0.25] if user_churned[idx] else [0.20, 0.20, 0.30, 0.25, 0.05],
                )
                csat = int(rng.choice([1, 2, 3, 4, 5], p=[0.25, 0.25, 0.25, 0.15, 0.10] if user_churned[idx] else [0.04, 0.06, 0.18, 0.35, 0.37]))
                ticket_rows.append({
                    "ticket_id": f"TKT_{t_id:06d}",
                    "user_id": user_ids[idx],
                    "created_at": s_ts + pd.to_timedelta(int(rng.integers(1, max_d)), unit="D"),
                    "category": cat,
                    "resolution_hours": float(np.round(rng.exponential(18.0 if user_churned[idx] else 7.5), 1)),
                    "csat_score": csat,
                })
                t_id += 1

    tickets_df = pd.DataFrame(ticket_rows)

    # 6. INJECT REALISTIC DATA QUALITY ANOMALIES (for ETL to catch & clean) ------
    # a) Duplicate rows in users (0.4%) and sessions (0.3%)
    dup_users = users_df.sample(frac=0.004, random_state=seed)
    users_dirty = pd.concat([users_df, dup_users], ignore_index=True)

    # b) Missing country / age_band values (~1.5%)
    miss_country_idx = rng.choice(users_dirty.index, size=int(0.015 * len(users_dirty)), replace=False)
    users_dirty.loc[miss_country_idx, "country"] = np.nan
    miss_channel_idx = rng.choice(users_dirty.index, size=int(0.008 * len(users_dirty)), replace=False)
    users_dirty.loc[miss_channel_idx, "acquisition_channel"] = ""

    # c) Duplicate sessions + bot-like outlier durations (>1000 mins) & negative durations
    dup_sess = sessions_df.sample(frac=0.003, random_state=seed)
    sessions_dirty = pd.concat([sessions_df, dup_sess], ignore_index=True)
    bot_idx = rng.choice(sessions_dirty.index, size=35, replace=False)
    sessions_dirty.loc[bot_idx[:25], "duration_minutes"] = rng.uniform(1200, 4500, size=25)
    sessions_dirty.loc[bot_idx[25:], "duration_minutes"] = -5.0

    # d) Negative billing amount corruption (10 rows)
    billing_dirty = billing_df.copy()
    bad_bill_idx = rng.choice(billing_dirty.index, size=10, replace=False)
    billing_dirty.loc[bad_bill_idx, "subscription_amount_usd"] = -14.99

    # Persist to raw CSVs
    paths = {
        "users": output_dir / "users_raw.csv",
        "ab_experiments": output_dir / "ab_experiments_raw.csv",
        "billing": output_dir / "subscriptions_billing_raw.csv",
        "sessions": output_dir / "sessions_telemetry_raw.csv",
        "tickets": output_dir / "support_tickets_raw.csv",
    }

    users_dirty.to_csv(paths["users"], index=False)
    ab_df.to_csv(paths["ab_experiments"], index=False)
    billing_dirty.to_csv(paths["billing"], index=False)
    sessions_dirty.to_csv(paths["sessions"], index=False)
    tickets_df.to_csv(paths["tickets"], index=False)

    logger.info(
        "Generated raw datasets: users=%d, ab=%d, billing=%d, sessions=%d, tickets=%d",
        len(users_dirty),
        len(ab_df),
        len(billing_dirty),
        len(sessions_dirty),
        len(tickets_df),
    )
    return paths
