-- ============================================================================
-- PulseOne Analytics Warehouse: Production SQL Queries (SQLite Dialect)
-- Showcases CTEs, Window Functions, Cohort Retention, MRR & Channel Economics
-- ============================================================================

-- 1. Monthly Growth & Revenue Funnel (CTEs + Window Functions for MoM Growth)
WITH monthly_signups AS (
    SELECT
        signup_month AS month,
        COUNT(DISTINCT user_id) AS new_signups
    FROM users
    GROUP BY signup_month
),
monthly_revenue AS (
    SELECT
        billing_month AS month,
        COUNT(DISTINCT CASE WHEN payment_status = 'paid' THEN user_id END) AS paying_users,
        COUNT(DISTINCT CASE WHEN billing_cycle_num = 1 AND payment_status = 'paid' THEN user_id END) AS new_paid_users,
        ROUND(SUM(net_revenue_usd), 2) AS total_mrr_usd,
        ROUND(SUM(CASE WHEN payment_status = 'refunded' THEN subscription_amount_usd ELSE 0 END), 2) AS refunded_usd,
        SUM(CASE WHEN payment_status = 'payment_failed' THEN 1 ELSE 0 END) AS failed_payments
    FROM billing
    GROUP BY billing_month
),
combined AS (
    SELECT
        s.month,
        s.new_signups,
        COALESCE(r.new_paid_users, 0) AS new_paid_users,
        COALESCE(r.paying_users, 0) AS active_paying_users,
        COALESCE(r.total_mrr_usd, 0.0) AS total_mrr_usd,
        COALESCE(r.refunded_usd, 0.0) AS refunded_usd,
        COALESCE(r.failed_payments, 0) AS failed_payments
    FROM monthly_signups s
    LEFT JOIN monthly_revenue r ON s.month = r.month
)
SELECT
    month,
    new_signups,
    new_paid_users,
    active_paying_users,
    total_mrr_usd,
    ROUND(total_mrr_usd * 1.0 / NULLIF(active_paying_users, 0), 2) AS arpu_usd,
    ROUND(
        (total_mrr_usd - LAG(total_mrr_usd) OVER (ORDER BY month)) * 100.0
        / NULLIF(LAG(total_mrr_usd) OVER (ORDER BY month), 0),
        2
    ) AS mrr_mom_growth_pct,
    refunded_usd,
    failed_payments
FROM combined
ORDER BY month;


-- 2. Paid Subscription Cohort Retention Matrix (Cycle 1 through Cycle 12)
WITH user_first_paid AS (
    SELECT
        user_id,
        strftime('%Y-%m', MIN(billing_timestamp)) AS cohort_month,
        MIN(billing_timestamp) AS first_bill_ts
    FROM billing
    WHERE payment_status = 'paid'
    GROUP BY user_id
),
cohort_sizes AS (
    SELECT
        cohort_month,
        COUNT(DISTINCT user_id) AS cohort_users
    FROM user_first_paid
    GROUP BY cohort_month
),
cohort_activity AS (
    SELECT
        f.cohort_month,
        b.billing_cycle_num - 1 AS months_since_conversion,
        COUNT(DISTINCT b.user_id) AS retained_users,
        ROUND(SUM(b.net_revenue_usd), 2) AS cohort_revenue_usd
    FROM user_first_paid f
    JOIN billing b ON f.user_id = b.user_id
    WHERE b.payment_status = 'paid'
      AND b.billing_cycle_num <= 12
      -- Exclude right-censored cohort-cycle cells where not all cohort members have had time to reach that cycle
      AND (julianday('2026-06-30') - julianday(f.cohort_month || '-28')) >= (b.billing_cycle_num - 1) * 30
    GROUP BY f.cohort_month, b.billing_cycle_num - 1
)
SELECT
    a.cohort_month,
    s.cohort_users,
    a.months_since_conversion,
    a.retained_users,
    ROUND(a.retained_users * 100.0 / s.cohort_users, 2) AS retention_pct,
    a.cohort_revenue_usd
FROM cohort_activity a
JOIN cohort_sizes s ON a.cohort_month = s.cohort_month
ORDER BY a.cohort_month, a.months_since_conversion;


-- 3. Channel Unit Economics & Conversion Ranking (Window Rank + LTV Proxy)
WITH user_ltv AS (
    SELECT
        u.user_id,
        u.acquisition_channel,
        MAX(CASE WHEN b.payment_status = 'paid' THEN 1 ELSE 0 END) AS is_paid,
        COALESCE(SUM(b.net_revenue_usd), 0.0) AS realized_revenue_usd
    FROM users u
    LEFT JOIN billing b ON u.user_id = b.user_id
    GROUP BY u.user_id, u.acquisition_channel
)
SELECT
    acquisition_channel,
    COUNT(*) AS total_signups,
    SUM(is_paid) AS paid_conversions,
    ROUND(SUM(is_paid) * 100.0 / COUNT(*), 2) AS conversion_rate_pct,
    ROUND(AVG(realized_revenue_usd), 2) AS avg_rev_per_signup_usd,
    ROUND(AVG(CASE WHEN is_paid = 1 THEN realized_revenue_usd END), 2) AS avg_paid_ltv_usd,
    RANK() OVER (ORDER BY AVG(realized_revenue_usd) DESC) AS value_rank
FROM user_ltv
WHERE acquisition_channel != 'unknown'
GROUP BY acquisition_channel
ORDER BY avg_rev_per_signup_usd DESC;
