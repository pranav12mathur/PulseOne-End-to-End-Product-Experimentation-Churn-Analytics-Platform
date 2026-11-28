"""
FAANG-Grade A/B Experimentation & Causal Inference Framework.

Evaluates `exp_smart_onboarding_v2` using:
1. Statistical Power & Minimum Detectable Effect (MDE) verification.
2. Sample Ratio Mismatch (SRM) Chi-Square diagnostic.
3. Two-proportion Z-test (Conversion & Activation), Welch's t-test, Mann-Whitney U,
   and Vectorized Bootstrap CIs (for zero-inflated 30d revenue).
4. CUPED (Controlled-experiment Using Pre-Experiment Data) variance reduction.
5. Guardrail metric validation (Onboarding Latency).
6. Heterogeneous Treatment Effect (HTE) segment analysis with Benjamini-Hochberg FDR correction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd
from scipy import stats

from src.config import RANDOM_SEED


@dataclass
class ExperimentReport:
    experiment_id: str
    n_control: int
    n_treatment: int
    srm_chi2: float
    srm_p_value: float
    srm_passed: bool
    power_required_n_per_arm: int
    conversion_control_pct: float
    conversion_treatment_pct: float
    conversion_abs_lift_pp: float
    conversion_rel_lift_pct: float
    conversion_p_value: float
    conversion_ci95_pp: tuple[float, float]
    cuped_conv_p_value: float
    cuped_variance_reduction_pct: float
    cuped_conv_ci95_pp: tuple[float, float]
    d7_act_control_pct: float
    d7_act_treatment_pct: float
    d7_act_lift_pp: float
    d7_act_p_value: float
    rpu_control_usd: float
    rpu_treatment_usd: float
    rpu_lift_usd: float
    rpu_welch_p_value: float
    rpu_mannwhitney_p_value: float
    rpu_bootstrap_ci95_usd: tuple[float, float]
    guardrail_latency_ctrl_ms: float
    guardrail_latency_treat_ms: float
    guardrail_latency_delta_ms: float
    guardrail_latency_p_value: float
    ship_recommendation: str

    def to_dict(self) -> dict:
        return asdict(self)


def calculate_required_sample_size(
    baseline_rate: float,
    mde_abs: float = 0.025,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Two-sided sample size per arm for a proportion test."""
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    p1 = baseline_rate
    p2 = baseline_rate + mde_abs
    p_bar = 0.5 * (p1 + p2)
    num = (z_alpha * np.sqrt(2 * p_bar * (1 - p_bar)) + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / (mde_abs ** 2)))


def two_proportion_z_test(x_ctrl: int, n_ctrl: int, x_treat: int, n_treat: int) -> tuple[float, float, tuple[float, float]]:
    """Return (abs_lift, p_value, 95% unpooled CI for treatment - control)."""
    p1 = x_ctrl / n_ctrl
    p2 = x_treat / n_treat
    p_pool = (x_ctrl + x_treat) / (n_ctrl + n_treat)
    se_pool = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_ctrl + 1.0 / n_treat))
    z_stat = (p2 - p1) / se_pool
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    se_unpooled = np.sqrt(p1 * (1.0 - p1) / n_ctrl + p2 * (1.0 - p2) / n_treat)
    ci_low = float((p2 - p1) - 1.96 * se_unpooled)
    ci_high = float((p2 - p1) + 1.96 * se_unpooled)
    return float(p2 - p1), p_val, (ci_low, ci_high)


def apply_cuped(y: np.ndarray, x: np.ndarray, is_treat: np.ndarray) -> tuple[float, float, tuple[float, float]]:
    """
    Apply CUPED variance reduction using pre-experiment covariate `x`:
        Y_cuped = Y - theta * (X - mean(X)), where theta = Cov(Y, X) / Var(X).
    Returns (cuped_p_value, variance_reduction_pct, cuped_diff_ci95).
    """
    var_x = np.var(x, ddof=1)
    if var_x <= 1e-12:
        return 1.0, 0.0, (0.0, 0.0)

    theta = np.cov(y, x, ddof=1)[0, 1] / var_x
    y_cuped = y - theta * (x - np.mean(x))

    var_orig = np.var(y, ddof=1)
    var_cuped = np.var(y_cuped, ddof=1)
    var_red_pct = (1.0 - var_cuped / var_orig) * 100.0

    y_ctrl = y_cuped[is_treat == 0]
    y_treat = y_cuped[is_treat == 1]
    t_stat, p_val = stats.ttest_ind(y_treat, y_ctrl, equal_var=False)

    diff = float(np.mean(y_treat) - np.mean(y_ctrl))
    se = float(np.sqrt(np.var(y_treat, ddof=1) / len(y_treat) + np.var(y_ctrl, ddof=1) / len(y_ctrl)))
    return float(p_val), float(var_red_pct), (diff - 1.96 * se, diff + 1.96 * se)


def bootstrap_mean_diff_ci(
    a_treat: np.ndarray,
    a_ctrl: np.ndarray,
    n_boot: int = 2000,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Vectorized percentile bootstrap 95% CI for difference in means (treat - ctrl)."""
    rng = np.random.default_rng(seed)
    idx_t = rng.integers(0, len(a_treat), size=(n_boot, len(a_treat)))
    idx_c = rng.integers(0, len(a_ctrl), size=(n_boot, len(a_ctrl)))
    boot_diffs = a_treat[idx_t].mean(axis=1) - a_ctrl[idx_c].mean(axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return float(lo), float(hi)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted q-values."""
    n = len(p_values)
    order = np.argsort(p_values)
    ranked = p_values[order]
    q_vals = np.empty(n, dtype=float)
    min_q = 1.0
    for i in range(n - 1, -1, -1):
        q = (ranked[i] * n) / (i + 1)
        min_q = min(min_q, q)
        q_vals[i] = min_q
    adjusted = np.empty(n, dtype=float)
    adjusted[order] = np.clip(q_vals, 0.0, 1.0)
    return adjusted


def evaluate_ab_experiment(
    ab_df: pd.DataFrame,
    users_df: pd.DataFrame,
) -> tuple[ExperimentReport, pd.DataFrame]:
    """Run full A/B evaluation + HTE segment breakdown with BH FDR correction."""
    df = ab_df.merge(
        users_df[["user_id", "user_persona_intent", "primary_device", "acquisition_channel"]],
        on="user_id",
        how="left",
    )

    ctrl = df[df["variant"] == "control"]
    treat = df[df["variant"] == "treatment"]
    n_c, n_t = len(ctrl), len(treat)

    # 1. SRM Diagnostic (expected 50/50 split)
    expected = (n_c + n_t) / 2.0
    srm_chi2, srm_p = stats.chisquare(f_obs=[n_c, n_t], f_exp=[expected, expected])
    srm_passed = bool(srm_p >= 0.001)

    # 2. Primary Conversion (14-day paid conversion)
    x_c = int(ctrl["converted_14d"].sum())
    x_t = int(treat["converted_14d"].sum())
    conv_lift, conv_p, conv_ci = two_proportion_z_test(x_c, n_c, x_t, n_t)
    req_n = calculate_required_sample_size(baseline_rate=x_c / n_c, mde_abs=0.025)

    # 3. CUPED on Conversion
    is_treat = (df["variant"] == "treatment").astype(int).to_numpy()
    cuped_p, cuped_var_red, cuped_ci = apply_cuped(
        y=df["converted_14d"].to_numpy(dtype=float),
        x=df["pre_exp_engagement_mins"].to_numpy(dtype=float),
        is_treat=is_treat,
    )

    # 4. Secondary: D7 Activation
    act_c = int(ctrl["d7_activated"].sum())
    act_t = int(treat["d7_activated"].sum())
    act_lift, act_p, _ = two_proportion_z_test(act_c, n_c, act_t, n_t)

    # 5. Revenue per User (30d)
    rpu_c = ctrl["revenue_30d_usd"].to_numpy(dtype=float)
    rpu_t = treat["revenue_30d_usd"].to_numpy(dtype=float)
    _, rpu_welch_p = stats.ttest_ind(rpu_t, rpu_c, equal_var=False)
    _, rpu_mw_p = stats.mannwhitneyu(rpu_t, rpu_c, alternative="two-sided")
    rpu_boot_ci = bootstrap_mean_diff_ci(rpu_t, rpu_c)

    # 6. Guardrail: Onboarding Latency (ms)
    lat_c = ctrl["onboarding_latency_ms"].to_numpy(dtype=float)
    lat_t = treat["onboarding_latency_ms"].to_numpy(dtype=float)
    _, lat_p = stats.ttest_ind(lat_t, lat_c, equal_var=False)
    lat_delta = float(np.mean(lat_t) - np.mean(lat_c))

    # Decision Rule
    if not srm_passed:
        decision = "HOLD - SRM Detected"
    elif (cuped_p < 0.05) and (conv_lift > 0) and (lat_delta < 50.0):
        decision = "SHIP TO 100% (Stat-Sig Positive Lift, Guardrail Acceptable)"
    elif cuped_p < 0.05:
        decision = "ITERATE - Positive Lift but Guardrail Degradation"
    else:
        decision = "NO-SHIP - Inconclusive"

    report = ExperimentReport(
        experiment_id=str(df["experiment_id"].iloc[0]),
        n_control=n_c,
        n_treatment=n_t,
        srm_chi2=round(float(srm_chi2), 4),
        srm_p_value=round(float(srm_p), 4),
        srm_passed=srm_passed,
        power_required_n_per_arm=req_n,
        conversion_control_pct=round((x_c / n_c) * 100, 2),
        conversion_treatment_pct=round((x_t / n_t) * 100, 2),
        conversion_abs_lift_pp=round(conv_lift * 100, 2),
        conversion_rel_lift_pct=round((conv_lift / (x_c / n_c)) * 100, 2),
        conversion_p_value=round(conv_p, 6),
        conversion_ci95_pp=(round(conv_ci[0] * 100, 2), round(conv_ci[1] * 100, 2)),
        cuped_conv_p_value=round(cuped_p, 6),
        cuped_variance_reduction_pct=round(cuped_var_red, 2),
        cuped_conv_ci95_pp=(round(cuped_ci[0] * 100, 2), round(cuped_ci[1] * 100, 2)),
        d7_act_control_pct=round((act_c / n_c) * 100, 2),
        d7_act_treatment_pct=round((act_t / n_t) * 100, 2),
        d7_act_lift_pp=round(act_lift * 100, 2),
        d7_act_p_value=round(act_p, 6),
        rpu_control_usd=round(float(np.mean(rpu_c)), 2),
        rpu_treatment_usd=round(float(np.mean(rpu_t)), 2),
        rpu_lift_usd=round(float(np.mean(rpu_t) - np.mean(rpu_c)), 2),
        rpu_welch_p_value=round(float(rpu_welch_p), 6),
        rpu_mannwhitney_p_value=round(float(rpu_mw_p), 6),
        rpu_bootstrap_ci95_usd=(round(rpu_boot_ci[0], 2), round(rpu_boot_ci[1], 2)),
        guardrail_latency_ctrl_ms=round(float(np.mean(lat_c)), 1),
        guardrail_latency_treat_ms=round(float(np.mean(lat_t)), 1),
        guardrail_latency_delta_ms=round(lat_delta, 1),
        guardrail_latency_p_value=round(float(lat_p), 6),
        ship_recommendation=decision,
    )

    # 7. HTE Segment Analysis (Persona Intent x Device) with BH FDR
    hte_rows = []
    for dim in ["user_persona_intent", "primary_device"]:
        for val, grp in df.groupby(dim):
            gc = grp[grp["variant"] == "control"]
            gt = grp[grp["variant"] == "treatment"]
            if len(gc) < 50 or len(gt) < 50:
                continue
            lift, p_val, ci = two_proportion_z_test(
                int(gc["converted_14d"].sum()), len(gc), int(gt["converted_14d"].sum()), len(gt)
            )
            hte_rows.append({
                "dimension": dim,
                "segment": val,
                "n_control": len(gc),
                "n_treatment": len(gt),
                "ctrl_conv_pct": round(gc["converted_14d"].mean() * 100, 2),
                "treat_conv_pct": round(gt["converted_14d"].mean() * 100, 2),
                "abs_lift_pp": round(lift * 100, 2),
                "ci95_low_pp": round(ci[0] * 100, 2),
                "ci95_high_pp": round(ci[1] * 100, 2),
                "p_value": round(p_val, 6),
            })

    hte_df = pd.DataFrame(hte_rows)
    hte_df["fdr_q_value"] = benjamini_hochberg(hte_df["p_value"].to_numpy()).round(6)
    hte_df["stat_sig_fdr_05"] = hte_df["fdr_q_value"] < 0.05
    return report, hte_df
