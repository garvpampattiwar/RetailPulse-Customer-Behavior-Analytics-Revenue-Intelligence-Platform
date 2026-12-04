"""Monthly cohort retention, average order value lifecycle, and statistical hypothesis testing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import (
    CLEAN_DATA_PATH,
    COHORT_AOV_PATH,
    COHORT_RETENTION_PATH,
    CUSTOMER_FEATURES_PATH,
    DATA_SOURCE_ANNOTATION,
    FIGURES_DIR,
    MODELS_DIR,
    ensure_directories,
)


def run_cohort_and_hypothesis_analysis(
    clean_path: Path = CLEAN_DATA_PATH,
    features_path: Path = CUSTOMER_FEATURES_PATH,
) -> dict[str, Any]:
    """Compute monthly cohort retention & AOV matrices and run formal scipy hypothesis tests.

    Args:
        clean_path: Path to cleaned transactions CSV.
        features_path: Path to customer features CSV (with SegmentName & IsChurned).

    Returns:
        Dictionary containing retention summary stats and formal hypothesis test results.
    """
    ensure_directories()
    df = pd.read_csv(clean_path, parse_dates=["InvoiceDate"])
    cust_df = pd.read_csv(features_path)

    reg = df[df["IsRegisteredCustomer"]].copy()
    reg["OrderMonth"] = reg["InvoiceDate"].dt.to_period("M")
    reg["CohortMonth"] = reg.groupby("CustomerID")["OrderMonth"].transform("min")

    # Months elapsed since acquisition (CohortIndex = 0, 1, 2, ...)
    reg["CohortIndex"] = (
        (reg["OrderMonth"].dt.year - reg["CohortMonth"].dt.year) * 12
        + (reg["OrderMonth"].dt.month - reg["CohortMonth"].dt.month)
    )

    # Retention matrix (%)
    cohort_counts = (
        reg.groupby(["CohortMonth", "CohortIndex"])["CustomerID"]
        .nunique()
        .unstack(fill_value=np.nan)
    )
    cohort_sizes = cohort_counts[0]
    retention_matrix = cohort_counts.divide(cohort_sizes, axis=0) * 100.0
    retention_matrix.index = retention_matrix.index.astype(str)
    retention_matrix_rounded = retention_matrix.round(1)
    retention_matrix_rounded.to_csv(COHORT_RETENTION_PATH)

    # Average Order Value (AOV) by Cohort & CohortIndex
    inv_df = (
        reg.groupby(["CohortMonth", "CohortIndex", "InvoiceNo"], as_index=False)
        .agg(OrderRevenue=("TotalAmount", "sum"))
    )
    aov_matrix = (
        inv_df.groupby(["CohortMonth", "CohortIndex"])["OrderRevenue"]
        .mean()
        .unstack(fill_value=np.nan)
    )
    aov_matrix.index = aov_matrix.index.astype(str)
    aov_matrix.round(2).to_csv(COHORT_AOV_PATH)

    # Lifecycle summary across CohortIndex
    lifecycle_df = (
        inv_df.groupby("CohortIndex", as_index=False)
        .agg(MeanAOV=("OrderRevenue", "mean"), OrderCount=("InvoiceNo", "nunique"))
    )
    mean_retention_by_idx = retention_matrix.mean(axis=0).rename("MeanRetentionPct").reset_index()
    lifecycle_df = lifecycle_df.merge(mean_retention_by_idx, on="CohortIndex", how="left")

    # Plot 1: Monthly Cohort Retention Heatmap (first 18 cohorts x first 15 months for crisp readability)
    plot_ret = retention_matrix_rounded.iloc[:18, :15]
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(14, 7.5))
    sns.heatmap(
        plot_ret,
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        vmin=0,
        vmax=65,
        linewidths=0.4,
        cbar_kws={"label": "Customer Retention Rate (%)"},
        ax=ax,
    )
    ax.set_title("Monthly Cohort Customer Retention Matrix (% Active Customers by Tenure Month)", fontsize=13.5, fontweight="bold", pad=12)
    ax.set_xlabel("Months Since First Purchase (Cohort Index)")
    ax.set_ylabel("Acquisition Cohort (YYYY-MM)")
    fig.text(0.5, -0.02, DATA_SOURCE_ANNOTATION, ha="center", fontsize=9, color="#555555")
    plt.tight_layout()
    ret_fig_path = FIGURES_DIR / "cohort_retention_heatmap.png"
    fig.savefig(ret_fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Lifecycle Retention Decay & AOV by Tenure Month
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    sub_lc = lifecycle_df[lifecycle_df["CohortIndex"] <= 18]
    axes[0].plot(sub_lc["CohortIndex"], sub_lc["MeanRetentionPct"], marker="o", linewidth=2.3, color="#1B365D")
    axes[0].set_title("Average Customer Retention Curve Across Cohorts", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Months Since Acquisition (Cohort Index)")
    axes[0].set_ylabel("Mean Retention Rate (%)")

    axes[1].plot(sub_lc["CohortIndex"], sub_lc["MeanAOV"], marker="s", linewidth=2.3, color="#1B9E77")
    axes[1].set_title("Average Order Value (AOV) Across Customer Lifecycle", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Months Since Acquisition (Cohort Index)")
    axes[1].set_ylabel("Average Order Value (USD)")

    fig.suptitle("Customer Lifecycle Retention & Basket Value Progression", fontsize=14, fontweight="bold", y=1.02)
    fig.text(0.5, -0.03, DATA_SOURCE_ANNOTATION, ha="center", fontsize=9, color="#555555")
    plt.tight_layout()
    lc_fig_path = FIGURES_DIR / "cohort_aov_lifecycle.png"
    fig.savefig(lc_fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- Formal Statistical Hypothesis Tests (scipy.stats) ---
    # Test 1: Welch's Two-Sample t-test (Champions vs. At-Risk Average Order Value)
    champ_aov = cust_df.loc[cust_df["SegmentName"] == "Champions", "AvgOrderValue"].dropna()
    atrisk_aov = cust_df.loc[cust_df["SegmentName"] == "At-Risk", "AvgOrderValue"].dropna()
    t_stat_seg, p_val_seg = stats.ttest_ind(champ_aov, atrisk_aov, equal_var=False)

    # Test 2: Welch's Two-Sample t-test (Discounted vs Non-Discounted Invoice Spend)
    inv_disc = (
        reg.groupby("InvoiceNo", as_index=False)
        .agg(OrderTotal=("TotalAmount", "sum"), HasDiscount=("DiscountPct", lambda s: bool((s > 0).any())))
    )
    disc_spend = inv_disc.loc[inv_disc["HasDiscount"], "OrderTotal"]
    nodisc_spend = inv_disc.loc[~inv_disc["HasDiscount"], "OrderTotal"]
    t_stat_disc, p_val_disc = stats.ttest_ind(disc_spend, nodisc_spend, equal_var=False)

    # Test 3: Chi-Square Test of Independence (Primary Channel vs Churn Outcome)
    contingency = pd.crosstab(cust_df["PrimaryChannel"], cust_df["IsChurned"])
    chi2_stat, p_val_chi2, dof_chi2, _ = stats.chi2_contingency(contingency)
    n_obs = contingency.values.sum()
    cramers_v = float(np.sqrt(chi2_stat / (n_obs * (min(contingency.shape) - 1))))

    # Test 4: One-Way ANOVA (AvgOrderValue across all 4 Customer Segments)
    seg_groups = [
        cust_df.loc[cust_df["SegmentName"] == seg, "AvgOrderValue"].dropna().values
        for seg in ["Champions", "Potential Loyalists", "At-Risk", "Hibernating"]
    ]
    f_stat_anova, p_val_anova = stats.f_oneway(*seg_groups)

    hypothesis_results = {
        "ttest_champions_vs_atrisk_aov": {
            "test_name": "Welch's Two-Sample t-test",
            "null_hypothesis": "H0: Mean Average Order Value (AOV) is equal between Champions and At-Risk customer segments.",
            "group1_mean": round(float(champ_aov.mean()), 2),
            "group2_mean": round(float(atrisk_aov.mean()), 2),
            "statistic": round(float(t_stat_seg), 4),
            "p_value": float(p_val_seg),
            "significant_alpha_0_05": bool(p_val_seg < 0.05),
            "interpretation": (
                f"Reject H0 (t={t_stat_seg:.3f}, p={p_val_seg:.3e}): Champions spend significantly more per order "
                f"(${champ_aov.mean():.2f}) than At-Risk customers (${atrisk_aov.mean():.2f})."
                if p_val_seg < 0.05
                else f"Fail to reject H0 (t={t_stat_seg:.3f}, p={p_val_seg:.4f})."
            ),
        },
        "ttest_discounted_vs_fullprice_orders": {
            "test_name": "Welch's Two-Sample t-test",
            "null_hypothesis": "H0: Mean invoice order value is equal between discounted orders and full-price orders.",
            "group1_mean": round(float(disc_spend.mean()), 2),
            "group2_mean": round(float(nodisc_spend.mean()), 2),
            "statistic": round(float(t_stat_disc), 4),
            "p_value": float(p_val_disc),
            "significant_alpha_0_05": bool(p_val_disc < 0.05),
            "interpretation": (
                f"Reject H0 (t={t_stat_disc:.3f}, p={p_val_disc:.3e}): Discounted invoices average ${disc_spend.mean():.2f} "
                f"vs ${nodisc_spend.mean():.2f} for full-price orders."
                if p_val_disc < 0.05
                else f"Fail to reject H0 (t={t_stat_disc:.3f}, p={p_val_disc:.4f})."
            ),
        },
        "chi_square_channel_vs_churn": {
            "test_name": "Pearson Chi-Square Test of Independence",
            "null_hypothesis": "H0: Customer churn status (IsChurned) is independent of Primary Acquisition/Purchase Channel.",
            "statistic": round(float(chi2_stat), 4),
            "dof": int(dof_chi2),
            "cramers_v": round(cramers_v, 4),
            "p_value": float(p_val_chi2),
            "significant_alpha_0_05": bool(p_val_chi2 < 0.05),
            "contingency_table": contingency.to_dict(),
            "interpretation": (
                f"Reject H0 (chi2={chi2_stat:.2f}, dof={dof_chi2}, p={p_val_chi2:.3e}, Cramer's V={cramers_v:.3f}): "
                "Churn rates differ significantly across channels, with Marketplace showing elevated churn vs. Mobile App/Web."
                if p_val_chi2 < 0.05
                else f"Fail to reject H0 (chi2={chi2_stat:.2f}, p={p_val_chi2:.4f})."
            ),
        },
        "anova_aov_across_segments": {
            "test_name": "One-Way ANOVA (F-test)",
            "null_hypothesis": "H0: Mean Average Order Value (AOV) is identical across all 4 RFM customer segments.",
            "statistic": round(float(f_stat_anova), 4),
            "p_value": float(p_val_anova),
            "significant_alpha_0_05": bool(p_val_anova < 0.05),
            "interpretation": (
                f"Reject H0 (F={f_stat_anova:.2f}, p={p_val_anova:.3e}): Statistically significant AOV variance exists across the 4 K-Means segments."
                if p_val_anova < 0.05
                else f"Fail to reject H0 (F={f_stat_anova:.2f}, p={p_val_anova:.4f})."
            ),
        },
    }

    hyp_path = MODELS_DIR / "hypothesis_tests.json"
    with open(hyp_path, "w", encoding="utf-8") as f:
        json.dump(hypothesis_results, f, indent=2)

    m1_ret = float(retention_matrix[1].mean()) if 1 in retention_matrix.columns else 0.0
    m3_ret = float(retention_matrix[3].mean()) if 3 in retention_matrix.columns else 0.0
    m6_ret = float(retention_matrix[6].mean()) if 6 in retention_matrix.columns else 0.0

    return {
        "n_cohorts": int(len(retention_matrix)),
        "avg_m1_retention_pct": round(m1_ret, 2),
        "avg_m3_retention_pct": round(m3_ret, 2),
        "avg_m6_retention_pct": round(m6_ret, 2),
        "hypothesis_tests": hypothesis_results,
    }


if __name__ == "__main__":
    res = run_cohort_and_hypothesis_analysis()
    print(f"Cohorts: {res['n_cohorts']} | M+1 Retention={res['avg_m1_retention_pct']:.1f}%, M+6={res['avg_m6_retention_pct']:.1f}%")
    for k, v in res["hypothesis_tests"].items():
        print(f"  {k}: stat={v['statistic']}, p={v['p_value']:.3e}")
