"""Exploratory Data Analysis (EDA) visualizations and summary KPI computation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CLEAN_DATA_PATH,
    CUSTOMER_FEATURES_PATH,
    DATA_SOURCE_ANNOTATION,
    FIGURES_DIR,
    MODELS_DIR,
    RAW_DATA_PATH,
    ensure_directories,
)
from src.data_cleaning import CleaningReport


def generate_eda_artifacts(
    raw_path: Path = RAW_DATA_PATH,
    clean_path: Path = CLEAN_DATA_PATH,
    features_path: Path = CUSTOMER_FEATURES_PATH,
    cleaning_report: CleaningReport | None = None,
) -> dict[str, Any]:
    """Compute retail business KPIs and save EDA audit, 12-metric distribution, and correlation charts.

    Args:
        raw_path: Path to raw transactions CSV.
        clean_path: Path to cleaned transactions CSV.
        features_path: Path to engineered customer features CSV.
        cleaning_report: Optional CleaningReport from data_cleaning pipeline.

    Returns:
        Dictionary of top-level business KPIs and figure paths.
    """
    ensure_directories()
    df_raw = pd.read_csv(raw_path)
    df_clean = pd.read_csv(clean_path, parse_dates=["InvoiceDate"])
    df_cust = pd.read_csv(features_path)

    sns.set_theme(style="whitegrid")

    # 1. Missing Value & Outlier Audit Visual Summary
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    miss_counts = df_raw.isna().sum()
    miss_pct = (miss_counts / len(df_raw)) * 100.0
    miss_nonzero = miss_pct[miss_pct > 0].sort_values(ascending=True)
    axes[0].barh(miss_nonzero.index, miss_nonzero.values, color="#C8102E")
    axes[0].set_title("Missing Values Audit (Raw Dataset)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Missing Rate (%)")
    axes[0].set_ylabel("Column")
    for i, val in enumerate(miss_nonzero.values):
        axes[0].text(val + 0.08, i, f"{val:.2f}%", va="center", fontsize=9)

    raw_pos = df_raw[(df_raw["Quantity"] > 0) & (df_raw["UnitPrice"] > 0)]
    qty_comp = pd.DataFrame(
        {
            "Quantity": np.concatenate([raw_pos["Quantity"].values, df_clean["Quantity"].values]),
            "Stage": ["Raw (Positive)"] * len(raw_pos) + ["Cleaned (99.5% Capped)"] * len(df_clean),
        }
    )
    sns.boxplot(data=qty_comp, x="Stage", y="Quantity", hue="Stage", legend=False, ax=axes[1], palette=["#E69F00", "#1B9E77"])
    axes[1].set_yscale("log")
    axes[1].set_title("Quantity Outlier Winsorization (Log Scale)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Pipeline Stage")
    axes[1].set_ylabel("Units per Line (log scale)")

    price_comp = pd.DataFrame(
        {
            "UnitPrice": np.concatenate([raw_pos["UnitPrice"].values, df_clean["UnitPrice"].values]),
            "Stage": ["Raw (Positive)"] * len(raw_pos) + ["Cleaned (99.5% Capped)"] * len(df_clean),
        }
    )
    sns.boxplot(data=price_comp, x="Stage", y="UnitPrice", hue="Stage", legend=False, ax=axes[2], palette=["#E69F00", "#2B5B84"])
    axes[2].set_yscale("log")
    axes[2].set_title("Unit Price Outlier Winsorization (Log Scale)", fontsize=11.5, fontweight="bold")
    axes[2].set_xlabel("Pipeline Stage")
    axes[2].set_ylabel("Unit Price USD (log scale)")

    fig.suptitle("Data Quality Audit: Missing Values & Extreme Outlier Treatment", fontsize=13.5, fontweight="bold", y=1.02)
    fig.text(0.5, -0.04, DATA_SOURCE_ANNOTATION, ha="center", fontsize=9, color="#555555")
    plt.tight_layout()
    audit_fig = FIGURES_DIR / "eda_missing_and_outliers.png"
    fig.savefig(audit_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Distribution Plots for 12 Key Business & Customer Metrics
    inv_df = (
        df_clean.groupby("InvoiceNo", as_index=False)
        .agg(OrderValue=("TotalAmount", "sum"), BasketUnits=("Quantity", "sum"))
    )

    fig, axes = plt.subplots(4, 3, figsize=(15, 14))
    axes = axes.flatten()

    hist_specs = [
        (df_clean["UnitPrice"], "Unit Price Distribution (USD)", "Unit Price ($)", "#1B365D"),
        (df_clean["Quantity"], "Line Quantity Distribution", "Units per Line", "#2B5B84"),
        (df_clean["DiscountPct"] * 100.0, "Discount Rate Distribution", "Discount (%)", "#008080"),
        (df_clean["TotalAmount"], "Line Revenue Distribution", "Line Amount ($)", "#1B9E77"),
        (inv_df["OrderValue"], "Invoice Order Value (AOV) Dist.", "Order Total ($)", "#4C72B0"),
        (inv_df["BasketUnits"], "Basket Size (Units / Order)", "Total Units", "#55A868"),
        (df_cust["Recency"], "Customer Recency Distribution", "Days Since Last Order", "#C8102E"),
        (df_cust["Frequency"], "Customer Purchase Frequency", "Distinct Orders", "#DD8452"),
        (df_cust["Monetary"], "Customer Monetary Spend", "Total Spend ($)", "#8172B3"),
        (df_cust["TenureDays"], "Customer Tenure Distribution", "Tenure (Days)", "#937860"),
    ]
    for idx, (series, title, xlabel, col) in enumerate(hist_specs):
        sns.histplot(series, bins=30, kde=True, color=col, ax=axes[idx], edgecolor="white")
        axes[idx].set_title(title, fontsize=10.5, fontweight="bold")
        axes[idx].set_xlabel(xlabel)
        axes[idx].set_ylabel("Count")

    cat_rev = df_clean.groupby("Category")["TotalAmount"].sum().sort_values(ascending=True)
    axes[10].barh(cat_rev.index, cat_rev.values / 1e3, color="#2B5B84")
    axes[10].set_title("Net Revenue by Product Category", fontsize=10.5, fontweight="bold")
    axes[10].set_xlabel("Revenue ($ Thousands)")
    axes[10].set_ylabel("Category")

    country_rev = df_clean.groupby("Country")["TotalAmount"].sum().sort_values(ascending=True)
    axes[11].barh(country_rev.index, country_rev.values / 1e3, color="#1B9E77")
    axes[11].set_title("Net Revenue by Country Market", fontsize=10.5, fontweight="bold")
    axes[11].set_xlabel("Revenue ($ Thousands)")
    axes[11].set_ylabel("Country")

    fig.suptitle("Exploratory Data Analysis: Distributions Across 12 Key Retail Metrics", fontsize=14.5, fontweight="bold", y=1.01)
    fig.text(0.5, -0.015, DATA_SOURCE_ANNOTATION, ha="center", fontsize=9.5, color="#555555")
    plt.tight_layout()
    dist_fig = FIGURES_DIR / "eda_12_metric_distributions.png"
    fig.savefig(dist_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Correlation Heatmap & Channel/Season KPIs
    corr_cols = [
        "Recency",
        "Frequency",
        "Monetary",
        "AvgOrderValue",
        "TenureDays",
        "AvgInterPurchaseDays",
        "SpendTrendRatio",
        "CategoryDiversity",
        "AvgDiscountPct",
        "CancellationRate",
        "EstimatedCLV_12M",
        "IsChurned",
    ]
    corr_mat = df_cust[corr_cols].corr()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.4,
        annot_kws={"size": 7.5},
        ax=axes[0],
    )
    axes[0].set_title("Customer Behavioral & Churn Feature Correlation Matrix", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Features")
    axes[0].set_ylabel("Features")

    chan_summary = (
        df_clean.groupby("Channel", as_index=False)
        .agg(Revenue=("TotalAmount", "sum"), Orders=("InvoiceNo", "nunique"))
        .sort_values("Revenue", ascending=False)
    )
    sns.barplot(
        data=chan_summary,
        x="Channel",
        y=chan_summary["Revenue"] / 1e3,
        hue="Channel",
        legend=False,
        palette=["#1B365D", "#1B9E77", "#E69F00"],
        ax=axes[1],
    )
    axes[1].set_title("Net Revenue & Order Volume by Sales Channel", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Sales Channel")
    axes[1].set_ylabel("Net Revenue ($ Thousands)")
    for i, row in enumerate(chan_summary.itertuples()):
        axes[1].text(i, row.Revenue / 1e3 + 20, f"${row.Revenue/1e3:,.0f}k\n({row.Orders:,} orders)", ha="center", fontsize=9)

    fig.suptitle("Customer Feature Correlations & Channel Revenue Performance", fontsize=13.5, fontweight="bold", y=1.02)
    fig.text(0.5, -0.03, DATA_SOURCE_ANNOTATION, ha="center", fontsize=9, color="#555555")
    plt.tight_layout()
    corr_fig = FIGURES_DIR / "eda_correlation_and_kpis.png"
    fig.savefig(corr_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    kpis = {
        "raw_transactions": int(len(df_raw)),
        "clean_transactions": int(len(df_clean)),
        "unique_invoices": int(df_clean["InvoiceNo"].nunique()),
        "registered_customers": int(df_clean.loc[df_clean["IsRegisteredCustomer"], "CustomerID"].nunique()),
        "total_net_revenue": round(float(df_clean["TotalAmount"].sum()), 2),
        "overall_aov": round(float(inv_df["OrderValue"].mean()), 2),
        "avg_basket_units": round(float(inv_df["BasketUnits"].mean()), 2),
        "top_category": str(cat_rev.index[-1]),
        "top_country": str(country_rev.index[-1]),
        "cleaning_report": cleaning_report.to_dict() if cleaning_report else None,
    }
    with open(MODELS_DIR / "eda_kpis.json", "w", encoding="utf-8") as f:
        json.dump(kpis, f, indent=2)

    return kpis
