"""Feature engineering pipeline for RFM scoring, behavioral KPIs, CLV, and leakage-free churn labeling."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import CLEAN_DATA_PATH, CUSTOMER_FEATURES_PATH, ensure_directories

CHURN_CUTOFF_DATE = pd.Timestamp("2026-03-31 23:59:59")
CHURN_HORIZON_END = pd.Timestamp("2026-06-30 23:59:59")


def _safe_qcut_score(series: pd.Series, q: int = 5, reverse: bool = False) -> pd.Series:
    """Assign 1..q quantile scores resiliently even with tied bin edges.

    Args:
        series: Numeric customer metric to score.
        q: Number of quantile bins.
        reverse: If True, smaller raw values receive higher scores (used for Recency).

    Returns:
        Integer Series of scores from 1 to q.
    """
    ranked = series.rank(method="first")
    labels = list(range(q, 0, -1)) if reverse else list(range(1, q + 1))
    return pd.qcut(ranked, q=q, labels=labels).astype(int)


def build_customer_features(
    clean_df: pd.DataFrame | None = None,
    cancellations_df: pd.DataFrame | None = None,
    clean_path: Path = CLEAN_DATA_PATH,
    output_path: Path = CUSTOMER_FEATURES_PATH,
    cutoff_date: pd.Timestamp = CHURN_CUTOFF_DATE,
) -> pd.DataFrame:
    """Engineer customer-level RFM, lifecycle, CLV, and leakage-free churn labels.

    All predictor features are strictly computed from transactions on or before
    ``cutoff_date`` (2026-03-31). The binary churn target ``IsChurned`` is defined
    as 1 if the customer recorded zero valid orders in the subsequent 91-day window
    (2026-04-01 through 2026-06-30), and 0 otherwise.

    Args:
        clean_df: Optional pre-loaded cleaned transaction DataFrame.
        cancellations_df: Optional pre-loaded cancellations DataFrame for return rate calculation.
        clean_path: CSV path if ``clean_df`` is None.
        output_path: Destination CSV path for customer feature matrix.
        cutoff_date: Observation cutoff separating feature window from churn outcome window.

    Returns:
        Customer-level feature DataFrame indexed cleanly by integer range with CustomerID column.
    """
    ensure_directories()
    if clean_df is None:
        clean_df = pd.read_csv(clean_path, parse_dates=["InvoiceDate"])
    else:
        clean_df = clean_df.copy()
        clean_df["InvoiceDate"] = pd.to_datetime(clean_df["InvoiceDate"])

    reg_df = clean_df[clean_df["IsRegisteredCustomer"]].copy()

    # Strict temporal split: observation window vs future churn outcome window
    obs_df = reg_df[reg_df["InvoiceDate"] <= cutoff_date].copy()
    future_df = reg_df[(reg_df["InvoiceDate"] > cutoff_date) & (reg_df["InvoiceDate"] <= CHURN_HORIZON_END)].copy()

    # Aggregate core customer metrics on observation window
    invoice_level = (
        obs_df.groupby(["CustomerID", "InvoiceNo"], as_index=False)
        .agg(
            InvoiceDate=("InvoiceDate", "min"),
            InvoiceSpend=("TotalAmount", "sum"),
            InvoiceUnits=("Quantity", "sum"),
            IsWeekend=("IsWeekend", "first"),
            Channel=("Channel", "first"),
            Country=("Country", "first"),
        )
    )

    cust_core = (
        invoice_level.groupby("CustomerID", as_index=False)
        .agg(
            FirstPurchase=("InvoiceDate", "min"),
            LastPurchase=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("InvoiceSpend", "sum"),
            TotalUnits=("InvoiceUnits", "sum"),
            WeekendShare=("IsWeekend", "mean"),
            PrimaryChannel=("Channel", lambda s: s.mode().iloc[0]),
            PrimaryCountry=("Country", lambda s: s.mode().iloc[0]),
        )
    )

    cust_core["Recency"] = (cutoff_date - cust_core["LastPurchase"]).dt.days.clip(lower=0)
    cust_core["TenureDays"] = (cutoff_date - cust_core["FirstPurchase"]).dt.days.clip(lower=1)
    cust_core["ActiveSpanDays"] = (cust_core["LastPurchase"] - cust_core["FirstPurchase"]).dt.days.clip(lower=0)
    cust_core["AvgOrderValue"] = np.round(cust_core["Monetary"] / cust_core["Frequency"], 2)
    cust_core["AvgBasketSize"] = np.round(cust_core["TotalUnits"] / cust_core["Frequency"], 2)
    cust_core["AvgInterPurchaseDays"] = np.round(
        np.where(
            cust_core["Frequency"] > 1,
            cust_core["ActiveSpanDays"] / (cust_core["Frequency"] - 1),
            cust_core["TenureDays"],
        ),
        2,
    )

    # Recency-normalized spend momentum: Recent 90d vs Prior 90d before cutoff
    win_90_start = cutoff_date - pd.Timedelta(days=90)
    win_180_start = cutoff_date - pd.Timedelta(days=180)

    recent_90 = (
        obs_df[obs_df["InvoiceDate"] > win_90_start]
        .groupby("CustomerID", as_index=False)
        .agg(Recent90dSpend=("TotalAmount", "sum"), Recent90dOrders=("InvoiceNo", "nunique"))
    )
    prior_90 = (
        obs_df[(obs_df["InvoiceDate"] > win_180_start) & (obs_df["InvoiceDate"] <= win_90_start)]
        .groupby("CustomerID", as_index=False)
        .agg(Prior90dSpend=("TotalAmount", "sum"), Prior90dOrders=("InvoiceNo", "nunique"))
    )

    # Product diversity & discount affinity
    line_stats = (
        obs_df.groupby("CustomerID", as_index=False)
        .agg(
            CategoryDiversity=("Category", "nunique"),
            SkuDiversity=("StockCode", "nunique"),
            AvgDiscountPct=("DiscountPct", "mean"),
            LineItemCount=("StockCode", "count"),
        )
    )

    feat = (
        cust_core.merge(recent_90, on="CustomerID", how="left")
        .merge(prior_90, on="CustomerID", how="left")
        .merge(line_stats, on="CustomerID", how="left")
    )

    for col in ("Recent90dSpend", "Recent90dOrders", "Prior90dSpend", "Prior90dOrders"):
        feat[col] = feat[col].fillna(0.0)
    feat["Recent90dOrders"] = feat["Recent90dOrders"].astype(int)
    feat["Prior90dOrders"] = feat["Prior90dOrders"].astype(int)

    feat["SpendTrendRatio"] = np.round((feat["Recent90dSpend"] + 1.0) / (feat["Prior90dSpend"] + 1.0), 4)
    feat["OrdersPerActiveMonth"] = np.round(feat["Frequency"] / np.maximum(feat["TenureDays"] / 30.0, 1.0), 4)
    feat["RecencyToInterPurchaseRatio"] = np.round(
        feat["Recency"] / np.maximum(feat["AvgInterPurchaseDays"], 1.0), 4
    )

    # Historical cancellation rate prior to cutoff
    if cancellations_df is not None and not cancellations_df.empty:
        canc_obs = cancellations_df[
            (cancellations_df["CustomerID"] != "GUEST-UNKNOWN")
            & (pd.to_datetime(cancellations_df["InvoiceDate"]) <= cutoff_date)
        ]
        canc_counts = canc_obs.groupby("CustomerID").size().rename("CancelledLines").reset_index()
        feat = feat.merge(canc_counts, on="CustomerID", how="left")
        feat["CancelledLines"] = feat["CancelledLines"].fillna(0)
        feat["CancellationRate"] = np.round(
            feat["CancelledLines"] / (feat["LineItemCount"] + feat["CancelledLines"]), 4
        )
    else:
        feat["CancelledLines"] = 0
        feat["CancellationRate"] = 0.0

    # RFM quantile scoring (1-5)
    feat["R_Score"] = _safe_qcut_score(feat["Recency"], q=5, reverse=True)
    feat["F_Score"] = _safe_qcut_score(feat["Frequency"], q=5, reverse=False)
    feat["M_Score"] = _safe_qcut_score(feat["Monetary"], q=5, reverse=False)
    feat["RFM_Score"] = feat["R_Score"] + feat["F_Score"] + feat["M_Score"]

    # 12-month projected Customer Lifetime Value (assuming 35% gross retail margin)
    annualized_orders = feat["Frequency"] * (365.0 / np.maximum(feat["TenureDays"], 30.0))
    feat["EstimatedCLV_12M"] = np.round(feat["AvgOrderValue"] * annualized_orders * 0.35, 2)

    # Leakage-free binary churn label: 1 if zero orders in future 91-day horizon
    retained_ids = set(future_df["CustomerID"].unique())
    feat["IsChurned"] = (~feat["CustomerID"].isin(retained_ids)).astype(int)

    feat["Monetary"] = np.round(feat["Monetary"], 2)
    feat["AvgDiscountPct"] = np.round(feat["AvgDiscountPct"], 4)
    feat["WeekendShare"] = np.round(feat["WeekendShare"], 4)

    feat = feat.sort_values("CustomerID").reset_index(drop=True)
    feat.to_csv(output_path, index=False)
    return feat


if __name__ == "__main__":
    features = build_customer_features()
    print(f"Engineered {len(features):,} customers | Churn rate: {features['IsChurned'].mean():.2%}")
