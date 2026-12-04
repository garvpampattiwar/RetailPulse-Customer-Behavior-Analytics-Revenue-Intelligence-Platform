"""Data validation, audit, cleaning, and EDA summary utilities for RetailPulse."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import CLEAN_DATA_PATH, RAW_DATA_PATH, ensure_directories

EXPECTED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Category",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "DiscountPct",
    "CustomerID",
    "Country",
    "Channel",
    "PaymentMethod",
    "TotalAmount",
]


@dataclass
class CleaningReport:
    """Structured summary of data quality audit and cleaning transformations."""

    raw_rows: int
    duplicate_rows_removed: int
    cancelled_rows_removed: int
    non_positive_price_removed: int
    missing_values_before: dict[str, int]
    missing_values_after: dict[str, int]
    outliers_capped_qty: int
    outliers_capped_price: int
    qty_cap_threshold: float
    price_cap_threshold: float
    clean_rows: int
    registered_customer_rows: int
    guest_rows: int

    def to_dict(self) -> dict[str, Any]:
        """Convert cleaning report into a JSON-serializable dictionary."""
        return {
            "raw_rows": self.raw_rows,
            "duplicate_rows_removed": self.duplicate_rows_removed,
            "cancelled_rows_removed": self.cancelled_rows_removed,
            "non_positive_price_removed": self.non_positive_price_removed,
            "missing_values_before": self.missing_values_before,
            "missing_values_after": self.missing_values_after,
            "outliers_capped_qty": self.outliers_capped_qty,
            "outliers_capped_price": self.outliers_capped_price,
            "qty_cap_threshold": self.qty_cap_threshold,
            "price_cap_threshold": self.price_cap_threshold,
            "clean_rows": self.clean_rows,
            "registered_customer_rows": self.registered_customer_rows,
            "guest_rows": self.guest_rows,
        }


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Verify that the raw transaction DataFrame contains all expected columns.

    Args:
        df: Raw transaction DataFrame loaded from CSV.

    Raises:
        ValueError: If any expected column is missing.
    """
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Raw dataset missing required schema columns: {missing}")


def _map_season(month: int) -> str:
    """Map calendar month number to retail season."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def clean_transactions(
    raw_path: Path = RAW_DATA_PATH,
    clean_path: Path = CLEAN_DATA_PATH,
) -> tuple[pd.DataFrame, CleaningReport, pd.DataFrame]:
    """Run the full data audit and cleaning pipeline on raw retail transactions.

    Steps:
        1. Schema validation & missing-value audit.
        2. Exact duplicate removal.
        3. String normalization (Country, Channel, Category).
        4. Missing value imputation (Description by SKU mode, PaymentMethod by Channel mode,
           CustomerID tagged as 'GUEST-UNKNOWN' while preserving registered flag).
        5. Separate cancelled/returned transactions (for customer cancellation rate) and
           retain valid positive net sales rows.
        6. Winsorize extreme Quantity and UnitPrice outliers at the 99.5th percentile.
        7. Recompute TotalAmount and derive temporal features.

    Args:
        raw_path: Path to raw transactions CSV.
        clean_path: Output path for cleaned transactions CSV.

    Returns:
        Tuple of (cleaned DataFrame, CleaningReport, pre-clean cancellation DataFrame).
    """
    ensure_directories()
    df_raw = pd.read_csv(raw_path)
    validate_raw_schema(df_raw)

    raw_rows = len(df_raw)
    missing_before = {col: int(df_raw[col].isna().sum()) for col in df_raw.columns}

    # 1. Exact duplicate removal
    df = df_raw.drop_duplicates().copy()
    dup_removed = raw_rows - len(df)

    # 2. Data type & text normalization
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"]).copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Country"] = df["Country"].astype(str).str.strip().str.title()
    df["Channel"] = df["Channel"].astype(str).str.strip().str.title()
    df["Category"] = df["Category"].astype(str).str.strip()

    # 3. Missing value imputation
    sku_desc_map = (
        df.dropna(subset=["Description"])
        .groupby("StockCode")["Description"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown SKU")
        .to_dict()
    )
    df["Description"] = df["Description"].fillna(df["StockCode"].map(sku_desc_map)).fillna("Unknown SKU")

    channel_pay_map = (
        df.dropna(subset=["PaymentMethod"])
        .groupby("Channel")["PaymentMethod"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "Credit Card")
        .to_dict()
    )
    df["PaymentMethod"] = df["PaymentMethod"].fillna(df["Channel"].map(channel_pay_map)).fillna("Credit Card")

    df["IsRegisteredCustomer"] = df["CustomerID"].notna()
    df["CustomerID"] = df["CustomerID"].fillna("GUEST-UNKNOWN").astype(str).str.strip()

    # 4. Identify cancellations / returns prior to filtering
    df["IsCancelled"] = df["InvoiceNo"].str.startswith("C") | (df["Quantity"] <= 0)
    cancellations_df = df[df["IsCancelled"]].copy()
    cancelled_removed = int(df["IsCancelled"].sum())

    df = df[~df["IsCancelled"]].copy()

    non_pos_price_mask = df["UnitPrice"] <= 0
    non_pos_price_removed = int(non_pos_price_mask.sum())
    df = df[~non_pos_price_mask].copy()

    # 5. Outlier winsorization at 99.5th percentile
    qty_cap = float(np.quantile(df["Quantity"], 0.995))
    price_cap = float(np.quantile(df["UnitPrice"], 0.995))

    qty_outlier_mask = df["Quantity"] > qty_cap
    price_outlier_mask = df["UnitPrice"] > price_cap
    outliers_qty = int(qty_outlier_mask.sum())
    outliers_price = int(price_outlier_mask.sum())

    df["WasOutlierCapped"] = qty_outlier_mask | price_outlier_mask
    df["Quantity"] = df["Quantity"].clip(upper=int(round(qty_cap)))
    df["UnitPrice"] = df["UnitPrice"].clip(upper=round(price_cap, 2))
    df["DiscountPct"] = df["DiscountPct"].clip(lower=0.0, upper=0.5)
    df["TotalAmount"] = np.round(df["Quantity"] * df["UnitPrice"] * (1.0 - df["DiscountPct"]), 2)

    # 6. Temporal & calendar feature enrichment
    df["InvoiceYear"] = df["InvoiceDate"].dt.year
    df["InvoiceMonth"] = df["InvoiceDate"].dt.month
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()
    df["IsWeekend"] = df["InvoiceDate"].dt.dayofweek >= 5
    df["Quarter"] = df["InvoiceDate"].dt.to_period("Q").astype(str)
    df["Season"] = df["InvoiceMonth"].map(_map_season)

    df = df.drop(columns=["IsCancelled"]).sort_values(["InvoiceDate", "InvoiceNo", "StockCode"]).reset_index(drop=True)
    missing_after = {col: int(df[col].isna().sum()) for col in df.columns}

    df.to_csv(clean_path, index=False)

    report = CleaningReport(
        raw_rows=raw_rows,
        duplicate_rows_removed=dup_removed,
        cancelled_rows_removed=cancelled_removed,
        non_positive_price_removed=non_pos_price_removed,
        missing_values_before=missing_before,
        missing_values_after=missing_after,
        outliers_capped_qty=outliers_qty,
        outliers_capped_price=outliers_price,
        qty_cap_threshold=round(qty_cap, 2),
        price_cap_threshold=round(price_cap, 2),
        clean_rows=len(df),
        registered_customer_rows=int(df["IsRegisteredCustomer"].sum()),
        guest_rows=int((~df["IsRegisteredCustomer"]).sum()),
    )
    return df, report, cancellations_df


if __name__ == "__main__":
    cleaned, rep, _ = clean_transactions()
    print(f"Cleaned rows: {len(cleaned):,} (removed {rep.duplicate_rows_removed} dups, {rep.cancelled_rows_removed} cancellations)")
