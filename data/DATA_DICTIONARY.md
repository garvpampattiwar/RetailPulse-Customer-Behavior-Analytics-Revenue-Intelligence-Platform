# RetailPulse Data Dictionary

This document defines the schema, business semantics, data quality rules, and engineered features across all datasets in the **RetailPulse** platform.

---

## 1. Raw Transaction Dataset (`data/raw/retail_transactions_raw.csv`)

**Grain**: One line item per invoice SKU. Covers `2024-01-01` through `2026-06-30` (30 months).

| Column | Type | Nullable | Description | Quality / Cleaning Rule |
|---|---|---|---|---|
| `InvoiceNo` | `string` | No | Unique invoice identifier (`INV-XXXXXX`). Prefix `C` denotes a cancelled/returned invoice (`CINV-XXXXXX`). | Flag `IsCancelled = InvoiceNo.startswith("C")`; exclude cancellations from net sales KPIs while retaining cancellation rate per customer. |
| `StockCode` | `string` | No | Unique product SKU (`SKU-XXXX`). | Validate against active product catalog. |
| `Description` | `string` | Yes (~1.0%) | Human-readable product name. | Impute missing values using SKU mode lookup from `StockCode`. |
| `Category` | `string` | No | Product category (7 categories: Electronics, Home & Office, Apparel, Beauty & Care, Sports & Outdoors, Gourmet Pantry, Books & Media). | Standardize whitespace & title-case. |
| `Quantity` | `int64` | No | Units purchased (negative for returns/cancellations). | Remove negative values for valid sales; cap positive extreme outliers at 99.5th percentile (`Quantity`). |
| `InvoiceDate` | `datetime` | No | Transaction timestamp (`YYYY-MM-DD HH:MM:SS`). | Parse to `datetime64[ns]`; derive temporal dimensions. |
| `UnitPrice` | `float64` | No | Unit price in USD prior to discount. | Must be `> 0`; cap extreme outliers at 99.5th percentile (`UnitPrice`). |
| `DiscountPct` | `float64` | No | Fractional discount applied (`0.00` to `0.35`). | Clip to `[0.0, 0.5]`. |
| `CustomerID` | `string` | Yes (~3.5%) | Unique customer identifier (`CUST-XXXXX`). Missing for guest checkouts. | Impute guest checkouts as `"GUEST-UNKNOWN"` for revenue totals; exclude from customer-level RFM/Churn/Cohort modeling. |
| `Country` | `string` | No | Customer billing country (6 markets). | Strip whitespace & normalize to Title Case. |
| `Channel` | `string` | No | Sales channel (`Web Store`, `Mobile App`, `Marketplace`). | Strip whitespace & normalize to Title Case. |
| `PaymentMethod` | `string` | Yes (~0.8%) | Payment instrument (`Credit Card`, `PayPal`, `Apple Pay`, `Debit Card`, `Bank Transfer`). | Impute missing values with channel-level mode. |
| `TotalAmount` | `float64` | No | Net line revenue (`Quantity * UnitPrice * (1 - DiscountPct)`). | Recompute after outlier capping to preserve accounting consistency. |

---

## 2. Cleaned Transaction Dataset (`data/processed/retail_transactions_clean.csv`)

All rows from the raw file after deduplication, schema normalization, missing value imputation, cancellation filtering (`Quantity > 0` and `~IsCancelled`), and 99.5th percentile winsorization on `Quantity` and `UnitPrice`. Includes derived columns:

| Column | Type | Description |
|---|---|---|
| `InvoiceYear` | `int` | Calendar year (`2024`–`2026`). |
| `InvoiceMonth` | `int` | Calendar month (`1`–`12`). |
| `YearMonth` | `string` | `YYYY-MM` period key for time-series & cohorts. |
| `DayOfWeek` | `string` | Weekday name (`Monday`–`Sunday`). |
| `IsWeekend` | `bool` | `True` if Saturday or Sunday. |
| `Quarter` | `string` | Fiscal quarter (`2024Q1`–`2026Q2`). |
| `Season` | `string` | Meteorological/retail season (`Winter`, `Spring`, `Summer`, `Autumn`). |
| `IsRegisteredCustomer` | `bool` | `True` if `CustomerID` is a registered account (not guest). |
| `WasOutlierCapped` | `bool` | `True` if `Quantity` or `UnitPrice` was winsorized at 99.5th percentile. |

---

## 3. Customer-Level Features & Models (`data/processed/customer_features.csv`)

**Grain**: One row per registered customer active prior to the churn observation cutoff (`2026-03-31`).

| Column | Type | Description |
|---|---|---|
| `CustomerID` | `string` | Primary customer identifier. |
| `Recency` | `int` | Days since last purchase as of `2026-03-31`. |
| `Frequency` | `int` | Count of distinct valid invoices prior to `2026-03-31`. |
| `Monetary` | `float` | Total net spend (USD) prior to `2026-03-31`. |
| `R_Score`, `F_Score`, `M_Score` | `int` | Quintile scores (`1`–`5`, where `5` is best: lowest Recency, highest Frequency/Monetary). |
| `RFM_Score` | `int` | Composite sum `R_Score + F_Score + M_Score` (`3`–`15`). |
| `TenureDays` | `int` | Days between first purchase and `2026-03-31`. |
| `AvgOrderValue` | `float` | `Monetary / Frequency` (USD). |
| `AvgBasketSize` | `float` | Mean units purchased per invoice. |
| `AvgInterPurchaseDays` | `float` | Mean gap in days between consecutive orders (`TenureDays / max(Frequency - 1, 1)`). |
| `Recent90dSpend` | `float` | Total spend in `[2026-01-01, 2026-03-31]`. |
| `Prior90dSpend` | `float` | Total spend in `[2025-10-03, 2025-12-31]`. |
| `SpendTrendRatio` | `float` | `(Recent90dSpend + 1) / (Prior90dSpend + 1)` — momentum indicator. |
| `Recent90dOrders` | `int` | Distinct orders in last 90 days before cutoff. |
| `CategoryDiversity` | `int` | Distinct product categories purchased (`1`–`7`). |
| `SkuDiversity` | `int` | Distinct SKUs purchased. |
| `AvgDiscountPct` | `float` | Average discount rate received across line items. |
| `WeekendShare` | `float` | Fraction of orders placed on weekends. |
| `CancellationRate` | `float` | Historical ratio of cancelled lines to total lines for this customer prior to cutoff. |
| `PrimaryChannel` | `string` | Most frequently used sales channel (`Web Store`, `Mobile App`, `Marketplace`). |
| `PrimaryCountry` | `string` | Customer's primary market. |
| `EstimatedCLV_12M` | `float` | Projected 12-month Customer Lifetime Value: `AOV * (Annualized Purchase Rate) * GrossMargin(0.35)`. |
| `ClusterID` | `int` | K-Means cluster assignment (`0`–`3`). |
| `SegmentName` | `string` | Business profile (`Champions`, `Loyal Core`, `At-Risk`, `Hibernating`). |
| `IsChurned` | `int` | **Binary target (`1` = churned, `0` = retained)**: `1` if zero purchases in `[2026-04-01, 2026-06-30]`. |
| `ChurnProbability` | `float` | Held-out / out-of-sample calibrated churn probability from the logged classifier. |
