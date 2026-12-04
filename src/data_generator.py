"""Deterministic synthetic retail transaction generator for RetailPulse.

Produces a realistic ~56,000+ row ERP retail transaction dataset spanning
2024-01-01 through 2026-06-30 with embedded seasonality, customer behavioral
archetypes, cohort dynamics, and realistic data quality issues for auditing.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import RANDOM_STATE, RAW_DATA_PATH, ensure_directories

CATALOG = [
    ("SKU-1001", "Wireless Noise-Canceling Headphones", "Electronics", 149.99),
    ("SKU-1002", "USB-C Fast Charging Hub", "Electronics", 39.99),
    ("SKU-1003", "Smart Fitness Watch Pro", "Electronics", 199.99),
    ("SKU-1004", "4K Webcam Studio", "Electronics", 89.99),
    ("SKU-1005", "Mechanical Gaming Keyboard", "Electronics", 119.99),
    ("SKU-2001", "Ergonomic Mesh Office Chair", "Home & Office", 249.00),
    ("SKU-2002", "LED Desk Lamp Touch Dimmer", "Home & Office", 42.50),
    ("SKU-2003", "Bamboo Monitor Stand Riser", "Home & Office", 54.00),
    ("SKU-2004", "Insulated Stainless Tumbler 32oz", "Home & Office", 28.00),
    ("SKU-2005", "Ceramic Pour-Over Coffee Set", "Home & Office", 46.00),
    ("SKU-3001", "Merino Wool Crewneck Sweater", "Apparel", 88.00),
    ("SKU-3002", "Tailored Stretch Chino Pants", "Apparel", 68.00),
    ("SKU-3003", "Waterproof Packable Rain Jacket", "Apparel", 115.00),
    ("SKU-3004", "Organic Cotton Oxford Shirt", "Apparel", 58.00),
    ("SKU-3005", "Performance Running Sneakers", "Apparel", 124.00),
    ("SKU-4001", "Vitamin C Brightening Serum", "Beauty & Care", 36.00),
    ("SKU-4002", "Hydrating Hyaluronic Moisturizer", "Beauty & Care", 32.00),
    ("SKU-4003", "Botanical Scalp & Hair Oil", "Beauty & Care", 29.50),
    ("SKU-4004", "Mineral Matte Sunscreen SPF50", "Beauty & Care", 24.00),
    ("SKU-5001", "Adjustable Dumbbell Pair 25lb", "Sports & Outdoors", 139.00),
    ("SKU-5002", "Non-Slip TPE Yoga Mat", "Sports & Outdoors", 38.00),
    ("SKU-5003", "Ultralight 35L Hiking Backpack", "Sports & Outdoors", 94.00),
    ("SKU-5004", "Carbon Fiber Trekking Poles", "Sports & Outdoors", 64.00),
    ("SKU-6001", "Artisan Dark Roast Beans 1kg", "Gourmet Pantry", 26.50),
    ("SKU-6002", "Cold-Pressed Extra Virgin Olive Oil", "Gourmet Pantry", 22.00),
    ("SKU-6003", "Matcha Ceremonial Tin 100g", "Gourmet Pantry", 34.00),
    ("SKU-6004", "Assorted Belgian Truffle Box", "Gourmet Pantry", 31.00),
    ("SKU-7001", "Hardcover Data Strategy Playbook", "Books & Media", 35.00),
    ("SKU-7002", "Fountain Pen & Leather Journal", "Books & Media", 48.00),
    ("SKU-7003", "Minimalist Brass Bookmark Set", "Books & Media", 18.50),
]

COUNTRIES = [
    ("United Kingdom", 0.44),
    ("United States", 0.24),
    ("Germany", 0.12),
    ("France", 0.08),
    ("Canada", 0.07),
    ("Australia", 0.05),
]

CHANNELS = ["Web Store", "Mobile App", "Marketplace"]
PAYMENT_METHODS = ["Credit Card", "PayPal", "Apple Pay", "Debit Card", "Bank Transfer"]

SEASONAL_MULTIPLIERS = {
    1: 0.84,
    2: 0.80,
    3: 0.91,
    4: 0.96,
    5: 1.00,
    6: 1.04,
    7: 0.98,
    8: 1.01,
    9: 1.09,
    10: 1.16,
    11: 1.38,
    12: 1.54,
}


def generate_retail_dataset(
    output_path: Path = RAW_DATA_PATH,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate and persist a realistic raw retail transaction CSV (>50k rows).

    Args:
        output_path: Destination CSV path for the raw transactions table.
        seed: Fixed random seed for deterministic reproduction.

    Returns:
        Generated raw transactions DataFrame prior to cleaning.
    """
    ensure_directories()
    rng = np.random.default_rng(seed)

    # 30-month horizon: 2024-01-01 to 2026-06-30
    start_date = pd.Timestamp("2024-01-01")
    end_date = pd.Timestamp("2026-06-30")
    months = pd.period_range("2024-01", "2026-06", freq="M")

    # Build 3,600 customers with realistic cohort entry months and archetypes
    n_customers = 3600
    archetypes = rng.choice(
        ["vip", "loyal", "at_risk", "occasional"],
        size=n_customers,
        p=[0.18, 0.32, 0.28, 0.22],
    )

    # Cohort acquisition distribution: larger base in early 2024, steady acquisition thereafter
    month_weights = np.array([3.2 if i < 3 else (1.4 if i < 9 else 0.85) for i in range(len(months))])
    month_weights = month_weights / month_weights.sum()
    cohort_indices = rng.choice(len(months), size=n_customers, p=month_weights)

    country_names = [c[0] for c in COUNTRIES]
    country_probs = [c[1] for c in COUNTRIES]
    cust_countries = rng.choice(country_names, size=n_customers, p=country_probs)

    # Archetype base parameters: (monthly_order_prob, mean_basket_items, churn_decay_rate, avg_discount)
    arch_params = {
        "vip": (0.56, 2.4, 0.015, 0.05),
        "loyal": (0.32, 1.9, 0.032, 0.08),
        "at_risk": (0.19, 1.5, 0.095, 0.14),
        "occasional": (0.12, 1.3, 0.180, 0.12),
    }

    # Pre-assign customers who experience an intentional slowdown in late 2025/2026
    # so churn dynamics correlate strongly with observable pre-cutoff behavior
    rows = []
    invoice_counter = 500000

    sku_codes = [c[0] for c in CATALOG]
    sku_desc = {c[0]: c[1] for c in CATALOG}
    sku_cat = {c[0]: c[2] for c in CATALOG}
    sku_price = {c[0]: c[3] for c in CATALOG}

    # Category affinity weights per archetype
    cat_list = ["Electronics", "Home & Office", "Apparel", "Beauty & Care", "Sports & Outdoors", "Gourmet Pantry", "Books & Media"]

    for cust_idx in range(n_customers):
        cust_id = f"CUST-{10000 + cust_idx}"
        arch = archetypes[cust_idx]
        base_prob, mean_lines, decay_rate, base_disc = arch_params[arch]
        entry_m_idx = cohort_indices[cust_idx]
        country = cust_countries[cust_idx]

        # Preferred channel & payment method per customer
        if arch == "vip":
            pref_channel = rng.choice(CHANNELS, p=[0.48, 0.42, 0.10])
        elif arch == "loyal":
            pref_channel = rng.choice(CHANNELS, p=[0.45, 0.35, 0.20])
        else:
            pref_channel = rng.choice(CHANNELS, p=[0.35, 0.25, 0.40])
        pref_payment = rng.choice(PAYMENT_METHODS, p=[0.38, 0.25, 0.16, 0.14, 0.07])

        # Individual heterogeneity
        cust_freq_mult = float(np.clip(rng.normal(1.0, 0.22), 0.45, 1.75))
        cust_spend_mult = float(np.clip(rng.normal(1.0, 0.25), 0.50, 1.90))
        # Latent disengagement month (for realistic churn trajectories)
        if arch in ("at_risk", "occasional"):
            disengage_after = int(rng.integers(2, 14))
        elif arch == "loyal":
            disengage_after = int(rng.integers(10, 32))
        else:
            disengage_after = int(rng.integers(18, 40))

        # First purchase guaranteed in entry month so cohort definition is exact
        for m_offset, m_idx in enumerate(range(entry_m_idx, len(months))):
            period = months[m_idx]
            cal_month = period.month
            seas_mult = SEASONAL_MULTIPLIERS[cal_month]
            growth_mult = 1.0 + 0.011 * m_idx

            if m_offset == 0:
                n_orders_month = 1
            else:
                # Probability drops sharply once customer passes disengagement threshold
                tenure_factor = np.exp(-decay_rate * m_offset)
                if m_offset >= disengage_after:
                    tenure_factor *= 0.14
                p_order = np.clip(
                    base_prob * cust_freq_mult * seas_mult * (0.95 + 0.008 * m_idx) * tenure_factor,
                    0.005,
                    0.88,
                )
                n_orders_month = int(rng.binomial(2, p_order))

            if n_orders_month == 0:
                continue

            days_in_month = period.days_in_month
            for _ in range(n_orders_month):
                invoice_counter += 1
                inv_no = f"INV-{invoice_counter}"
                day = int(rng.integers(1, days_in_month + 1))
                hour = int(rng.choice(np.arange(8, 23), p=np.array([2, 4, 6, 7, 8, 8, 7, 7, 7, 7, 8, 9, 8, 7, 5]) / 100.0))
                minute = int(rng.integers(0, 60))
                inv_dt = pd.Timestamp(year=period.year, month=period.month, day=day, hour=hour, minute=minute)
                if inv_dt < start_date or inv_dt > end_date:
                    continue

                # Determine number of line items in basket
                n_lines = int(np.clip(rng.poisson(mean_lines) + 1, 1, 6))
                chosen_skus = rng.choice(sku_codes, size=n_lines, replace=False)

                channel = pref_channel if rng.random() < 0.82 else str(rng.choice(CHANNELS))
                payment = pref_payment if rng.random() < 0.85 else str(rng.choice(PAYMENT_METHODS))

                for sku in chosen_skus:
                    base_price = sku_price[sku]
                    unit_price = round(base_price * float(rng.uniform(0.94, 1.08)) * (0.92 + 0.08 * cust_spend_mult), 2)
                    qty = int(np.clip(rng.poisson(1.4 if arch in ("vip", "loyal") else 0.9) + 1, 1, 10))
                    # Holiday/Q4 slight basket lift
                    if cal_month in (11, 12) and rng.random() < 0.35:
                        qty += 1

                    # Discount behavior (higher in Nov/Dec and for at-risk customers)
                    disc_prob = 0.38 if cal_month in (11, 12) else 0.22
                    if rng.random() < disc_prob:
                        disc_pct = float(np.round(np.clip(rng.normal(base_disc + 0.05, 0.05), 0.05, 0.35), 2))
                    else:
                        disc_pct = 0.0

                    # Scale unit price modestly with macro growth for realistic monthly revenue expansion
                    unit_price = round(unit_price * (1.0 + 0.005 * m_idx) * (0.98 if growth_mult < 1 else 1.0), 2)
                    total_amt = round(qty * unit_price * (1.0 - disc_pct), 2)

                    rows.append(
                        {
                            "InvoiceNo": inv_no,
                            "StockCode": sku,
                            "Description": sku_desc[sku],
                            "Category": sku_cat[sku],
                            "Quantity": qty,
                            "InvoiceDate": inv_dt.strftime("%Y-%m-%d %H:%M:%S"),
                            "UnitPrice": unit_price,
                            "DiscountPct": disc_pct,
                            "CustomerID": cust_id,
                            "Country": country,
                            "Channel": channel,
                            "PaymentMethod": payment,
                            "TotalAmount": total_amt,
                        }
                    )

    df = pd.DataFrame(rows)

    # Inject realistic ERP data quality anomalies (~7-8% combined, documented & cleaned in Day 2-3)
    n_total = len(df)

    # 1. Cancelled / returned orders (~2.3%)
    cancel_idx = rng.choice(n_total, size=int(0.023 * n_total), replace=False)
    df.loc[cancel_idx, "InvoiceNo"] = "C" + df.loc[cancel_idx, "InvoiceNo"].astype(str)
    df.loc[cancel_idx, "Quantity"] = -df.loc[cancel_idx, "Quantity"].abs()
    df.loc[cancel_idx, "TotalAmount"] = -df.loc[cancel_idx, "TotalAmount"].abs()

    # 2. Missing CustomerID (~3.5% guest checkouts)
    remaining_idx = np.setdiff1d(np.arange(n_total), cancel_idx)
    missing_cust_idx = rng.choice(remaining_idx, size=int(0.035 * n_total), replace=False)
    df.loc[missing_cust_idx, "CustomerID"] = np.nan

    # 3. Missing Description (~1.0%) and PaymentMethod (~0.8%)
    missing_desc_idx = rng.choice(n_total, size=int(0.010 * n_total), replace=False)
    df.loc[missing_desc_idx, "Description"] = np.nan
    missing_pay_idx = rng.choice(n_total, size=int(0.008 * n_total), replace=False)
    df.loc[missing_pay_idx, "PaymentMethod"] = np.nan

    # 4. Inconsistent casing / whitespace in Country and Channel (~1.5%)
    dirty_country_idx = rng.choice(n_total, size=int(0.012 * n_total), replace=False)
    df.loc[dirty_country_idx, "Country"] = df.loc[dirty_country_idx, "Country"].str.lower().apply(lambda s: f" {s} ")
    dirty_chan_idx = rng.choice(n_total, size=int(0.010 * n_total), replace=False)
    df.loc[dirty_chan_idx, "Channel"] = df.loc[dirty_chan_idx, "Channel"].str.upper()

    # 5. Extreme UnitPrice / Quantity outliers (~0.35%)
    valid_pos = np.setdiff1d(np.arange(n_total), cancel_idx)
    outlier_idx = rng.choice(valid_pos, size=int(0.0035 * n_total), replace=False)
    half = len(outlier_idx) // 2
    df.loc[outlier_idx[:half], "Quantity"] = rng.integers(80, 220, size=half)
    df.loc[outlier_idx[half:], "UnitPrice"] = np.round(rng.uniform(1200.0, 3800.0, size=len(outlier_idx) - half), 2)
    df.loc[outlier_idx, "TotalAmount"] = np.round(
        df.loc[outlier_idx, "Quantity"] * df.loc[outlier_idx, "UnitPrice"] * (1.0 - df.loc[outlier_idx, "DiscountPct"]),
        2,
    )

    # 6. Duplicate transaction lines (~0.8%)
    dup_idx = rng.choice(n_total, size=int(0.008 * n_total), replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    # Sort chronologically with deterministic tie-breaker
    df = df.sort_values(["InvoiceDate", "InvoiceNo", "StockCode"]).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generated = generate_retail_dataset()
    print(f"Generated {len(generated):,} raw transactions -> {RAW_DATA_PATH}")
