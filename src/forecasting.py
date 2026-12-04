"""Monthly revenue time series construction, SARIMA forecasting, and MLflow logging."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from src.config import (
    CLEAN_DATA_PATH,
    DATA_SOURCE_ANNOTATION,
    FIGURES_DIR,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    MONTHLY_REVENUE_PATH,
    RANDOM_STATE,
    REVENUE_FORECAST_PATH,
    ensure_directories,
)


def build_monthly_revenue_series(clean_path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    """Aggregate cleaned transactions into a continuous monthly revenue time series."""
    df = pd.read_csv(clean_path, parse_dates=["InvoiceDate"])
    df["MonthStart"] = df["InvoiceDate"].dt.to_period("M").dt.to_timestamp()

    invoice_df = (
        df.groupby(["MonthStart", "InvoiceNo"], as_index=False)
        .agg(InvoiceRevenue=("TotalAmount", "sum"), CustomerID=("CustomerID", "first"))
    )

    monthly = (
        invoice_df.groupby("MonthStart", as_index=False)
        .agg(
            Revenue=("InvoiceRevenue", "sum"),
            OrderCount=("InvoiceNo", "nunique"),
            ActiveCustomers=("CustomerID", "nunique"),
        )
        .sort_values("MonthStart")
        .reset_index(drop=True)
    )
    monthly["AOV"] = np.round(monthly["Revenue"] / monthly["OrderCount"], 2)
    monthly["Revenue"] = np.round(monthly["Revenue"], 2)
    monthly["YearMonth"] = monthly["MonthStart"].dt.strftime("%Y-%m")
    return monthly


def _select_best_sarima(ts: pd.Series) -> tuple[tuple[int, int, int], tuple[int, int, int, int], Any]:
    """Select optimal SARIMA orders by minimizing AIC across compact retail candidate grid."""
    candidate_orders = [
        ((1, 1, 1), (1, 1, 0, 12)),
        ((0, 1, 1), (0, 1, 1, 12)),
        ((1, 1, 0), (1, 1, 0, 12)),
        ((1, 1, 1), (0, 1, 1, 12)),
        ((0, 1, 1), (1, 0, 0, 12)),
        ((1, 1, 0), (0, 1, 0, 12)),
    ]
    best_aic = float("inf")
    best_cfg = candidate_orders[0]
    best_fit = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order, s_order in candidate_orders:
            try:
                model = SARIMAX(
                    ts,
                    order=order,
                    seasonal_order=s_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fit = model.fit(disp=False)
                if np.isfinite(fit.aic) and fit.aic < best_aic:
                    best_aic = float(fit.aic)
                    best_cfg = (order, s_order)
                    best_fit = fit
            except Exception:
                continue

    if best_fit is None:
        model = SARIMAX(
            ts,
            order=(1, 1, 0),
            seasonal_order=(0, 1, 0, 12),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        best_fit = model.fit(disp=False)
        best_cfg = ((1, 1, 0), (0, 1, 0, 12))

    return best_cfg[0], best_cfg[1], best_fit


def run_revenue_forecasting(
    clean_path: Path = CLEAN_DATA_PATH,
    horizon_months: int = 3,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Fit SARIMA revenue forecasting model, validate on 3-month holdout, and forecast forward.

    Args:
        clean_path: Path to cleaned retail transactions CSV.
        horizon_months: Number of future months to forecast (default 3).
        log_mlflow: Whether to log SARIMA parameters, metrics, and artifacts to MLflow.

    Returns:
        Dictionary containing validation metrics, ADF stationarity result, and 3-month forecast.
    """
    ensure_directories()
    monthly = build_monthly_revenue_series(clean_path)
    monthly.to_csv(MONTHLY_REVENUE_PATH, index=False)

    ts = pd.Series(monthly["Revenue"].values, index=pd.DatetimeIndex(monthly["MonthStart"], freq="MS"))

    # Stationarity test (ADF on raw and first-differenced series)
    adf_raw = adfuller(ts, result_object=False)
    adf_diff = adfuller(ts.diff().dropna(), result_object=False)

    # Seasonal decomposition plot (period=12)
    decomp = seasonal_decompose(ts, model="multiplicative", period=12)
    sns.set_theme(style="whitegrid")
    fig_dec, axes = plt.subplots(4, 1, figsize=(12, 8.5), sharex=True)
    components = [
        (decomp.observed, "Observed Monthly Revenue (USD)", "#1B365D"),
        (decomp.trend, "Underlying Trend Component", "#008080"),
        (decomp.seasonal, "Seasonal Multiplier (12-Month Cycle)", "#E69F00"),
        (decomp.resid, "Irregular / Residual Component", "#6C757D"),
    ]
    for ax, (series, title, col) in zip(axes, components):
        ax.plot(series.index, series.values, color=col, linewidth=2.0)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Value")
    axes[-1].set_xlabel("Month")
    fig_dec.suptitle("Monthly Revenue Multiplicative Seasonal Decomposition", fontsize=13.5, fontweight="bold", y=1.01)
    fig_dec.text(0.5, -0.02, DATA_SOURCE_ANNOTATION, ha="center", fontsize=8.5, color="#555555")
    plt.tight_layout()
    decomp_fig_path = FIGURES_DIR / "revenue_decomposition.png"
    fig_dec.savefig(decomp_fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig_dec)

    # 3-month holdout backtest to validate out-of-sample forecast accuracy
    train_ts = ts.iloc[:-horizon_months]
    val_ts = ts.iloc[-horizon_months:]
    order, seasonal_order, val_fit = _select_best_sarima(train_ts)
    val_pred = val_fit.get_forecast(steps=horizon_months).predicted_mean

    val_mae = float(np.mean(np.abs(val_ts.values - val_pred.values)))
    val_rmse = float(np.sqrt(np.mean((val_ts.values - val_pred.values) ** 2)))
    val_mape = float(np.mean(np.abs((val_ts.values - val_pred.values) / np.maximum(val_ts.values, 1.0))) * 100.0)

    # Refit selected SARIMA specification on full 30-month series for forward 3-month forecast
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full_model = SARIMAX(
            ts,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        full_fit = full_model.fit(disp=False)

    fc_res = full_fit.get_forecast(steps=horizon_months)
    fc_mean = fc_res.predicted_mean
    ci_95 = fc_res.conf_int(alpha=0.05)
    ci_80 = fc_res.conf_int(alpha=0.20)

    forecast_df = pd.DataFrame(
        {
            "MonthStart": fc_mean.index,
            "YearMonth": fc_mean.index.strftime("%Y-%m"),
            "ForecastRevenue": np.round(fc_mean.values, 2),
            "Lower80": np.round(np.maximum(ci_80.iloc[:, 0].values, 0.0), 2),
            "Upper80": np.round(ci_80.iloc[:, 1].values, 2),
            "Lower95": np.round(np.maximum(ci_95.iloc[:, 0].values, 0.0), 2),
            "Upper95": np.round(ci_95.iloc[:, 1].values, 2),
        }
    )
    forecast_df.to_csv(REVENUE_FORECAST_PATH, index=False)

    # Serialize SARIMA model & metadata
    model_path = MODELS_DIR / "sarima_forecast_model.pkl"
    joblib.dump(full_fit, model_path)

    metadata = {
        "model_type": "SARIMA",
        "order": list(order),
        "seasonal_order": list(seasonal_order),
        "aic": round(float(full_fit.aic), 2),
        "bic": round(float(full_fit.bic), 2),
        "adf_raw_stat": round(float(adf_raw[0]), 4),
        "adf_raw_pvalue": round(float(adf_raw[1]), 4),
        "adf_diff1_stat": round(float(adf_diff[0]), 4),
        "adf_diff1_pvalue": round(float(adf_diff[1]), 4),
        "holdout_months": horizon_months,
        "holdout_mae": round(val_mae, 2),
        "holdout_rmse": round(val_rmse, 2),
        "holdout_mape_pct": round(val_mape, 2),
        "random_state": RANDOM_STATE,
        "forecast": forecast_df.assign(MonthStart=forecast_df["MonthStart"].astype(str)).to_dict(orient="records"),
    }
    meta_path = MODELS_DIR / "sarima_forecast_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Plot historical + 3-month forecast with 80% & 95% confidence bands
    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    ax.plot(ts.index, ts.values, marker="o", linewidth=2.3, color="#1B365D", label="Historical Monthly Revenue")
    # Connect last actual point to first forecast for continuous visual
    fc_x = pd.DatetimeIndex([ts.index[-1]]).append(forecast_df["MonthStart"].pipe(pd.DatetimeIndex))
    fc_y = np.concatenate([[ts.values[-1]], forecast_df["ForecastRevenue"].values])
    ax.plot(fc_x, fc_y, marker="D", linestyle="--", linewidth=2.4, color="#C8102E", label="SARIMA 3-Month Forecast")
    ax.fill_between(
        forecast_df["MonthStart"],
        forecast_df["Lower95"],
        forecast_df["Upper95"],
        color="#C8102E",
        alpha=0.14,
        label="95% Confidence Interval",
    )
    ax.fill_between(
        forecast_df["MonthStart"],
        forecast_df["Lower80"],
        forecast_df["Upper80"],
        color="#C8102E",
        alpha=0.25,
        label="80% Confidence Interval",
    )
    for _, row in forecast_df.iterrows():
        ax.annotate(
            f"${row['ForecastRevenue']:,.0f}",
            xy=(row["MonthStart"], row["ForecastRevenue"]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#8B0000",
        )

    ax.set_title(
        f"Monthly Revenue & 3-Month SARIMA{order}x{seasonal_order} Forecast (Holdout MAPE={val_mape:.1f}%)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Net Monthly Revenue (USD)")
    ax.legend(loc="upper left")
    fig.text(0.5, -0.03, DATA_SOURCE_ANNOTATION, ha="center", fontsize=9, color="#555555")
    plt.tight_layout()
    fc_fig_path = FIGURES_DIR / "revenue_forecast_sarima.png"
    fig.savefig(fc_fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    if log_mlflow:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("RetailPulse_Revenue_Forecasting")
        with mlflow.start_run(run_name=f"SARIMA_{order}_{seasonal_order}"):
            mlflow.log_params(
                {
                    "order": str(order),
                    "seasonal_order": str(seasonal_order),
                    "horizon_months": horizon_months,
                    "training_months": len(ts),
                }
            )
            mlflow.log_metrics(
                {
                    "aic": float(full_fit.aic),
                    "bic": float(full_fit.bic),
                    "holdout_mae": val_mae,
                    "holdout_rmse": val_rmse,
                    "holdout_mape_pct": val_mape,
                    "adf_diff1_pvalue": float(adf_diff[1]),
                }
            )
            mlflow.log_artifact(str(model_path), artifact_path="models")
            mlflow.log_artifact(str(meta_path), artifact_path="metrics")
            mlflow.log_artifact(str(fc_fig_path), artifact_path="figures")
            mlflow.log_artifact(str(decomp_fig_path), artifact_path="figures")

    return metadata


if __name__ == "__main__":
    res = run_revenue_forecasting()
    print(f"SARIMA {res['order']}x{res['seasonal_order']} | Holdout MAPE={res['holdout_mape_pct']:.2f}%")
    for row in res["forecast"]:
        print(f"  {row['YearMonth']}: ${row['ForecastRevenue']:,.2f} (95% CI: ${row['Lower95']:,.2f} - ${row['Upper95']:,.2f})")
