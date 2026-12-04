"""End-to-end reproducible orchestration runner for RetailPulse."""

from __future__ import annotations

import argparse

from src.churn_model import train_and_evaluate_churn
from src.cohort_analysis import run_cohort_and_hypothesis_analysis
from src.config import RAW_DATA_PATH, ensure_directories
from src.data_cleaning import clean_transactions
from src.data_generator import generate_retail_dataset
from src.eda_plots import generate_eda_artifacts
from src.feature_engineering import build_customer_features
from src.forecasting import run_revenue_forecasting
from src.segmentation import run_segmentation


def run_all(regenerate_raw: bool = False, log_mlflow: bool = True) -> None:
    """Execute the full RetailPulse data science pipeline in deterministic order."""
    ensure_directories()
    if regenerate_raw or not RAW_DATA_PATH.exists():
        print("[1/7] Generating raw retail transactions dataset...")
        generate_retail_dataset()
    else:
        print(f"[1/7] Using existing raw dataset at {RAW_DATA_PATH}")

    print("[2/7] Auditing & cleaning transaction dataset...")
    clean_df, report, cancellations_df = clean_transactions()
    print(f"      Clean rows: {report.clean_rows:,} | Duplicates removed: {report.duplicate_rows_removed:,} | Cancellations removed: {report.cancelled_rows_removed:,}")

    print("[3/7] Engineering RFM, CLV, and leakage-free churn features...")
    cust_df = build_customer_features(clean_df=clean_df, cancellations_df=cancellations_df)
    print(f"      Customers: {len(cust_df):,} | Pre-cutoff churn rate: {cust_df['IsChurned'].mean():.2%}")

    print("[4/7] Running K-Means RFM customer segmentation...")
    seg_res = run_segmentation(log_mlflow=log_mlflow)
    print(f"      K={seg_res['optimal_k']} | Silhouette={seg_res['silhouette_score']:.4f}")

    print("[5/7] Training & explaining churn prediction models (RF vs XGBoost + SHAP)...")
    churn_res = train_and_evaluate_churn(log_mlflow=log_mlflow)
    champ = churn_res["champion_model"]
    cm = churn_res["candidates"][champ]
    print(f"      Champion: {champ} | Held-out Test ROC-AUC={cm['test_roc_auc']:.4f} | F1={cm['test_f1']:.4f}")

    print("[6/7] Fitting SARIMA monthly revenue forecast (3-month horizon)...")
    fc_res = run_revenue_forecasting(log_mlflow=log_mlflow)
    print(f"      SARIMA {fc_res['order']}x{fc_res['seasonal_order']} | Holdout MAPE={fc_res['holdout_mape_pct']:.2f}%")

    print("[7/7] Running cohort retention, AOV lifecycle, hypothesis tests, and EDA visuals...")
    cohort_res = run_cohort_and_hypothesis_analysis()
    kpis = generate_eda_artifacts(cleaning_report=report)
    print(f"      Cohorts: {cohort_res['n_cohorts']} | Net Revenue: ${kpis['total_net_revenue']:,.2f}")
    print("Pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full RetailPulse pipeline.")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate raw synthetic dataset.")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging.")
    args = parser.parse_args()
    run_all(regenerate_raw=args.regenerate, log_mlflow=not args.no_mlflow)
