"""Automated verification tests for RetailPulse data, models, metrics, and outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from src.config import (
    CLEAN_DATA_PATH,
    COHORT_RETENTION_PATH,
    CUSTOMER_FEATURES_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    MONTHLY_REVENUE_PATH,
    NOTEBOOKS_DIR,
    RAW_DATA_PATH,
    REPORTS_DIR,
    REVENUE_FORECAST_PATH,
    RFM_SEGMENTS_PATH,
)


def test_dataset_scale_and_cleaning() -> None:
    """Verify raw dataset >10,000 rows and clean dataset has zero missing values."""
    raw = pd.read_csv(RAW_DATA_PATH)
    clean = pd.read_csv(CLEAN_DATA_PATH)
    assert len(raw) >= 10_000, f"Expected >=10,000 raw rows, got {len(raw)}"
    assert len(clean) >= 10_000, f"Expected >=10,000 clean rows, got {len(clean)}"
    assert clean.isna().sum().sum() == 0, "Cleaned dataset still contains missing values"
    assert (clean["Quantity"] > 0).all()
    assert (clean["UnitPrice"] > 0).all()


def test_segmentation_justification_and_profiles() -> None:
    """Verify K=4 segmentation sweep, silhouette justification, and 4 business profiles."""
    with open(MODELS_DIR / "kmeans_k_evaluation.json", "r", encoding="utf-8") as f:
        seg = json.load(f)
    assert seg["optimal_k"] == 4
    assert len(seg["k_sweep"]) >= 6
    assert seg["final_silhouette"] > 0.30

    profiles = pd.read_csv(RFM_SEGMENTS_PATH)
    assert len(profiles) == 4
    assert set(profiles["SegmentName"]) == {"Champions", "Potential Loyalists", "At-Risk", "Hibernating"}


def test_churn_heldout_auc_and_shap() -> None:
    """Verify held-out test ROC-AUC exceeds 0.80 and SHAP outputs exist."""
    with open(MODELS_DIR / "churn_model_metrics.json", "r", encoding="utf-8") as f:
        churn = json.load(f)
    champ = churn["champion_model"]
    test_auc = churn["candidates"][champ]["test_roc_auc"]
    assert test_auc > 0.80, f"Held-out test ROC-AUC {test_auc:.4f} did not exceed 0.80"
    assert len(churn["top_shap_features"]) >= 10
    assert (MODELS_DIR / "churn_classifier.pkl").exists()
    assert (FIGURES_DIR / "churn_shap_beeswarm.png").exists()
    assert (FIGURES_DIR / "churn_shap_waterfall.png").exists()


def test_forecasting_and_cohorts_and_deliverables() -> None:
    """Verify 3-month SARIMA forecast with CIs, cohorts, hypothesis tests, notebooks, and PDF."""
    monthly = pd.read_csv(MONTHLY_REVENUE_PATH)
    fc = pd.read_csv(REVENUE_FORECAST_PATH)
    assert len(monthly) >= 24
    assert len(fc) == 3
    assert (fc["Lower95"] <= fc["ForecastRevenue"]).all()
    assert (fc["ForecastRevenue"] <= fc["Upper95"]).all()
    assert (MODELS_DIR / "sarima_forecast_model.pkl").exists()

    ret = pd.read_csv(COHORT_RETENTION_PATH, index_col=0)
    assert ret.shape[0] >= 12

    with open(MODELS_DIR / "hypothesis_tests.json", "r", encoding="utf-8") as f:
        hyp = json.load(f)
    assert len(hyp) >= 3
    for val in hyp.values():
        assert "null_hypothesis" in val and "statistic" in val and "p_value" in val

    cust = pd.read_csv(CUSTOMER_FEATURES_PATH)
    assert {"ClusterID", "SegmentName", "IsChurned", "ChurnProbability"}.issubset(cust.columns)

    for nb_name in (
        "01_eda.ipynb",
        "02_feature_engineering.ipynb",
        "03_customer_segmentation.ipynb",
        "04_churn_prediction.ipynb",
        "05_revenue_forecasting.ipynb",
        "06_cohort_analysis.ipynb",
    ):
        assert (NOTEBOOKS_DIR / nb_name).exists(), f"Missing notebook {nb_name}"

    assert (REPORTS_DIR / "RetailPulse_Executive_BI_Report.pdf").exists()


def test_streamlit_app_renders_cleanly() -> None:
    """Verify the Streamlit BI dashboard initializes, caches data, and renders without exceptions."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
    assert len(at.tabs) == 5
