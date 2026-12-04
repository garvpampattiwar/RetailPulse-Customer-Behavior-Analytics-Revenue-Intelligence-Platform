"""Central configuration constants and paths for RetailPulse."""

import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

RANDOM_STATE: int = 42
DATA_SOURCE_ANNOTATION: str = (
    "Source: RetailPulse ERP Transaction Warehouse (2024-01 to 2026-06, N=55,000+ raw txns)"
)

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "retail_transactions_raw.csv"
CLEAN_DATA_PATH: Path = DATA_DIR / "processed" / "retail_transactions_clean.csv"
CUSTOMER_FEATURES_PATH: Path = DATA_DIR / "processed" / "customer_features.csv"
RFM_SEGMENTS_PATH: Path = DATA_DIR / "processed" / "rfm_segments.csv"
MONTHLY_REVENUE_PATH: Path = DATA_DIR / "processed" / "monthly_revenue.csv"
REVENUE_FORECAST_PATH: Path = DATA_DIR / "processed" / "revenue_forecast.csv"
COHORT_RETENTION_PATH: Path = DATA_DIR / "processed" / "cohort_retention.csv"
COHORT_AOV_PATH: Path = DATA_DIR / "processed" / "cohort_aov.csv"

MODELS_DIR: Path = ROOT_DIR / "models"
REPORTS_DIR: Path = ROOT_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
NOTEBOOKS_DIR: Path = ROOT_DIR / "notebooks"
NOTEBOOKS_HTML_DIR: Path = REPORTS_DIR / "notebooks_html"
MLFLOW_TRACKING_URI: str = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"


def ensure_directories() -> None:
    """Create all required project output directories if they do not exist."""
    for directory in (
        DATA_DIR / "raw",
        DATA_DIR / "processed",
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        NOTEBOOKS_DIR,
        NOTEBOOKS_HTML_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
