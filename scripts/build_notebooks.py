"""Programmatically builds the 6 reproducible RetailPulse Jupyter notebooks."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

from src.config import NOTEBOOKS_DIR, ensure_directories


def _md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def _code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


def _save_nb(cells: list[nbf.NotebookNode], filename: str) -> Path:
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
    path = NOTEBOOKS_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return path


def build_all_notebooks() -> list[Path]:
    """Create all 6 project notebooks in notebooks/."""
    ensure_directories()
    paths: list[Path] = []

    # ------------------------------------------------------------------
    # 01_eda.ipynb
    # ------------------------------------------------------------------
    nb1 = [
        _md(
            "# 01 — Exploratory Data Analysis & Data Cleaning Pipeline\n"
            "**Project:** RetailPulse — Customer Behavior Analytics & Revenue Intelligence Platform  \n"
            "**Objective:** Validate raw ERP retail transaction data, audit missing values and outliers, "
            "run deterministic cleaning, and compute 12+ distribution metrics, correlation heatmaps, and core business KPIs."
        ),
        _code(
            "import sys\n"
            "from pathlib import Path\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "sys.path.insert(0, str(ROOT))\n\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "from IPython.display import display, Image\n"
            "from src.config import RAW_DATA_PATH, CLEAN_DATA_PATH, FIGURES_DIR, RANDOM_STATE\n"
            "from src.data_cleaning import clean_transactions\n"
            "from src.eda_plots import generate_eda_artifacts\n\n"
            "print(f'Using RANDOM_STATE = {RANDOM_STATE}')"
        ),
        _code(
            "df_raw = pd.read_csv(RAW_DATA_PATH)\n"
            "print(f'Raw Shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns')\n"
            "display(df_raw.head(5))\n"
            "display(df_raw.isna().sum().to_frame('MissingCount').assign(MissingPct=lambda d: (d['MissingCount']/len(df_raw)*100).round(2)))"
        ),
        _code(
            "clean_df, report, cancellations_df = clean_transactions()\n"
            "print('Cleaning Audit Summary:')\n"
            "for k, v in report.to_dict().items():\n"
            "    if not isinstance(v, dict):\n"
            "        print(f'  {k}: {v}')\n"
            "display(clean_df.head(5))"
        ),
        _code(
            "kpis = generate_eda_artifacts(cleaning_report=report)\n"
            "print('Core Business KPIs:')\n"
            "for k in ['raw_transactions', 'clean_transactions', 'unique_invoices', 'registered_customers', 'total_net_revenue', 'overall_aov', 'avg_basket_units', 'top_category', 'top_country']:\n"
            "    print(f'  {k}: {kpis[k]}')"
        ),
        _md("### Visual Audit: Missing Values & Outlier Winsorization (99.5th Percentile)"),
        _code("display(Image(filename=str(FIGURES_DIR / 'eda_missing_and_outliers.png')))"),
        _md("### Distribution Analysis Across 12 Key Business & Customer Metrics"),
        _code("display(Image(filename=str(FIGURES_DIR / 'eda_12_metric_distributions.png')))"),
        _md("### Behavioral Correlation Matrix & Channel Revenue Performance"),
        _code("display(Image(filename=str(FIGURES_DIR / 'eda_correlation_and_kpis.png')))"),
    ]
    paths.append(_save_nb(nb1, "01_eda.ipynb"))

    # ------------------------------------------------------------------
    # 02_feature_engineering.ipynb
    # ------------------------------------------------------------------
    nb2 = [
        _md(
            "# 02 — Feature Engineering, RFM Scoring & Leakage-Free Churn Labeling\n"
            "**Project:** RetailPulse  \n"
            "**Objective:** Engineer customer-level RFM quintile scores, date-derived seasonality & weekend share features, "
            "12-month projected Customer Lifetime Value (CLV), spend momentum ratios, and a strictly leakage-free binary churn target."
        ),
        _code(
            "import sys\n"
            "from pathlib import Path\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "sys.path.insert(0, str(ROOT))\n\n"
            "import pandas as pd\n"
            "from IPython.display import display\n"
            "from src.config import CLEAN_DATA_PATH, CUSTOMER_FEATURES_PATH, RANDOM_STATE\n"
            "from src.feature_engineering import CHURN_CUTOFF_DATE, CHURN_HORIZON_END, build_customer_features\n\n"
            "print(f'Observation Cutoff: {CHURN_CUTOFF_DATE} | Outcome Horizon End: {CHURN_HORIZON_END} | Seed={RANDOM_STATE}')"
        ),
        _code(
            "clean_df = pd.read_csv(CLEAN_DATA_PATH, parse_dates=['InvoiceDate'])\n"
            "cust_df = build_customer_features(clean_df=clean_df)\n"
            "print(f'Customer Feature Matrix: {cust_df.shape[0]:,} customers x {cust_df.shape[1]} features')\n"
            "print(f'Post-Cutoff Churn Rate: {cust_df[\"IsChurned\"].mean():.2%}')\n"
            "display(cust_df[['CustomerID', 'Recency', 'Frequency', 'Monetary', 'RFM_Score', 'EstimatedCLV_12M', 'SpendTrendRatio', 'IsChurned']].head(10))"
        ),
        _code(
            "summary_cols = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'TenureDays', 'AvgInterPurchaseDays', 'SpendTrendRatio', 'EstimatedCLV_12M']\n"
            "display(cust_df[summary_cols].describe().round(2).T)"
        ),
    ]
    paths.append(_save_nb(nb2, "02_feature_engineering.ipynb"))

    # ------------------------------------------------------------------
    # 03_customer_segmentation.ipynb
    # ------------------------------------------------------------------
    nb3 = [
        _md(
            "# 03 — RFM Customer Segmentation (K-Means Clustering)\n"
            "**Project:** RetailPulse  \n"
            "**Objective:** Segment registered customers on standardized `log1p(Recency, Frequency, Monetary)`, "
            "justify `K=4` using both the Elbow Method (WCSS Inertia) and Silhouette Score, profile each segment, and log artifacts to MLflow."
        ),
        _code(
            "import sys\n"
            "from pathlib import Path\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "sys.path.insert(0, str(ROOT))\n\n"
            "from IPython.display import display, Image\n"
            "from src.config import FIGURES_DIR, RANDOM_STATE\n"
            "from src.segmentation import run_segmentation\n\n"
            "seg_results = run_segmentation(optimal_k=4, log_mlflow=True)\n"
            "print(f\"Optimal K={seg_results['optimal_k']} | Silhouette={seg_results['silhouette_score']:.4f} | Davies-Bouldin={seg_results['davies_bouldin_score']:.4f}\")"
        ),
        _code(
            "display(seg_results['k_sweep'].round(4))\n"
            "display(seg_results['profiles'][['SegmentName', 'CustomerCount', 'CustomerSharePct', 'RevenueSharePct', 'AvgRecency', 'AvgFrequency', 'AvgMonetary', 'ChurnRate', 'BusinessProfile']])"
        ),
        _md("### Elbow & Silhouette Justification (K=2..9)"),
        _code("display(Image(filename=str(FIGURES_DIR / 'rfm_elbow_silhouette.png')))"),
        _md("### Segment Business Profiles & Revenue Contribution"),
        _code("display(Image(filename=str(FIGURES_DIR / 'rfm_cluster_profiles.png')))"),
    ]
    paths.append(_save_nb(nb3, "03_customer_segmentation.ipynb"))

    # ------------------------------------------------------------------
    # 04_churn_prediction.ipynb
    # ------------------------------------------------------------------
    nb4 = [
        _md(
            "# 04 — Customer Churn Prediction & SHAP Explainability\n"
            "**Project:** RetailPulse  \n"
            "**Objective:** Train Random Forest and XGBoost classifiers using 5-fold Stratified CV on pre-cutoff features, "
            "evaluate strictly on the held-out 20% test set (target ROC-AUC > 0.80), explain predictions with SHAP Beeswarm & Waterfall plots, and log to MLflow."
        ),
        _code(
            "import sys\n"
            "from pathlib import Path\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "sys.path.insert(0, str(ROOT))\n\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n"
            "from src.config import FIGURES_DIR, RANDOM_STATE\n"
            "from src.churn_model import train_and_evaluate_churn\n\n"
            "churn_res = train_and_evaluate_churn(log_mlflow=True)\n"
            "print(f\"Champion Model: {churn_res['champion_model']} (Test samples={churn_res['test_samples']})\")"
        ),
        _code(
            "rows = []\n"
            "for model_name, m in churn_res['candidates'].items():\n"
            "    rows.append({\n"
            "        'Model': model_name,\n"
            "        'CV_ROC_AUC': round(m['cv_roc_auc_mean'], 4),\n"
            "        'Test_ROC_AUC': round(m['test_roc_auc'], 4),\n"
            "        'Test_PR_AUC': round(m['test_pr_auc'], 4),\n"
            "        'Test_Precision': round(m['test_precision'], 4),\n"
            "        'Test_Recall': round(m['test_recall'], 4),\n"
            "        'Test_F1': round(m['test_f1'], 4),\n"
            "    })\n"
            "display(pd.DataFrame(rows))\n"
            "display(pd.DataFrame(churn_res['top_shap_features']).head(10))"
        ),
        _md("### Held-Out Test ROC Comparison & Confusion Matrix"),
        _code("display(Image(filename=str(FIGURES_DIR / 'churn_model_evaluation.png')))"),
        _md("### Global SHAP Explainability (Beeswarm Summary)"),
        _code("display(Image(filename=str(FIGURES_DIR / 'churn_shap_beeswarm.png')))"),
        _md("### Individual High-Risk Customer Explanation (SHAP Waterfall)"),
        _code("display(Image(filename=str(FIGURES_DIR / 'churn_shap_waterfall.png')))"),
    ]
    paths.append(_save_nb(nb4, "04_churn_prediction.ipynb"))

    # ------------------------------------------------------------------
    # 05_revenue_forecasting.ipynb
    # ------------------------------------------------------------------
    nb5 = [
        _md(
            "# 05 — Monthly Revenue Time Series & SARIMA Forecasting\n"
            "**Project:** RetailPulse  \n"
            "**Objective:** Construct the 30-month revenue time series, verify stationarity via Augmented Dickey-Fuller (ADF), "
            "decompose trend/seasonality, validate SARIMA on a 3-month holdout, and forecast Q3 2026 with 80% & 95% confidence intervals."
        ),
        _code(
            "import sys\n"
            "from pathlib import Path\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "sys.path.insert(0, str(ROOT))\n\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n"
            "from src.config import FIGURES_DIR, MONTHLY_REVENUE_PATH\n"
            "from src.forecasting import run_revenue_forecasting\n\n"
            "fc_meta = run_revenue_forecasting(horizon_months=3, log_mlflow=True)\n"
            "print(f\"Selected SARIMA{tuple(fc_meta['order'])}x{tuple(fc_meta['seasonal_order'])} | Holdout MAPE={fc_meta['holdout_mape_pct']:.2f}% | ADF diff1 p={fc_meta['adf_diff1_pvalue']:.4f}\")"
        ),
        _code(
            "display(pd.read_csv(MONTHLY_REVENUE_PATH).tail(6))\n"
            "display(pd.DataFrame(fc_meta['forecast']))"
        ),
        _md("### Multiplicative Seasonal Decomposition"),
        _code("display(Image(filename=str(FIGURES_DIR / 'revenue_decomposition.png')))"),
        _md("### 3-Month Forward Revenue Forecast with Confidence Intervals"),
        _code("display(Image(filename=str(FIGURES_DIR / 'revenue_forecast_sarima.png')))"),
    ]
    paths.append(_save_nb(nb5, "05_revenue_forecasting.ipynb"))

    # ------------------------------------------------------------------
    # 06_cohort_analysis.ipynb
    # ------------------------------------------------------------------
    nb6 = [
        _md(
            "# 06 — Cohort Retention Matrix, Lifecycle AOV & Hypothesis Testing\n"
            "**Project:** RetailPulse  \n"
            "**Objective:** Compute monthly acquisition cohort retention rates and AOV trajectories, "
            "and execute formal `scipy.stats` hypothesis tests (Welch's t-test, Chi-Square, One-Way ANOVA) with explicit null hypotheses and p-value interpretations."
        ),
        _code(
            "import sys\n"
            "from pathlib import Path\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "sys.path.insert(0, str(ROOT))\n\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n"
            "from src.config import COHORT_RETENTION_PATH, FIGURES_DIR\n"
            "from src.cohort_analysis import run_cohort_and_hypothesis_analysis\n\n"
            "cohort_res = run_cohort_and_hypothesis_analysis()\n"
            "print(f\"Total Cohorts: {cohort_res['n_cohorts']} | Avg M+1 Retention: {cohort_res['avg_m1_retention_pct']:.1f}% | M+6: {cohort_res['avg_m6_retention_pct']:.1f}%\")"
        ),
        _code(
            "ret_df = pd.read_csv(COHORT_RETENTION_PATH, index_col=0)\n"
            "display(ret_df.iloc[:12, :12])\n\n"
            "for key, res in cohort_res['hypothesis_tests'].items():\n"
            "    print(f\"\\n[{res['test_name']}] {key}\")\n"
            "    print(f\"  {res['null_hypothesis']}\")\n"
            "    print(f\"  Statistic={res['statistic']} | p-value={res['p_value']:.3e}\")\n"
            "    print(f\"  Conclusion: {res['interpretation']}\")"
        ),
        _md("### Monthly Cohort Retention Heatmap"),
        _code("display(Image(filename=str(FIGURES_DIR / 'cohort_retention_heatmap.png')))"),
        _md("### Customer Lifecycle Retention Curve & Average Order Value"),
        _code("display(Image(filename=str(FIGURES_DIR / 'cohort_aov_lifecycle.png')))"),
    ]
    paths.append(_save_nb(nb6, "06_cohort_analysis.ipynb"))

    return paths


if __name__ == "__main__":
    created = build_all_notebooks()
    print(f"Built {len(created)} notebooks in {NOTEBOOKS_DIR}")
