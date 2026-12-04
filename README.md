# RetailPulse — Customer Behavior Analytics & Revenue Intelligence Platform

An end-to-end, reproducible data science and executive business intelligence platform built on **84,073** retail ERP transactions (`2024-01` to `2026-06`, **$14.97M** net revenue across **3,365** registered customers).

## Key Results Summary

| Workstream | Methodology | Verified Result |
|---|---|---|
| **Data Audit & Cleaning** | Schema validation, deduplication, cancellation separation, SKU/Channel imputation, 99.5th-pct winsorization | **84,073** raw → **81,488** clean transactions (0 nulls) |
| **Customer Segmentation** | K-Means on standardized `log1p(Recency, Frequency, Monetary)` validated via Elbow & Silhouette (`K=2..9`) | **K=4** (Silhouette = **0.384**); Champions drive **61.6%** of revenue |
| **Churn Prediction** | Leakage-free split (`<= 2026-03-31` features predicting `2026-04..06` inactivity); 5-fold Stratified CV (RF vs. XGBoost) + SHAP | **RandomForest** Champion: Held-out Test **ROC-AUC = 0.9010**, F1 = **0.8605** |
| **Revenue Forecasting** | Monthly time series, ADF stationarity check, multiplicative decomposition, AIC-selected SARIMA + 3-month holdout | **SARIMA(0,1,1)x(0,1,1,12)**; Holdout **MAPE = 3.68%**; 3-month CI forecast |
| **Cohort & Hypothesis Testing** | Monthly retention matrix, tenure AOV lifecycle, Welch's t-tests, Chi-Square (`Channel x Churn`), One-Way ANOVA | All 4 formal tests significant at $\alpha = 0.05$ ($p < 10^{-22}$) |

---

## Project Structure

```text
├── app.py                              # 5-tabbed Interactive Streamlit + Plotly BI Dashboard
├── run_pipeline.py                     # End-to-end deterministic pipeline runner (RANDOM_STATE=42)
├── requirements.txt                    # Python dependencies
├── data/
│   ├── DATA_DICTIONARY.md              # Raw & engineered schema documentation
│   ├── raw/retail_transactions_raw.csv
│   └── processed/                      # Cleaned transactions, customer features, segments, forecast, cohorts
├── src/
│   ├── config.py                       # Central paths, constants, RANDOM_STATE=42
│   ├── data_generator.py               # Deterministic raw transaction generator
│   ├── data_cleaning.py                # Audit, imputation, outlier winsorization
│   ├── feature_engineering.py          # RFM scores, CLV, leakage-free churn labeling
│   ├── segmentation.py                 # K-Means + Elbow/Silhouette + MLflow tracking
│   ├── churn_model.py                  # RF vs XGBoost CV, held-out evaluation, SHAP + MLflow
│   ├── forecasting.py                  # SARIMA selection, holdout backtest, 3M forecast + MLflow
│   ├── cohort_analysis.py              # Monthly retention matrix, AOV lifecycle, scipy hypothesis tests
│   ├── eda_plots.py                    # 12+ distribution metrics, audit & correlation visuals
│   └── report_generator.py             # Executive BI PDF report builder (ReportLab)
├── notebooks/                          # 6 fully reproducible Jupyter notebooks (01..06)
├── models/                             # Serialized .pkl models & evaluation JSONs
├── reports/
│   ├── RetailPulse_Executive_BI_Report.pdf
│   ├── figures/                        # High-resolution charts with source annotations
│   └── notebooks_html/                 # HTML exports of all 6 notebooks
└── tests/test_pipeline.py              # Automated verification suite
```

---

## Quickstart

### 1. Run the Full Reproducible Pipeline
```bash
pip install -r requirements.txt
python run_pipeline.py
python -m src.report_generator
```

### 2. Launch the Interactive Streamlit BI Dashboard
```bash
streamlit run app.py
```
The dashboard includes 5 interactive tabs (**Overview**, **Segments**, **Churn**, **Forecast**, **Cohorts**), live customer churn risk simulation, `@st.cache_data` / `@st.cache_resource` caching, and one-click Executive PDF download.

### 3. View MLflow Experiment Tracking UI
All segmentation, churn candidate/champion runs, and SARIMA forecasts are logged to `mlflow.db`:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### 4. Execute Notebooks & Run Tests
```bash
python -m scripts.execute_notebooks
pytest -v
```
