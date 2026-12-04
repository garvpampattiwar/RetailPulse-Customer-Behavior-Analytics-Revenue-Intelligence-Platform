"""RetailPulse — Interactive Executive Business Intelligence Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CLEAN_DATA_PATH,
    COHORT_AOV_PATH,
    COHORT_RETENTION_PATH,
    CUSTOMER_FEATURES_PATH,
    DATA_SOURCE_ANNOTATION,
    FIGURES_DIR,
    MODELS_DIR,
    MONTHLY_REVENUE_PATH,
    REPORTS_DIR,
    REVENUE_FORECAST_PATH,
    RFM_SEGMENTS_PATH,
)

st.set_page_config(
    page_title="RetailPulse | Customer Behavior & Revenue Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEGMENT_COLORS = {
    "Champions": "#1B9E77",
    "Potential Loyalists": "#2B5B84",
    "At-Risk": "#E69F00",
    "Hibernating": "#C8102E",
}


@st.cache_data(show_spinner=False)
def load_transactions() -> pd.DataFrame:
    """Load and cache cleaned retail transactions."""
    df = pd.read_csv(CLEAN_DATA_PATH, parse_dates=["InvoiceDate"])
    return df


@st.cache_data(show_spinner=False)
def load_customer_features() -> pd.DataFrame:
    """Load and cache engineered customer features, clusters, and churn scores."""
    return pd.read_csv(CUSTOMER_FEATURES_PATH)


@st.cache_data(show_spinner=False)
def load_summary_tables() -> dict[str, pd.DataFrame]:
    """Load and cache precomputed segment, forecast, and cohort tables."""
    return {
        "segments": pd.read_csv(RFM_SEGMENTS_PATH),
        "monthly_rev": pd.read_csv(MONTHLY_REVENUE_PATH, parse_dates=["MonthStart"]),
        "forecast": pd.read_csv(REVENUE_FORECAST_PATH, parse_dates=["MonthStart"]),
        "cohort_ret": pd.read_csv(COHORT_RETENTION_PATH, index_col=0),
        "cohort_aov": pd.read_csv(COHORT_AOV_PATH, index_col=0),
    }


@st.cache_data(show_spinner=False)
def load_json_artifacts() -> dict[str, dict]:
    """Load and cache model evaluation, segmentation sweep, forecast, and hypothesis test JSONs."""
    artifacts = {}
    for key, fname in (
        ("eda", "eda_kpis.json"),
        ("seg", "kmeans_k_evaluation.json"),
        ("churn", "churn_model_metrics.json"),
        ("forecast", "sarima_forecast_metadata.json"),
        ("hyp", "hypothesis_tests.json"),
    ):
        with open(MODELS_DIR / fname, "r", encoding="utf-8") as f:
            artifacts[key] = json.load(f)
    return artifacts


@st.cache_resource(show_spinner=False)
def load_churn_model():
    """Load and cache the serialized champion churn classifier pipeline."""
    return joblib.load(MODELS_DIR / "churn_classifier.pkl")


def _add_source_footer(fig: go.Figure) -> go.Figure:
    """Annotate Plotly figures with the standardized RetailPulse data source caption."""
    fig.add_annotation(
        text=DATA_SOURCE_ANNOTATION,
        xref="paper",
        yref="paper",
        x=0,
        y=-0.18,
        showarrow=False,
        font=dict(size=10, color="#64748B"),
    )
    return fig


def main() -> None:
    """Render the 5-tabbed RetailPulse Executive BI Dashboard."""
    df_tx = load_transactions()
    df_cust = load_customer_features()
    tables = load_summary_tables()
    meta = load_json_artifacts()
    churn_pipe = load_churn_model()

    # --- Sidebar Filters & Model Health Summary ---
    st.sidebar.markdown("## RetailPulse BI")
    st.sidebar.caption("Customer Behavior Analytics & Revenue Intelligence")
    st.sidebar.divider()

    countries = sorted(df_tx["Country"].unique().tolist())
    channels = sorted(df_tx["Channel"].unique().tolist())
    min_date = df_tx["InvoiceDate"].min().date()
    max_date = df_tx["InvoiceDate"].max().date()

    selected_countries = st.sidebar.multiselect("Markets (Country)", countries, default=countries)
    selected_channels = st.sidebar.multiselect("Sales Channels", channels, default=channels)
    date_range = st.sidebar.date_input("Transaction Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

    st.sidebar.divider()
    st.sidebar.markdown("### Model Benchmarks")
    champ_name = meta["churn"]["champion_model"]
    champ_auc = meta["churn"]["candidates"][champ_name]["test_roc_auc"]
    st.sidebar.metric("Held-Out Churn AUC", f"{champ_auc:.3f}", delta="Target > 0.800")
    st.sidebar.metric("SARIMA Holdout MAPE", f"{meta['forecast']['holdout_mape_pct']:.2f}%", delta="3M Validation")
    st.sidebar.metric("K-Means Silhouette (K=4)", f"{meta['seg']['final_silhouette']:.3f}")

    pdf_path = REPORTS_DIR / "RetailPulse_Executive_BI_Report.pdf"
    if pdf_path.exists():
        with open(pdf_path, "rb") as pdf_file:
            st.sidebar.download_button(
                label="Download Executive BI PDF",
                data=pdf_file.read(),
                file_name="RetailPulse_Executive_BI_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    # Apply global filters to transactions cleanly
    start_dt, end_dt = (date_range[0], date_range[1]) if isinstance(date_range, tuple) and len(date_range) == 2 else (min_date, max_date)
    mask = (
        df_tx["Country"].isin(selected_countries)
        & df_tx["Channel"].isin(selected_channels)
        & (df_tx["InvoiceDate"].dt.date >= start_dt)
        & (df_tx["InvoiceDate"].dt.date <= end_dt)
    )
    filtered_tx = df_tx.loc[mask]

    # Header
    st.title("RetailPulse — Customer Behavior & Revenue Intelligence")
    st.caption(f"{DATA_SOURCE_ANNOTATION} | Filtered Transactions: {len(filtered_tx):,}")

    tab_overview, tab_segments, tab_churn, tab_forecast, tab_cohorts = st.tabs(
        ["Overview", "Segments", "Churn", "Forecast", "Cohorts"]
    )

    # =========================================================================
    # TAB 1: OVERVIEW
    # =========================================================================
    with tab_overview:
        if filtered_tx.empty:
            st.warning("No transactions match the selected sidebar filters.")
        else:
            inv_agg = filtered_tx.groupby("InvoiceNo", as_index=False).agg(
                OrderRevenue=("TotalAmount", "sum"),
                OrderUnits=("Quantity", "sum"),
            )
            total_rev = float(filtered_tx["TotalAmount"].sum())
            total_orders = int(filtered_tx["InvoiceNo"].nunique())
            active_cust = int(filtered_tx.loc[filtered_tx["IsRegisteredCustomer"], "CustomerID"].nunique())
            aov = float(inv_agg["OrderRevenue"].mean())
            avg_units = float(inv_agg["OrderUnits"].mean())

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Net Revenue", f"${total_rev:,.0f}")
            c2.metric("Distinct Invoices", f"{total_orders:,}")
            c3.metric("Registered Customers", f"{active_cust:,}")
            c4.metric("Average Order Value", f"${aov:,.2f}")
            c5.metric("Avg Basket Units", f"{avg_units:.2f}")

            monthly_f = (
                filtered_tx.assign(Month=filtered_tx["InvoiceDate"].dt.to_period("M").astype(str))
                .groupby("Month", as_index=False)
                .agg(Revenue=("TotalAmount", "sum"), Orders=("InvoiceNo", "nunique"))
                .sort_values("Month")
            )
            fig_rev = px.area(
                monthly_f,
                x="Month",
                y="Revenue",
                markers=True,
                title="Monthly Net Revenue Trajectory (Filtered View)",
                labels={"Month": "Month (YYYY-MM)", "Revenue": "Net Revenue (USD)"},
                color_discrete_sequence=["#1B365D"],
            )
            fig_rev.update_layout(margin=dict(b=65), hovermode="x unified")
            _add_source_footer(fig_rev)
            st.plotly_chart(fig_rev, use_container_width=True)

            col_l, col_r = st.columns(2)
            with col_l:
                cat_df = (
                    filtered_tx.groupby("Category", as_index=False)["TotalAmount"]
                    .sum()
                    .sort_values("TotalAmount", ascending=True)
                )
                fig_cat = px.bar(
                    cat_df,
                    x="TotalAmount",
                    y="Category",
                    orientation="h",
                    title="Net Revenue by Product Category",
                    labels={"TotalAmount": "Net Revenue (USD)", "Category": "Product Category"},
                    color="TotalAmount",
                    color_continuous_scale="Blues",
                )
                fig_cat.update_layout(coloraxis_showscale=False, margin=dict(b=65))
                _add_source_footer(fig_cat)
                st.plotly_chart(fig_cat, use_container_width=True)

            with col_r:
                chan_df = (
                    filtered_tx.groupby("Channel", as_index=False)
                    .agg(Revenue=("TotalAmount", "sum"), Orders=("InvoiceNo", "nunique"))
                    .sort_values("Revenue", ascending=False)
                )
                fig_chan = px.pie(
                    chan_df,
                    names="Channel",
                    values="Revenue",
                    hole=0.45,
                    title="Revenue Mix by Sales Channel",
                    color_discrete_sequence=["#1B365D", "#1B9E77", "#E69F00"],
                )
                fig_chan.update_layout(margin=dict(b=65))
                _add_source_footer(fig_chan)
                st.plotly_chart(fig_chan, use_container_width=True)

            clean_rep = meta["eda"].get("cleaning_report") or {}
            with st.expander("Data Quality Audit & Executive Commentary", expanded=True):
                st.markdown(
                    f"- **Audit Rigor**: Processed **{meta['eda']['raw_transactions']:,}** raw ERP records -> removed "
                    f"**{clean_rep.get('duplicate_rows_removed', 0):,}** exact duplicates and isolated "
                    f"**{clean_rep.get('cancelled_rows_removed', 0):,}** returned/cancelled rows -> retained "
                    f"**{meta['eda']['clean_transactions']:,}** clean transactions with zero missing values.\n"
                    f"- **Seasonality & Concentration**: Q4 (November–December) drives peak volume across Electronics and "
                    f"Home & Office, while United Kingdom and United States account for the majority of net sales."
                )

    # =========================================================================
    # TAB 2: SEGMENTS
    # =========================================================================
    with tab_segments:
        seg_df = tables["segments"]
        k_sweep = pd.DataFrame(meta["seg"]["k_sweep"])

        st.subheader("RFM Customer Segmentation (K-Means, K=4)")
        sc1, sc2 = st.columns(2)
        with sc1:
            fig_elbow = go.Figure()
            fig_elbow.add_trace(
                go.Scatter(
                    x=k_sweep["k"],
                    y=k_sweep["inertia"],
                    mode="lines+markers",
                    name="WCSS Inertia",
                    line=dict(color="#1B365D", width=3),
                )
            )
            fig_elbow.add_vline(x=4, line_dash="dash", line_color="#C8102E", annotation_text="Selected K=4")
            fig_elbow.update_layout(
                title="Elbow Method: Inertia Across K=2..9",
                xaxis_title="Number of Clusters (K)",
                yaxis_title="Within-Cluster Sum of Squares (Inertia)",
                margin=dict(b=65),
            )
            _add_source_footer(fig_elbow)
            st.plotly_chart(fig_elbow, use_container_width=True)

        with sc2:
            fig_sil = go.Figure()
            fig_sil.add_trace(
                go.Scatter(
                    x=k_sweep["k"],
                    y=k_sweep["silhouette_score"],
                    mode="lines+markers",
                    name="Silhouette Score",
                    line=dict(color="#1B9E77", width=3),
                )
            )
            fig_sil.add_vline(
                x=4,
                line_dash="dash",
                line_color="#C8102E",
                annotation_text=f"K=4 (Sil={meta['seg']['final_silhouette']:.3f})",
            )
            fig_sil.update_layout(
                title="Silhouette Score Validation Across K=2..9",
                xaxis_title="Number of Clusters (K)",
                yaxis_title="Mean Silhouette Coefficient",
                margin=dict(b=65),
            )
            _add_source_footer(fig_sil)
            st.plotly_chart(fig_sil, use_container_width=True)

        sp1, sp2 = st.columns([1.2, 1.0])
        with sp1:
            sample_cust = df_cust.sample(min(len(df_cust), 1800), random_state=42)
            fig_scatter = px.scatter(
                sample_cust,
                x="Recency",
                y="Monetary",
                size="Frequency",
                color="SegmentName",
                color_discrete_map=SEGMENT_COLORS,
                hover_data=["CustomerID", "Frequency", "AvgOrderValue", "ChurnProbability"],
                title="RFM Segment Map: Recency vs. Monetary (Bubble Size = Frequency)",
                labels={"Recency": "Recency (Days Since Last Order)", "Monetary": "Total Monetary Spend (USD)"},
            )
            fig_scatter.update_layout(margin=dict(b=65))
            _add_source_footer(fig_scatter)
            st.plotly_chart(fig_scatter, use_container_width=True)

        with sp2:
            share_long = seg_df.melt(
                id_vars="SegmentName",
                value_vars=["CustomerSharePct", "RevenueSharePct"],
                var_name="Metric",
                value_name="SharePct",
            )
            share_long["Metric"] = share_long["Metric"].replace(
                {"CustomerSharePct": "Customer Base (%)", "RevenueSharePct": "Net Revenue (%)"}
            )
            fig_share = px.bar(
                share_long,
                x="SegmentName",
                y="SharePct",
                color="Metric",
                barmode="group",
                text_auto=".1f",
                title="Customer Share vs. Revenue Contribution by Segment",
                labels={"SegmentName": "Segment", "SharePct": "Share (%)"},
                color_discrete_sequence=["#2B5B84", "#1B9E77"],
            )
            fig_share.update_layout(margin=dict(b=65))
            _add_source_footer(fig_share)
            st.plotly_chart(fig_share, use_container_width=True)

        st.markdown("### Segment Business Profiles & Strategic Playbooks")
        display_seg = seg_df[
            [
                "SegmentName",
                "CustomerCount",
                "CustomerSharePct",
                "RevenueSharePct",
                "AvgRecency",
                "AvgFrequency",
                "AvgMonetary",
                "AvgCLV12M",
                "ChurnRate",
                "BusinessProfile",
            ]
        ].copy()
        display_seg["ChurnRate"] = (display_seg["ChurnRate"] * 100).round(1)
        display_seg = display_seg.rename(columns={"ChurnRate": "ChurnRate (%)"})
        st.dataframe(display_seg, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 3: CHURN
    # =========================================================================
    with tab_churn:
        st.subheader("Leakage-Free Churn Prediction & SHAP Explainability")
        st.caption("Observation window: <= 2026-03-31 | Churn outcome window: 2026-04-01 to 2026-06-30 (91 days)")

        cands = meta["churn"]["candidates"]
        champ = meta["churn"]["champion_model"]
        cm = cands[champ]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Champion Model", champ)
        m2.metric("Held-Out Test ROC-AUC", f"{cm['test_roc_auc']:.4f}")
        m3.metric("Held-Out PR-AUC", f"{cm['test_pr_auc']:.4f}")
        m4.metric("Test Precision / Recall", f"{cm['test_precision']:.2f} / {cm['test_recall']:.2f}")
        m5.metric("Test F1-Score", f"{cm['test_f1']:.4f}")

        comp_rows = [
            {
                "Model": name,
                "5-Fold CV ROC-AUC": round(vals["cv_roc_auc_mean"], 4),
                "Test ROC-AUC": round(vals["test_roc_auc"], 4),
                "Test PR-AUC": round(vals["test_pr_auc"], 4),
                "Test Precision": round(vals["test_precision"], 4),
                "Test Recall": round(vals["test_recall"], 4),
                "Test F1": round(vals["test_f1"], 4),
            }
            for name, vals in cands.items()
        ]
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        ch1, ch2 = st.columns([1.15, 1.0])
        with ch1:
            shap_df = pd.DataFrame(meta["churn"]["top_shap_features"]).head(12).sort_values("mean_abs_shap")
            fig_shap = px.bar(
                shap_df,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                title=f"Global SHAP Feature Importance ({champ}, Held-Out Test Set)",
                labels={"mean_abs_shap": "Mean |SHAP Value| (Impact on Churn Risk)", "feature": "Feature"},
                color="mean_abs_shap",
                color_continuous_scale="Tealgrn",
            )
            fig_shap.update_layout(coloraxis_showscale=False, margin=dict(b=65))
            _add_source_footer(fig_shap)
            st.plotly_chart(fig_shap, use_container_width=True)

        with ch2:
            cm_mat = np.array(cm["confusion_matrix"])
            fig_cm = px.imshow(
                cm_mat,
                text_auto=True,
                x=["Predicted Retained (0)", "Predicted Churned (1)"],
                y=["Actual Retained (0)", "Actual Churned (1)"],
                color_continuous_scale="Blues",
                title=f"Held-Out Test Confusion Matrix ({champ})",
            )
            fig_cm.update_layout(coloraxis_showscale=False, margin=dict(b=65))
            _add_source_footer(fig_cm)
            st.plotly_chart(fig_cm, use_container_width=True)

        with st.expander("SHAP Beeswarm & Individual Customer Waterfall Plots"):
            p1, p2 = st.columns(2)
            p1.image(str(FIGURES_DIR / "churn_shap_beeswarm.png"), caption="SHAP Beeswarm Summary (Held-Out Test Set)", use_container_width=True)
            p2.image(str(FIGURES_DIR / "churn_shap_waterfall.png"), caption="SHAP Waterfall — High-Risk Test Customer", use_container_width=True)

        st.divider()
        st.markdown("### Interactive Customer Churn Scoring & Retention Simulator")
        sim_l, sim_r = st.columns([1.0, 1.3])
        with sim_l:
            selected_cust_id = st.selectbox(
                "Inspect Existing Customer",
                options=df_cust.sort_values("ChurnProbability", ascending=False)["CustomerID"].tolist(),
            )
            cust_row = df_cust[df_cust["CustomerID"] == selected_cust_id].iloc[0]
            st.info(
                f"**{selected_cust_id}** | Segment: **{cust_row['SegmentName']}** | "
                f"Channel: **{cust_row['PrimaryChannel']}**  \n"
                f"Recency: **{int(cust_row['Recency'])}d** | Frequency: **{int(cust_row['Frequency'])}** | "
                f"Monetary: **${cust_row['Monetary']:,.2f}** | Predicted Churn Risk: **{cust_row['ChurnProbability']*100:.1f}%**"
            )

        with sim_r:
            st.markdown("**What-If Churn Risk Simulator (Live Model Inference)**")
            s1, s2, s3 = st.columns(3)
            sim_recency = s1.slider("Recency (days)", 1, 450, int(cust_row["Recency"]))
            sim_freq = s2.slider("Historical Orders", 1, 40, int(cust_row["Frequency"]))
            sim_recent90 = s3.slider("Recent 90d Spend ($)", 0, 5000, int(round(cust_row["Recent90dSpend"])))

            sim_input = cust_row.copy()
            sim_input["Recency"] = sim_recency
            sim_input["Frequency"] = sim_freq
            sim_input["Recent90dSpend"] = float(sim_recent90)
            sim_input["OrdersPerActiveMonth"] = sim_freq / max(float(cust_row["TenureDays"]) / 30.0, 1.0)
            sim_input["RecencyToInterPurchaseRatio"] = sim_recency / max(float(cust_row["AvgInterPurchaseDays"]), 1.0)
            sim_input["SpendTrendRatio"] = (sim_recent90 + 1.0) / (float(cust_row["Prior90dSpend"]) + 1.0)

            model_cols = churn_pipe.named_steps["preprocessor"].feature_names_in_
            pred_prob = float(churn_pipe.predict_proba(pd.DataFrame([sim_input[model_cols]]))[:, 1][0])
            risk_label = "High Risk" if pred_prob >= 0.65 else ("Medium Risk" if pred_prob >= 0.35 else "Low Risk")
            st.metric("Simulated Churn Probability", f"{pred_prob*100:.1f}%", delta=risk_label, delta_color="inverse")

    # =========================================================================
    # TAB 4: FORECAST
    # =========================================================================
    with tab_forecast:
        monthly_rev = tables["monthly_rev"]
        fc_df = tables["forecast"]
        fc_meta = meta["forecast"]

        st.subheader("SARIMA Monthly Revenue Forecast (3-Month Forward Horizon)")
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("SARIMA Specification", f"{tuple(fc_meta['order'])} x {tuple(fc_meta['seasonal_order'])}")
        f2.metric("3-Month Holdout MAPE", f"{fc_meta['holdout_mape_pct']:.2f}%")
        f3.metric("Holdout RMSE", f"${fc_meta['holdout_rmse']:,.0f}")
        f4.metric("ADF 1st-Diff p-Value", f"{fc_meta['adf_diff1_pvalue']:.4f}", delta="Stationary (<0.05)")

        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(
                x=monthly_rev["MonthStart"],
                y=monthly_rev["Revenue"],
                mode="lines+markers",
                name="Historical Revenue",
                line=dict(color="#1B365D", width=2.8),
            )
        )
        # Connect last actual to forecast
        bridge_x = [monthly_rev["MonthStart"].iloc[-1]] + fc_df["MonthStart"].tolist()
        bridge_y = [monthly_rev["Revenue"].iloc[-1]] + fc_df["ForecastRevenue"].tolist()
        fig_fc.add_trace(
            go.Scatter(
                x=bridge_x,
                y=bridge_y,
                mode="lines+markers",
                name="SARIMA Forecast",
                line=dict(color="#C8102E", width=3, dash="dash"),
                marker=dict(symbol="diamond", size=9),
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=pd.concat([fc_df["MonthStart"], fc_df["MonthStart"][::-1]]),
                y=pd.concat([fc_df["Upper95"], fc_df["Lower95"][::-1]]),
                fill="toself",
                fillcolor="rgba(200, 16, 46, 0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% Confidence Interval",
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=pd.concat([fc_df["MonthStart"], fc_df["MonthStart"][::-1]]),
                y=pd.concat([fc_df["Upper80"], fc_df["Lower80"][::-1]]),
                fill="toself",
                fillcolor="rgba(200, 16, 46, 0.25)",
                line=dict(color="rgba(255,255,255,0)"),
                name="80% Confidence Interval",
            )
        )
        fig_fc.update_layout(
            title="Monthly Revenue Time Series & 3-Month Forward Forecast (Q3 2026)",
            xaxis_title="Month",
            yaxis_title="Net Revenue (USD)",
            hovermode="x unified",
            margin=dict(b=65),
        )
        _add_source_footer(fig_fc)
        st.plotly_chart(fig_fc, use_container_width=True)

        fc_display = fc_df[["YearMonth", "ForecastRevenue", "Lower80", "Upper80", "Lower95", "Upper95"]].copy()
        st.dataframe(fc_display, use_container_width=True, hide_index=True)

        with st.expander("Seasonal Decomposition Analysis"):
            st.image(str(FIGURES_DIR / "revenue_decomposition.png"), caption="Multiplicative Seasonal Decomposition (12-Month Cycle)", use_container_width=True)

    # =========================================================================
    # TAB 5: COHORTS
    # =========================================================================
    with tab_cohorts:
        ret_mat = tables["cohort_ret"].iloc[:18, :15]
        aov_mat = tables["cohort_aov"].iloc[:18, :15]

        st.subheader("Monthly Cohort Retention & Lifecycle Value")
        fig_ret = px.imshow(
            ret_mat,
            text_auto=".0f",
            color_continuous_scale="YlGnBu",
            zmin=0,
            zmax=65,
            aspect="auto",
            title="Monthly Cohort Customer Retention Matrix (% Active Customers)",
            labels=dict(x="Months Since First Purchase (Cohort Index)", y="Acquisition Cohort (YYYY-MM)", color="Retention (%)"),
        )
        fig_ret.update_layout(margin=dict(b=65))
        _add_source_footer(fig_ret)
        st.plotly_chart(fig_ret, use_container_width=True)

        lc_col1, lc_col2 = st.columns(2)
        mean_ret = ret_mat.mean(axis=0).reset_index()
        mean_ret.columns = ["CohortIndex", "MeanRetentionPct"]
        mean_ret["CohortIndex"] = mean_ret["CohortIndex"].astype(int)

        mean_aov = aov_mat.mean(axis=0).reset_index()
        mean_aov.columns = ["CohortIndex", "MeanAOV"]
        mean_aov["CohortIndex"] = mean_aov["CohortIndex"].astype(int)

        with lc_col1:
            fig_lc_ret = px.line(
                mean_ret,
                x="CohortIndex",
                y="MeanRetentionPct",
                markers=True,
                title="Average Retention Curve Across Acquisition Cohorts",
                labels={"CohortIndex": "Months Since Acquisition", "MeanRetentionPct": "Mean Retention (%)"},
                color_discrete_sequence=["#1B365D"],
            )
            fig_lc_ret.update_layout(margin=dict(b=65))
            _add_source_footer(fig_lc_ret)
            st.plotly_chart(fig_lc_ret, use_container_width=True)

        with lc_col2:
            fig_lc_aov = px.line(
                mean_aov,
                x="CohortIndex",
                y="MeanAOV",
                markers=True,
                title="Average Order Value (AOV) by Customer Tenure Month",
                labels={"CohortIndex": "Months Since Acquisition", "MeanAOV": "Mean Order Value (USD)"},
                color_discrete_sequence=["#1B9E77"],
            )
            fig_lc_aov.update_layout(margin=dict(b=65))
            _add_source_footer(fig_lc_aov)
            st.plotly_chart(fig_lc_aov, use_container_width=True)

        st.markdown("### Formal Statistical Hypothesis Testing (`scipy.stats`)")
        hyp_rows = []
        for _, h in meta["hyp"].items():
            hyp_rows.append(
                {
                    "Test": h["test_name"],
                    "Null Hypothesis (H0)": h["null_hypothesis"],
                    "Statistic": h["statistic"],
                    "p-Value": f"{h['p_value']:.3e}",
                    "Decision (alpha=0.05)": "Reject H0" if h["significant_alpha_0_05"] else "Fail to Reject H0",
                    "Interpretation": h["interpretation"],
                }
            )
        st.dataframe(pd.DataFrame(hyp_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
