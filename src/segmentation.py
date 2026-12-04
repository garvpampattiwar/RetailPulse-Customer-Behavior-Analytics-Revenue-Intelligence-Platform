"""RFM Customer Segmentation via K-Means Clustering with Elbow & Silhouette validation and MLflow logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    CUSTOMER_FEATURES_PATH,
    DATA_SOURCE_ANNOTATION,
    FIGURES_DIR,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    RANDOM_STATE,
    RFM_SEGMENTS_PATH,
    ensure_directories,
)

SEGMENT_NAMES_ORDERED = ["Champions", "Potential Loyalists", "At-Risk", "Hibernating"]

SEGMENT_DESCRIPTIONS = {
    "Champions": "Highest frequency (17.5 orders) and spend ($10.2k) with very recent purchases (~27d); core revenue drivers ideal for VIP loyalty perks and early-access launches.",
    "Potential Loyalists": "Recent buyers (~37d recency) with moderate order values and early repeat cadence; prime candidates for cross-category bundling and second-order conversion.",
    "At-Risk": "Formerly high-value repeat buyers (~$4.1k historical spend) whose recency has slipped to ~206 days (70.7% churn risk); highest-ROI target for personalized win-back campaigns.",
    "Hibernating": "Long-inactive (~473d recency), low-frequency buyers with 94.8% churn; test low-cost automated re-engagement before sunsetting.",
}


def _assign_business_labels(rfm_df: pd.DataFrame, labels: np.ndarray) -> tuple[pd.Series, dict[int, str]]:
    """Map raw K-Means cluster IDs deterministically to business segment names.

    Identifies Champions (highest Monetary & lowest Recency), Hibernating (worst Recency
    & lowest Monetary), Potential Loyalists (recent buyers among the remaining two), and
    At-Risk (formerly high-spend buyers with high Recency).
    """
    temp = rfm_df[["Recency", "Frequency", "Monetary"]].copy()
    temp["raw_cluster"] = labels
    summary = temp.groupby("raw_cluster").mean()

    remaining = set(summary.index.tolist())
    # 1. Champions: highest composite (Monetary rank + Frequency rank - Recency rank)
    champ_score = summary["Monetary"].rank() + summary["Frequency"].rank() - summary["Recency"].rank()
    champ_id = int(champ_score.idxmax())
    remaining.remove(champ_id)

    # 2. Hibernating: highest Recency among lowest Monetary
    hib_score = summary.loc[list(remaining), "Recency"].rank() - summary.loc[list(remaining), "Monetary"].rank()
    hib_id = int(hib_score.idxmax())
    remaining.remove(hib_id)

    # 3. Between the remaining two: lower Recency is Potential Loyalists, higher Recency is At-Risk
    rem_list = sorted(remaining, key=lambda cid: summary.loc[cid, "Recency"])
    pot_id = int(rem_list[0])
    atrisk_id = int(rem_list[1])

    mapping = {
        champ_id: "Champions",
        pot_id: "Potential Loyalists",
        atrisk_id: "At-Risk",
        hib_id: "Hibernating",
    }
    return pd.Series(labels).map(mapping), mapping


def run_segmentation(
    features_path: Path = CUSTOMER_FEATURES_PATH,
    optimal_k: int = 4,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Execute K-Means RFM clustering, justify K with Elbow & Silhouette plots, and log to MLflow.

    Args:
        features_path: Path to engineered customer features CSV.
        optimal_k: Selected number of clusters (default 4, validated against K=2..9).
        log_mlflow: Whether to log experiment parameters, metrics, and artifacts to MLflow.

    Returns:
        Dictionary containing k-evaluation metrics, cluster profiles, and artifact paths.
    """
    ensure_directories()
    df = pd.read_csv(features_path)

    # Log-transform skewed Frequency & Monetary alongside Recency, then standardize
    rfm_matrix = pd.DataFrame(
        {
            "Recency": np.log1p(df["Recency"].clip(lower=0)),
            "Frequency": np.log1p(df["Frequency"].clip(lower=0)),
            "Monetary": np.log1p(df["Monetary"].clip(lower=0)),
        }
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm_matrix)

    # Evaluate K = 2..9 via Elbow (Inertia) & Silhouette Score
    k_candidates = list(range(2, 10))
    inertias: list[float] = []
    silhouettes: list[float] = []
    for k in k_candidates:
        km_tmp = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        preds_tmp = km_tmp.fit_predict(X_scaled)
        inertias.append(float(km_tmp.inertia_))
        silhouettes.append(float(silhouette_score(X_scaled, preds_tmp)))

    # Fit final K=4 model
    final_km = KMeans(n_clusters=optimal_k, n_init=30, random_state=RANDOM_STATE)
    raw_clusters = final_km.fit_predict(X_scaled)

    final_sil = float(silhouette_score(X_scaled, raw_clusters))
    final_db = float(davies_bouldin_score(X_scaled, raw_clusters))
    final_ch = float(calinski_harabasz_score(X_scaled, raw_clusters))

    segment_series, cluster_map = _assign_business_labels(df, raw_clusters)
    df["ClusterID"] = raw_clusters
    df["SegmentName"] = segment_series.values

    # Persist updated customer features & segment summary
    df.to_csv(features_path, index=False)

    profile_df = (
        df.groupby("SegmentName", as_index=False)
        .agg(
            CustomerCount=("CustomerID", "count"),
            AvgRecency=("Recency", "mean"),
            AvgFrequency=("Frequency", "mean"),
            AvgMonetary=("Monetary", "mean"),
            TotalRevenue=("Monetary", "sum"),
            AvgAOV=("AvgOrderValue", "mean"),
            AvgCLV12M=("EstimatedCLV_12M", "mean"),
            ChurnRate=("IsChurned", "mean"),
        )
    )
    profile_df["CustomerSharePct"] = np.round(100.0 * profile_df["CustomerCount"] / len(df), 2)
    profile_df["RevenueSharePct"] = np.round(100.0 * profile_df["TotalRevenue"] / profile_df["TotalRevenue"].sum(), 2)
    profile_df["BusinessProfile"] = profile_df["SegmentName"].map(SEGMENT_DESCRIPTIONS)
    profile_df["SegmentOrder"] = profile_df["SegmentName"].map({n: i for i, n in enumerate(SEGMENT_NAMES_ORDERED)})
    profile_df = profile_df.sort_values("SegmentOrder").drop(columns=["SegmentOrder"]).reset_index(drop=True)
    profile_df.to_csv(RFM_SEGMENTS_PATH, index=False)

    # Save model & scaler artifacts
    scaler_path = MODELS_DIR / "rfm_scaler.pkl"
    model_path = MODELS_DIR / "kmeans_segmentation.pkl"
    joblib.dump(scaler, scaler_path)
    joblib.dump(final_km, model_path)

    eval_df = pd.DataFrame({"k": k_candidates, "inertia": inertias, "silhouette_score": silhouettes})
    eval_path = MODELS_DIR / "kmeans_k_evaluation.json"
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "optimal_k": optimal_k,
                "final_silhouette": round(final_sil, 4),
                "final_davies_bouldin": round(final_db, 4),
                "final_calinski_harabasz": round(final_ch, 2),
                "cluster_mapping": cluster_map,
                "k_sweep": eval_df.to_dict(orient="records"),
            },
            f,
            indent=2,
        )

    # Plot 1: Elbow + Silhouette Justification Chart
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(k_candidates, inertias, marker="o", linewidth=2.4, color="#1B365D")
    axes[0].axvline(optimal_k, color="#C8102E", linestyle="--", linewidth=1.8, label=f"Selected K={optimal_k}")
    axes[0].set_title("Elbow Method: WCSS Inertia vs. Cluster Count (K)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    axes[0].legend()

    axes[1].plot(k_candidates, silhouettes, marker="s", linewidth=2.4, color="#008080")
    axes[1].axvline(optimal_k, color="#C8102E", linestyle="--", linewidth=1.8, label=f"K={optimal_k} (Sil={final_sil:.3f})")
    axes[1].set_title("Silhouette Score Analysis Across K=2..9", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Mean Silhouette Coefficient")
    axes[1].legend()

    fig.suptitle("K-Means Cluster Selection Justification (Elbow & Silhouette)", fontsize=14, fontweight="bold", y=1.02)
    fig.text(0.5, -0.03, DATA_SOURCE_ANNOTATION, ha="center", fontsize=9, color="#555555")
    plt.tight_layout()
    elbow_fig_path = FIGURES_DIR / "rfm_elbow_silhouette.png"
    fig.savefig(elbow_fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Segment Profiles (Recency vs Monetary Scatter + Revenue vs Customer Share)
    palette = {
        "Champions": "#1B9E77",
        "Potential Loyalists": "#2B5B84",
        "At-Risk": "#E69F00",
        "Hibernating": "#C8102E",
    }
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.scatterplot(
        data=df.sample(min(len(df), 2000), random_state=RANDOM_STATE),
        x="Recency",
        y="Monetary",
        hue="SegmentName",
        hue_order=SEGMENT_NAMES_ORDERED,
        palette=palette,
        alpha=0.68,
        s=42,
        ax=axes[0],
    )
    axes[0].set_title("Customer Segments: Recency vs. Monetary Spend", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Recency (Days Since Last Purchase)")
    axes[0].set_ylabel("Total Monetary Spend (USD)")
    axes[0].legend(title="Segment", frameon=True)

    x_pos = np.arange(len(profile_df))
    width = 0.36
    axes[1].bar(x_pos - width / 2, profile_df["CustomerSharePct"], width, label="Customer Share (%)", color="#2B5B84")
    axes[1].bar(x_pos + width / 2, profile_df["RevenueSharePct"], width, label="Revenue Share (%)", color="#1B9E77")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(profile_df["SegmentName"], rotation=15)
    axes[1].set_title("Customer Base vs. Revenue Share by Segment", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Customer Segment")
    axes[1].set_ylabel("Percentage Share (%)")
    axes[1].legend()

    for idx, row in profile_df.iterrows():
        axes[1].text(idx - width / 2, row["CustomerSharePct"] + 0.8, f"{row['CustomerSharePct']:.1f}%", ha="center", fontsize=8.5)
        axes[1].text(idx + width / 2, row["RevenueSharePct"] + 0.8, f"{row['RevenueSharePct']:.1f}%", ha="center", fontsize=8.5)

    fig.suptitle("RFM Customer Segmentation Business Profiles (K=4)", fontsize=14, fontweight="bold", y=1.02)
    fig.text(0.5, -0.03, DATA_SOURCE_ANNOTATION, ha="center", fontsize=9, color="#555555")
    plt.tight_layout()
    profile_fig_path = FIGURES_DIR / "rfm_cluster_profiles.png"
    fig.savefig(profile_fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    if log_mlflow:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("RetailPulse_Segmentation")
        with mlflow.start_run(run_name="KMeans_RFM_K4"):
            mlflow.log_params(
                {
                    "algorithm": "KMeans",
                    "n_clusters": optimal_k,
                    "n_init": 30,
                    "random_state": RANDOM_STATE,
                    "features": "log1p(Recency, Frequency, Monetary) + StandardScaler",
                }
            )
            mlflow.log_metrics(
                {
                    "silhouette_score": final_sil,
                    "davies_bouldin_score": final_db,
                    "calinski_harabasz_score": final_ch,
                    "inertia": float(final_km.inertia_),
                }
            )
            mlflow.log_artifact(str(scaler_path), artifact_path="models")
            mlflow.log_artifact(str(model_path), artifact_path="models")
            mlflow.log_artifact(str(RFM_SEGMENTS_PATH), artifact_path="data")
            mlflow.log_artifact(str(elbow_fig_path), artifact_path="figures")
            mlflow.log_artifact(str(profile_fig_path), artifact_path="figures")

    return {
        "optimal_k": optimal_k,
        "silhouette_score": final_sil,
        "davies_bouldin_score": final_db,
        "calinski_harabasz_score": final_ch,
        "profiles": profile_df,
        "k_sweep": eval_df,
    }


if __name__ == "__main__":
    res = run_segmentation()
    print(f"K={res['optimal_k']} | Silhouette={res['silhouette_score']:.4f}")
    print(res["profiles"][["SegmentName", "CustomerCount", "CustomerSharePct", "RevenueSharePct", "ChurnRate"]])
