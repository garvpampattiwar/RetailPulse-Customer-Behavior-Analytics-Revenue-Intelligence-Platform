"""Churn prediction pipeline comparing Random Forest and XGBoost with SHAP explainability and MLflow tracking."""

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
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    CUSTOMER_FEATURES_PATH,
    DATA_SOURCE_ANNOTATION,
    FIGURES_DIR,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    RANDOM_STATE,
    ensure_directories,
)

NUMERIC_FEATURES = [
    "Recency",
    "Frequency",
    "Monetary",
    "TenureDays",
    "AvgOrderValue",
    "AvgBasketSize",
    "AvgInterPurchaseDays",
    "Recent90dSpend",
    "Prior90dSpend",
    "SpendTrendRatio",
    "Recent90dOrders",
    "Prior90dOrders",
    "OrdersPerActiveMonth",
    "RecencyToInterPurchaseRatio",
    "CategoryDiversity",
    "SkuDiversity",
    "AvgDiscountPct",
    "WeekendShare",
    "CancellationRate",
    "R_Score",
    "F_Score",
    "M_Score",
    "RFM_Score",
    "EstimatedCLV_12M",
]

CATEGORICAL_FEATURES = ["PrimaryChannel", "PrimaryCountry"]


def _build_preprocessor() -> ColumnTransformer:
    """Create column transformer for numeric scaling and one-hot encoding of categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def _get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract readable feature names after ColumnTransformer transformation."""
    num_names = list(NUMERIC_FEATURES)
    ohe: OneHotEncoder = preprocessor.named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    return num_names + cat_names


def train_and_evaluate_churn(
    features_path: Path = CUSTOMER_FEATURES_PATH,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Train Random Forest and XGBoost churn classifiers, evaluate on held-out test set, and explain via SHAP.

    Strictly avoids target leakage: all predictors are pre-cutoff (<= 2026-03-31),
    and final evaluation metrics are computed solely on the held-out 20% test split.

    Args:
        features_path: Path to customer_features.csv.
        log_mlflow: Whether to log candidate and champion runs to MLflow.

    Returns:
        Dictionary with CV results, held-out test metrics, SHAP top features, and artifact paths.
    """
    ensure_directories()
    df = pd.read_csv(features_path)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df["IsChurned"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=260,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model_results: dict[str, dict[str, Any]] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    if log_mlflow:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("RetailPulse_Churn_Prediction")

    for name, clf in candidates.items():
        pipe = Pipeline([("preprocessor", _build_preprocessor()), ("classifier", clf)])
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "precision", "recall", "f1"],
            n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        trained_pipelines[name] = pipe

        y_prob_test = pipe.predict_proba(X_test)[:, 1]
        y_pred_test = (y_prob_test >= 0.50).astype(int)

        metrics = {
            "cv_roc_auc_mean": float(np.mean(cv_scores["test_roc_auc"])),
            "cv_roc_auc_std": float(np.std(cv_scores["test_roc_auc"])),
            "cv_f1_mean": float(np.mean(cv_scores["test_f1"])),
            "test_roc_auc": float(roc_auc_score(y_test, y_prob_test)),
            "test_pr_auc": float(average_precision_score(y_test, y_prob_test)),
            "test_accuracy": float(accuracy_score(y_test, y_pred_test)),
            "test_precision": float(precision_score(y_test, y_pred_test, zero_division=0)),
            "test_recall": float(recall_score(y_test, y_pred_test, zero_division=0)),
            "test_f1": float(f1_score(y_test, y_pred_test, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, y_pred_test).tolist(),
        }
        model_results[name] = metrics

        if log_mlflow:
            with mlflow.start_run(run_name=f"Churn_{name}"):
                mlflow.log_params({"model_family": name, "random_state": RANDOM_STATE, "cv_folds": 5, "test_size": 0.20})
                mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})

    # Select champion model by CV ROC-AUC (ties broken by held-out test ROC-AUC)
    champion_name = max(
        model_results.keys(),
        key=lambda m: (model_results[m]["cv_roc_auc_mean"], model_results[m]["test_roc_auc"]),
    )
    champion_pipe = trained_pipelines[champion_name]
    champion_metrics = model_results[champion_name]

    # Save serialized champion classifier
    model_path = MODELS_DIR / "churn_classifier.pkl"
    joblib.dump(champion_pipe, model_path)

    # Out-of-fold calibrated churn probabilities across all customers for dashboard scoring
    oof_probs = cross_val_predict(champion_pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    df["ChurnProbability"] = np.round(oof_probs, 4)
    df["ChurnRiskTier"] = pd.cut(
        df["ChurnProbability"],
        bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    ).astype(str)
    df.to_csv(features_path, index=False)

    # SHAP explainability on held-out test set
    preprocessor = champion_pipe.named_steps["preprocessor"]
    clf_model = champion_pipe.named_steps["classifier"]
    X_test_trans = preprocessor.transform(X_test)
    feature_names = _get_transformed_feature_names(preprocessor)
    X_test_df = pd.DataFrame(X_test_trans, columns=feature_names)

    explainer = shap.TreeExplainer(clf_model)
    shap_exp = explainer(X_test_df)

    # Handle binary RF (3D values: n_samples, n_features, 2) vs XGBoost (2D values)
    if shap_exp.values.ndim == 3:
        shap_vals_pos = shap_exp[:, :, 1]
    else:
        shap_vals_pos = shap_exp

    mean_abs_shap = np.abs(shap_vals_pos.values).mean(axis=0)
    shap_importance_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Plot 1: SHAP Beeswarm Summary Plot
    fig_bee = plt.figure(figsize=(10, 6.5))
    shap.plots.beeswarm(shap_vals_pos, max_display=14, show=False)
    plt.title(f"SHAP Feature Impact on Churn Risk ({champion_name}, Held-Out Test Set)", fontsize=12.5, fontweight="bold", pad=12)
    plt.xlabel("SHAP Value (Impact on Log-Odds / Churn Probability)")
    plt.figtext(0.5, -0.02, DATA_SOURCE_ANNOTATION, ha="center", fontsize=8.5, color="#555555")
    plt.tight_layout()
    beeswarm_path = FIGURES_DIR / "churn_shap_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=200, bbox_inches="tight")
    plt.close(fig_bee)

    # Plot 2: SHAP Waterfall Plot for highest-risk held-out test customer
    y_prob_test_champ = champion_pipe.predict_proba(X_test)[:, 1]
    high_risk_idx = int(np.argmax(y_prob_test_champ))
    fig_wf = plt.figure(figsize=(10, 6.0))
    shap.plots.waterfall(shap_vals_pos[high_risk_idx], max_display=12, show=False)
    plt.title(
        f"SHAP Waterfall Explanation — High-Risk Test Customer (Pred Prob={y_prob_test_champ[high_risk_idx]:.1%})",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    plt.xlabel("SHAP Contribution to Churn Prediction")
    plt.figtext(0.5, -0.03, DATA_SOURCE_ANNOTATION, ha="center", fontsize=8.5, color="#555555")
    plt.tight_layout()
    waterfall_path = FIGURES_DIR / "churn_shap_waterfall.png"
    plt.savefig(waterfall_path, dpi=200, bbox_inches="tight")
    plt.close(fig_wf)

    # Plot 3: Held-Out Test ROC Curves + Confusion Matrix
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, pipe in trained_pipelines.items():
        probs = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = model_results[name]["test_roc_auc"]
        axes[0].plot(fpr, tpr, linewidth=2.3, label=f"{name} (Test AUC = {auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Baseline (AUC = 0.500)")
    axes[0].set_title("Held-Out Test Set ROC Curve Comparison", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")

    cm = np.array(champion_metrics["confusion_matrix"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Retained (0)", "Churned (1)"],
        yticklabels=["Retained (0)", "Churned (1)"],
        ax=axes[1],
    )
    axes[1].set_title(f"Confusion Matrix — {champion_name} (Test Set)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("Actual Label")

    fig.suptitle("Churn Classifier Held-Out Evaluation", fontsize=14, fontweight="bold", y=1.02)
    fig.text(0.5, -0.03, DATA_SOURCE_ANNOTATION, ha="center", fontsize=9, color="#555555")
    plt.tight_layout()
    eval_fig_path = FIGURES_DIR / "churn_model_evaluation.png"
    fig.savefig(eval_fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Save structured metrics JSON
    metrics_payload = {
        "champion_model": champion_name,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "overall_churn_rate": round(float(y.mean()), 4),
        "candidates": model_results,
        "top_shap_features": shap_importance_df.head(15).to_dict(orient="records"),
    }
    metrics_path = MODELS_DIR / "churn_model_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    if log_mlflow:
        with mlflow.start_run(run_name=f"Churn_Champion_{champion_name}"):
            mlflow.log_params({"champion_model": champion_name, "random_state": RANDOM_STATE, "n_features": len(feature_names)})
            mlflow.log_metrics({k: v for k, v in champion_metrics.items() if isinstance(v, float)})
            mlflow.log_artifact(str(model_path), artifact_path="models")
            mlflow.log_artifact(str(metrics_path), artifact_path="metrics")
            mlflow.log_artifact(str(beeswarm_path), artifact_path="figures")
            mlflow.log_artifact(str(waterfall_path), artifact_path="figures")
            mlflow.log_artifact(str(eval_fig_path), artifact_path="figures")

    return metrics_payload


if __name__ == "__main__":
    res = train_and_evaluate_churn()
    champ = res["champion_model"]
    m = res["candidates"][champ]
    print(f"Champion: {champ} | Held-out Test ROC-AUC={m['test_roc_auc']:.4f}, F1={m['test_f1']:.4f}")
