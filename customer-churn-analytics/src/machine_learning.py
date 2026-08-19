"""Machine learning churn prediction pipeline.

Trains and evaluates Logistic Regression and Random Forest classifiers on the
customer churn dataset, and produces evaluation reports and charts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src import FIGURES_DIR, RESULTS_DIR

# Styling constants matching visualization.py
ACCENT = "#1565c0"
SECOND = "#6a1b9a"
CHURN_RED = "#c62828"
RETAIN_GREEN = "#2e7d32"


def preprocess_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Preprocess the dataset for machine learning.

    Maps binary variables, one-hot encodes multi-class categorical variables,
    drops non-predictive keys, and returns features X and target y.
    """
    data = df.copy()

    # Drop customer ID if present
    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])

    # Extract target
    if "Churn" not in data.columns:
        raise ValueError("Target column 'Churn' not found in DataFrame.")
    y = data["Churn"].map({"Yes": 1, "No": 0})
    data = data.drop(columns=["Churn"])

    # Drop derived analytical features if they exist to avoid collinearity
    analytical_cols = [
        "tenure_group",
        "monthly_charge_group",
        "total_services",
        "customer_value_segment",
    ]
    for col in analytical_cols:
        if col in data.columns:
            data = data.drop(columns=[col])

    # Convert binary columns to 0/1
    binary_cols = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for col in binary_cols:
        if col in data.columns:
            if col == "gender":
                data[col] = data[col].map({"Female": 1, "Male": 0})
            else:
                data[col] = data[col].map({"Yes": 1, "No": 0})

    # One-hot encode multi-class categorical columns
    cat_cols = [
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaymentMethod",
    ]
    # Filter to only columns that are actually present
    cat_cols = [col for col in cat_cols if col in data.columns]
    data = pd.get_dummies(data, columns=cat_cols, drop_first=True, dtype=int)

    feature_names = list(data.columns)
    return data, y, feature_names


def run_ml_pipeline(
    df: pd.DataFrame,
    fig_dir: Path = FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    """Execute the end-to-end Machine Learning pipeline.

    Preprocesses data, splits train/test, scales numerical columns, trains
    Logistic Regression and Random Forest models, computes evaluation metrics,
    and generates figures.
    """
    # Preprocess
    X, y, feature_names = preprocess_data(df)

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale numeric columns
    scaler = StandardScaler()
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    # Ensure columns exist before scaling
    existing_numeric = [col for col in numeric_cols if col in X_train.columns]
    if existing_numeric:
        X_train[existing_numeric] = scaler.fit_transform(X_train[existing_numeric])
        X_test[existing_numeric] = scaler.transform(X_test[existing_numeric])

    # Train Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)

    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    # Predictions
    lr_pred = lr.predict(X_test)
    lr_prob = lr.predict_proba(X_test)[:, 1]

    rf_pred = rf.predict(X_test)
    rf_prob = rf.predict_proba(X_test)[:, 1]

    # Metrics
    metrics = {
        "Logistic Regression": {
            "accuracy": float(accuracy_score(y_test, lr_pred)),
            "precision": float(precision_score(y_test, lr_pred)),
            "recall": float(recall_score(y_test, lr_pred)),
            "f1": float(f1_score(y_test, lr_pred)),
            "roc_auc": float(roc_auc_score(y_test, lr_prob)),
        },
        "Random Forest": {
            "accuracy": float(accuracy_score(y_test, rf_pred)),
            "precision": float(precision_score(y_test, rf_pred)),
            "recall": float(recall_score(y_test, rf_pred)),
            "f1": float(f1_score(y_test, rf_pred)),
            "roc_auc": float(roc_auc_score(y_test, rf_prob)),
        },
    }

    # Save metrics JSON
    metrics_path = results_dir / "machine_learning_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Generate and save plots
    plot_roc_curves(y_test, lr_prob, rf_prob, fig_dir)
    plot_feature_importances(rf, feature_names, fig_dir)
    plot_lr_coefficients(lr, feature_names, fig_dir)

    # Save markdown report
    save_ml_report(metrics, results_dir)

    return metrics


def plot_roc_curves(
    y_test: pd.Series,
    lr_prob: np.ndarray,
    rf_prob: np.ndarray,
    fig_dir: Path,
) -> Path:
    """Plot ROC curves for both models on a single chart."""
    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)

    lr_auc = roc_auc_score(y_test, lr_prob)
    rf_auc = roc_auc_score(y_test, rf_prob)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        lr_fpr,
        lr_tpr,
        label=f"Logistic Regression (AUC = {lr_auc:.3f})",
        color=ACCENT,
        linewidth=2,
    )
    ax.plot(
        rf_fpr,
        rf_tpr,
        label=f"Random Forest (AUC = {rf_auc:.3f})",
        color=SECOND,
        linewidth=2,
    )
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)

    path = fig_dir / "17_roc_curve.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_feature_importances(
    rf_model: RandomForestClassifier,
    feature_names: List[str],
    fig_dir: Path,
) -> Path:
    """Plot the top 10 feature importances for Random Forest."""
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:10]

    names = [feature_names[i] for i in indices]
    values = importances[indices]

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=values, y=names, hue=names, palette="viridis", legend=False, ax=ax)
    ax.set_xlabel("Gini Importance Score", fontsize=11)
    ax.set_title("Random Forest - Top 10 Feature Importances", fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)

    path = fig_dir / "18_rf_feature_importances.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_lr_coefficients(
    lr_model: LogisticRegression,
    feature_names: List[str],
    fig_dir: Path,
) -> Path:
    """Plot the highest-magnitude coefficients of the Logistic Regression model."""
    coefs = lr_model.coef_[0]
    indices = np.argsort(np.abs(coefs))[::-1][:10]

    names = [feature_names[i] for i in indices]
    values = coefs[indices]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [CHURN_RED if v > 0 else RETAIN_GREEN for v in values]
    sns.barplot(x=values, y=names, hue=names, palette=colors, legend=False, ax=ax)
    ax.set_xlabel("Coefficient Weight (Log-Odds Impact)", fontsize=11)
    ax.set_title("Logistic Regression - Top 10 Coefficients", fontsize=13, fontweight="bold")
    ax.axvline(0, color="black", linestyle="-", linewidth=0.8, alpha=0.7)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)

    # Add red/green legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=CHURN_RED, label="Increases Churn Risk"),
        Patch(facecolor=RETAIN_GREEN, label="Decreases Churn Risk"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")

    path = fig_dir / "19_lr_coefficients.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_ml_report(metrics: Dict[str, Dict[str, float]], results_dir: Path) -> Path:
    """Save machine learning report to markdown file."""
    lines = [
        "# Machine Learning Model Evaluation Report",
        "",
        "This report compares the performance of **Logistic Regression** and **Random Forest** classification models in predicting customer churn.",
        "",
        "## Performance Metrics Comparison",
        "",
        "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for model_name, model_metrics in metrics.items():
        lines.append(
            f"| **{model_name}** | "
            f"{model_metrics['accuracy']:.2%} | "
            f"{model_metrics['precision']:.2%} | "
            f"{model_metrics['recall']:.2%} | "
            f"{model_metrics['f1']:.2%} | "
            f"{model_metrics['roc_auc']:.3f} |"
        )
    lines.append("")

    lines.append("## Analysis of Key Predictors")
    lines.append("")
    lines.append("1. **ROC Curves:** The ROC curves evaluate the true positive rate versus false positive rate trade-offs. Check the plotted curve in `reports/figures/17_roc_curve.png`.")
    lines.append("2. **Random Forest Feature Importance:** Measures which features contribute the most Gini impurity reduction. Check `reports/figures/18_rf_feature_importances.png`.")
    lines.append("3. **Logistic Regression Coefficients:** Measures log-odds impact of predictors. A positive coefficient indicates higher risk of churn, whereas a negative coefficient shows higher retention. Check `reports/figures/19_lr_coefficients.png`.")

    path = results_dir / "machine_learning_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
