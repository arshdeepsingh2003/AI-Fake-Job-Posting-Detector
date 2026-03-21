"""Model training and evaluation for fake job posting detection."""

"""
src/train.py
============
Model training, evaluation, comparison, and persistence.

This module provides:
  - train_model()        : Train a single sklearn-compatible classifier
  - evaluate_model()     : Full evaluation metrics + confusion matrix
  - compare_models()     : Run all models and return a comparison DataFrame
  - save_model()         : Persist model + vectorizer with joblib
  - load_model()         : Reload persisted artifacts

Usage:
    from src.train import compare_models, save_model
"""

import logging
import warnings
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Model Definitions ──────────────────────────────────────────────────────────
def get_models() -> dict:
    """
    Return a dictionary of model name → unfitted estimator.

    Models:
        - Logistic Regression  : Fast, interpretable baseline
        - Random Forest        : Ensemble, handles non-linearity
        - XGBoost              : Gradient-boosted trees (optional import)

    Returns:
        Dict[str, sklearn estimator]
    """
    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",   # handles class imbalance
            random_state=42,
            n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            class_weight="balanced",   # handles class imbalance
            random_state=42,
            n_jobs=-1,
        ),
    }

    # XGBoost is optional — only include if installed
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            scale_pos_weight=9,        # ~9:1 real:fake ratio
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        logger.info("XGBoost detected — added to model lineup.")
    except ImportError:
        logger.info("XGBoost not installed — skipping. "
                    "Run: pip install xgboost")

    return models


# ── Single Model Training ──────────────────────────────────────────────────────
def train_model(model, X_train, y_train, model_name: str = "Model"):
    """
    Fit a single model on training data.

    Args:
        model: Unfitted sklearn-compatible estimator
        X_train: Sparse/dense feature matrix
        y_train: Target labels (0=real, 1=fake)
        model_name: Display name for logging

    Returns:
        Fitted model
    """
    logger.info(f"Training {model_name} ...")
    model.fit(X_train, y_train)
    logger.info(f"{model_name} training complete.")
    return model


# ── Model Evaluation ───────────────────────────────────────────────────────────
def evaluate_model(model,
                   X_test,
                   y_test,
                   model_name: str = "Model",
                   figures_dir: Optional[str] = None) -> dict:
    """
    Evaluate a fitted model and return a metrics dictionary.

    Metrics computed:
        - Accuracy
        - Precision (weighted)
        - Recall (weighted)
        - F1 Score (weighted)
        - ROC-AUC Score
        - Full classification report (printed)
        - Confusion matrix (saved as PNG if figures_dir provided)

    Args:
        model: Fitted estimator
        X_test: Test feature matrix
        y_test: True labels
        model_name: Display name for plots
        figures_dir: If provided, saves confusion matrix PNG here

    Returns:
        Dict with metric name → float
    """
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )

    metrics = {
        "Model":     model_name,
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred,
                                           average="weighted",
                                           zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred,
                                        average="weighted"), 4),
        "F1 Score":  round(f1_score(y_test, y_pred,
                                     average="weighted"), 4),
        "ROC-AUC":   round(roc_auc_score(y_test, y_prob), 4)
                     if y_prob is not None else "N/A",
    }

    logger.info(f"\n{'='*55}")
    logger.info(f"  {model_name} — Evaluation Results")
    logger.info(f"{'='*55}")
    for k, v in metrics.items():
        if k != "Model":
            logger.info(f"  {k:<15}: {v}")

    print(f"\n📊 Classification Report — {model_name}")
    print(classification_report(y_test, y_pred,
                                 target_names=["Real", "Fake"]))

    # Confusion Matrix plot
    if figures_dir:
        _plot_confusion_matrix(y_test, y_pred, model_name, figures_dir)
        if y_prob is not None:
            _plot_roc_curve(y_test, y_prob, model_name, figures_dir)

    return metrics


def _plot_confusion_matrix(y_test, y_pred, model_name: str,
                            figures_dir: str) -> None:
    """Save confusion matrix heatmap to disk."""
    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=["Real", "Fake"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, pad=12)
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_") + "_confusion_matrix.png"
    fig.savefig(Path(figures_dir) / filename, dpi=150)
    plt.close(fig)
    logger.info(f"Confusion matrix saved → {figures_dir}/{filename}")


def _plot_roc_curve(y_test, y_prob, model_name: str,
                    figures_dir: str) -> None:
    """Save ROC curve plot to disk."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc_val:.3f}", color="#2196F3", lw=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}", fontsize=13)
    ax.legend(loc="lower right")
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_") + "_roc_curve.png"
    fig.savefig(Path(figures_dir) / filename, dpi=150)
    plt.close(fig)
    logger.info(f"ROC curve saved → {figures_dir}/{filename}")


# ── Compare All Models ─────────────────────────────────────────────────────────
def compare_models(X_train, X_test, y_train, y_test,
                   figures_dir: str = "reports/figures") -> pd.DataFrame:
    """
    Train and evaluate all models. Return a sorted comparison DataFrame.

    Args:
        X_train / X_test: Feature matrices
        y_train / y_test: Target arrays
        figures_dir: Where to save evaluation plots

    Returns:
        DataFrame sorted by F1 Score (best first), with all metrics
    """
    models   = get_models()
    results  = []
    trained  = {}

    for name, model in models.items():
        fitted = train_model(model, X_train, y_train, name)
        trained[name] = fitted
        metrics = evaluate_model(fitted, X_test, y_test,
                                  model_name=name,
                                  figures_dir=figures_dir)
        results.append(metrics)

    comparison_df = pd.DataFrame(results).set_index("Model")
    comparison_df = comparison_df.sort_values("F1 Score", ascending=False)

    print("\n" + "="*60)
    print("  MODEL COMPARISON (sorted by F1 Score)")
    print("="*60)
    print(comparison_df.to_string())
    print("="*60)

    best_model_name = comparison_df.index[0]
    logger.info(f"\n🏆 Best model: {best_model_name} "
                f"(F1={comparison_df.loc[best_model_name, 'F1 Score']})")

    # Save comparison table
    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(Path(figures_dir) / "model_comparison.csv")
    _plot_model_comparison(comparison_df, figures_dir)

    return comparison_df, trained, best_model_name


def _plot_model_comparison(df: pd.DataFrame, figures_dir: str) -> None:
    """Save a grouped bar chart comparing model metrics."""
    metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1 Score"]
    # Filter only numeric columns that exist
    plot_df = df[[c for c in metrics_to_plot if c in df.columns]].copy()
    # Convert to float safely
    plot_df = plot_df.apply(pd.to_numeric, errors="coerce")

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(plot_df.index))
    width = 0.18
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]

    for i, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
        if metric in plot_df.columns:
            ax.bar(x + i * width, plot_df[metric], width,
                   label=metric, color=color, alpha=0.85)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(plot_df.index, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", fontsize=14, pad=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    fig.savefig(Path(figures_dir) / "model_comparison.png", dpi=150)
    plt.close(fig)
    logger.info(f"Comparison chart saved → {figures_dir}/model_comparison.png")


# ── Save / Load ────────────────────────────────────────────────────────────────
def save_model(model, tfidf, model_name: str,
               models_dir: str = "models") -> dict:
    """
    Persist the trained model and TF-IDF vectorizer to disk.

    Saves:
        models/<model_name>_model.joblib
        models/tfidf_vectorizer.joblib
        models/model_info.json

    Args:
        model: Fitted estimator
        tfidf: Fitted TfidfVectorizer
        model_name: Used in filename
        models_dir: Directory to write artifacts

    Returns:
        Dict with saved file paths
    """
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    safe_name = model_name.lower().replace(" ", "_")

    model_path = Path(models_dir) / f"{safe_name}_model.joblib"
    tfidf_path = Path(models_dir) / "tfidf_vectorizer.joblib"
    info_path  = Path(models_dir) / "model_info.json"

    joblib.dump(model, model_path)
    joblib.dump(tfidf, tfidf_path)

    info = {
        "model_name": model_name,
        "model_file": str(model_path),
        "tfidf_file": str(tfidf_path),
        "model_class": type(model).__name__,
    }
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

    logger.info(f"Model saved   → {model_path}")
    logger.info(f"TF-IDF saved  → {tfidf_path}")
    logger.info(f"Info saved    → {info_path}")

    return info


def load_model(model_name: str, models_dir: str = "models"):
    """
    Load a saved model and TF-IDF vectorizer from disk.

    Args:
        model_name: Must match what was used in save_model()
        models_dir: Directory containing saved artifacts

    Returns:
        Tuple: (model, tfidf)
    """
    safe_name  = model_name.lower().replace(" ", "_")
    model_path = Path(models_dir) / f"{safe_name}_model.joblib"
    tfidf_path = Path(models_dir) / "tfidf_vectorizer.joblib"

    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)

    logger.info(f"Loaded model  ← {model_path}")
    logger.info(f"Loaded TF-IDF ← {tfidf_path}")

    return model, tfidf


if __name__ == "__main__":
    # Quick smoke-test with dummy data
    from sklearn.datasets import make_classification
    from scipy.sparse import csr_matrix

    X, y = make_classification(n_samples=1000, n_features=50,
                                weights=[0.9, 0.1], random_state=42)
    Xs = csr_matrix(X)

    split = int(0.8 * len(y))
    print("Running smoke test...")
    comparison, trained_models, best = compare_models(
        Xs[:split], Xs[split:], y[:split], y[split:]
    )
    print(f"\nBest model: {best}")