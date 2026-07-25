"""
evaluation.py - Model evaluation metrics and reporting utilities.

Computes and formats:
- Accuracy, Precision, Recall, F1
- ROC-AUC
- Cross-validation scores
- Confusion matrix
- Full classification report
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.utils import RANDOM_STATE, get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────
# Core evaluation
# ─────────────────────────────────────────────


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_train: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    cv: int = 5,
) -> dict:
    """
    Compute a comprehensive set of evaluation metrics.

    Args:
        model:   Trained sklearn-compatible estimator.
        X_test:  Test feature matrix.
        y_test:  Test labels.
        X_train: Optional training features (needed for CV scores).
        y_train: Optional training labels (needed for CV scores).
        cv:      Number of cross-validation folds.

    Returns:
        Dict with keys:
        - accuracy, precision, recall, f1, roc_auc
        - cv_scores, cv_mean, cv_std
        - confusion_matrix (2-D array)
        - classification_report (str)
        - y_pred, y_prob
    """
    y_pred = model.predict(X_test)

    # Probability of positive class
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
    else:
        y_prob = y_pred.astype(float)

    # Detect binary vs multiclass
    n_classes = len(np.unique(y_test))
    avg = "binary" if n_classes == 2 else "weighted"
    multi_class = "raise" if n_classes == 2 else "ovr"

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average=avg, zero_division=0)
    rec = recall_score(y_test, y_pred, average=avg, zero_division=0)
    f1 = f1_score(y_test, y_pred, average=avg, zero_division=0)

    try:
        if n_classes == 2:
            auc = roc_auc_score(y_test, y_prob)
        else:
            auc = roc_auc_score(y_test, model.predict_proba(X_test),
                                multi_class=multi_class, average="weighted")
    except Exception:
        auc = 0.0

    # Cross-validation (optional)
    cv_scores = np.array([])
    if X_train is not None and y_train is not None:
        try:
            skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
            X_full = np.vstack([X_train, X_test])
            y_full = np.concatenate([y_train, y_test])
            cv_scores = cross_val_score(model, X_full, y_full,
                                        cv=skf, scoring="accuracy")
        except Exception as exc:
            logger.warning("Cross-validation failed: %s", exc)

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    metrics = {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
        "cv_scores": cv_scores,
        "cv_mean": round(float(cv_scores.mean()), 4) if cv_scores.size else 0.0,
        "cv_std": round(float(cv_scores.std()), 4) if cv_scores.size else 0.0,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }

    logger.info(
        "Metrics — acc=%.4f | prec=%.4f | rec=%.4f | f1=%.4f | auc=%.4f",
        acc, prec, rec, f1, auc,
    )
    return metrics


# ─────────────────────────────────────────────
# Comparison table
# ─────────────────────────────────────────────


def build_comparison_table(results: list[dict]) -> pd.DataFrame:
    """
    Build a styled comparison DataFrame from a list of model results.

    Args:
        results: List of dicts returned by train_all_models.

    Returns:
        DataFrame with one row per model and metric columns.
    """
    rows = []
    for r in results:
        m = r["metrics"]
        rows.append({
            "Model": r["name"],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1 Score": m["f1"],
            "ROC-AUC": m["roc_auc"],
            "CV Mean": m["cv_mean"],
            "CV Std": m["cv_std"],
        })
    df = pd.DataFrame(rows).set_index("Model")
    return df
