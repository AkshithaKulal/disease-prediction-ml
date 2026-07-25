"""
predict.py - Prediction engine for single samples and batch CSV files.

Provides:
- Single-patient prediction with probability and risk level
- Batch prediction from a DataFrame
- Feature alignment helper for uploaded custom datasets
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.utils import DATASET_LABEL_MAP, get_logger, get_risk_level
from src.train import load_model

logger = get_logger(__name__)


# ─────────────────────────────────────────────
# Single prediction
# ─────────────────────────────────────────────


def predict_single(
    model: Any,
    scaler: Any,
    feature_values: dict[str, float],
    feature_names: list[str],
    label_map: Optional[dict] = None,
) -> dict:
    """
    Predict the disease status for a single patient.

    Args:
        model:          Trained sklearn-compatible estimator.
        scaler:         Fitted StandardScaler.
        feature_values: Dict mapping feature name → raw numeric value.
        feature_names:  Ordered list of feature names used during training.
        label_map:      Optional {0: 'No Disease', 1: 'Disease'} mapping.

    Returns:
        Dict with:
        - predicted_class (int)
        - predicted_label (str)
        - probability (float)
        - risk_level (str)
        - confidence (float, same as probability)
        - all_probabilities (array)
    """
    # Build input vector in the correct order
    try:
        x = np.array([[feature_values[f] for f in feature_names]], dtype=np.float64)
    except KeyError as missing:
        raise ValueError(f"Missing feature in input: {missing}") from missing

    x_scaled = scaler.transform(x)
    pred_class = int(model.predict(x_scaled)[0])

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_scaled)[0]
        probability = float(proba[1]) if len(proba) == 2 else float(proba[pred_class])
        all_probs = proba
    elif hasattr(model, "decision_function"):
        score = model.decision_function(x_scaled)[0]
        probability = float(1 / (1 + np.exp(-score)))  # sigmoid
        all_probs = np.array([1 - probability, probability])
    else:
        probability = float(pred_class)
        all_probs = np.array([1 - probability, probability])

    risk = get_risk_level(probability)

    label = (
        label_map.get(pred_class, str(pred_class))
        if label_map
        else str(pred_class)
    )

    logger.info(
        "Single prediction → class=%d | label=%s | prob=%.4f | risk=%s",
        pred_class, label, probability, risk,
    )

    return {
        "predicted_class": pred_class,
        "predicted_label": label,
        "probability": round(probability, 4),
        "risk_level": risk,
        "confidence": round(probability, 4),
        "all_probabilities": all_probs,
    }


# ─────────────────────────────────────────────
# Batch prediction
# ─────────────────────────────────────────────


def predict_batch(
    model: Any,
    scaler: Any,
    df: pd.DataFrame,
    feature_names: list[str],
    label_map: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Run predictions on an entire DataFrame.

    Args:
        model:        Trained estimator.
        scaler:       Fitted StandardScaler.
        df:           DataFrame with at least the required feature columns.
        feature_names: Feature columns used during training.
        label_map:     Optional label mapping.

    Returns:
        Original DataFrame with appended columns:
        - Predicted_Class, Predicted_Label, Probability, Risk_Level
    """
    df = df.copy()
    missing_cols = [f for f in feature_names if f not in df.columns]
    if missing_cols:
        raise ValueError(f"Batch input is missing columns: {missing_cols}")

    X = df[feature_names].values.astype(np.float64)
    X_scaled = scaler.transform(X)

    preds = model.predict(X_scaled).astype(int)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)
        if proba.shape[1] == 2:
            probabilities = proba[:, 1]
        else:
            probabilities = proba[np.arange(len(preds)), preds]
    else:
        probabilities = preds.astype(float)

    df["Predicted_Class"] = preds
    df["Predicted_Label"] = [
        (label_map.get(p, str(p)) if label_map else str(p)) for p in preds
    ]
    df["Probability"] = np.round(probabilities, 4)
    df["Risk_Level"] = [get_risk_level(p) for p in probabilities]

    logger.info("Batch prediction complete — %d rows processed.", len(df))
    return df


# ─────────────────────────────────────────────
# Load artefacts helper
# ─────────────────────────────────────────────


def load_artefacts(disease_name: str) -> tuple[Any, Any]:
    """
    Load the saved model and scaler for a given disease.

    Args:
        disease_name: e.g. 'Heart Disease', 'Diabetes', 'Breast Cancer'.

    Returns:
        (model, scaler) tuple.
    """
    from src.utils import MODELS_DIR
    safe = disease_name.lower().replace(" ", "_")
    model = load_model(MODELS_DIR / f"{safe}_best_model.pkl")
    scaler = load_model(MODELS_DIR / f"{safe}_scaler.pkl")
    return model, scaler
