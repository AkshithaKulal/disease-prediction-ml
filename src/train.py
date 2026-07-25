"""
train.py - Model training, hyperparameter tuning, and model persistence.

Trains four classifiers (Logistic Regression, SVM, Random Forest, XGBoost),
performs hyperparameter search, compares them, and saves the best model + scaler.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, List, Optional, Union

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from src.evaluation import evaluate_model
from src.utils import MODELS_DIR, RANDOM_STATE, get_logger, timer

logger = get_logger(__name__)

# ─────────────────────────────────────────────
# Model definitions with hyperparameter grids
# ─────────────────────────────────────────────

MODEL_CONFIGS: dict[str, dict] = {
    "Logistic Regression": {
        "estimator": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            solver="lbfgs",
        ),
        "param_grid": {
            "C": [0.01, 0.1, 1, 10, 100],
            "penalty": ["l2"],
        },
    },
    "Support Vector Machine": {
        "estimator": SVC(
            probability=True,
            random_state=RANDOM_STATE,
        ),
        "param_grid": {
            "C": [0.1, 1, 10],
            "kernel": ["rbf", "linear"],
            "gamma": ["scale", "auto"],
        },
    },
    "Random Forest": {
        "estimator": RandomForestClassifier(
            random_state=RANDOM_STATE,
        ),
        "param_grid": {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 5, 10, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
    },
    "XGBoost": {
        "estimator": XGBClassifier(
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        ),
        "param_grid": {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0],
        },
    },
}


# ─────────────────────────────────────────────
# Single model training with search
# ─────────────────────────────────────────────


def train_single_model(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_iter: int = 10,
    cv: int = 5,
) -> dict[str, Any]:
    """
    Train one model with RandomizedSearchCV and return metrics.

    Args:
        name:    Model name key from MODEL_CONFIGS.
        X_train: Training features (scaled).
        y_train: Training labels.
        X_test:  Test features (scaled).
        y_test:  Test labels.
        n_iter:  Number of parameter settings sampled by RandomizedSearchCV.
        cv:      Number of cross-validation folds.

    Returns:
        Dict with 'name', 'model', 'best_params', 'metrics'.
    """
    config = MODEL_CONFIGS[name]
    estimator = config["estimator"]
    param_grid = config["param_grid"]

    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_grid,
        n_iter=n_iter,
        cv=cv_strategy,
        scoring="roc_auc",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=0,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    metrics = evaluate_model(best_model, X_test, y_test, X_train, y_train)

    logger.info(
        "[%s] best params=%s | test ROC-AUC=%.4f",
        name,
        search.best_params_,
        metrics["roc_auc"],
    )

    return {
        "name": name,
        "model": best_model,
        "best_params": search.best_params_,
        "metrics": metrics,
    }


# ─────────────────────────────────────────────
# Train all models
# ─────────────────────────────────────────────


@timer
def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    selected_models: Optional[List[str]] = None,
    n_iter: int = 10,
    cv: int = 5,
    progress_callback=None,
) -> List[dict]:
    """
    Train all (or a subset of) models and return their results.

    Args:
        X_train:           Training features.
        y_train:           Training labels.
        X_test:            Test features.
        y_test:            Test labels.
        selected_models:   List of model names to train (None = all).
        n_iter:            RandomizedSearchCV iterations.
        cv:                Cross-validation folds.
        progress_callback: Optional callable(current, total, name) for UI updates.

    Returns:
        List of result dicts sorted by descending ROC-AUC.
    """
    names = selected_models or list(MODEL_CONFIGS.keys())
    results = []

    for idx, name in enumerate(names):
        logger.info("Training [%d/%d]: %s …", idx + 1, len(names), name)
        if progress_callback:
            progress_callback(idx, len(names), name)
        result = train_single_model(name, X_train, y_train, X_test, y_test, n_iter, cv)
        results.append(result)

    if progress_callback:
        progress_callback(len(names), len(names), "Done")

    # Sort by ROC-AUC descending
    results.sort(key=lambda r: r["metrics"]["roc_auc"], reverse=True)
    logger.info("Best model: %s (ROC-AUC=%.4f)",
                results[0]["name"], results[0]["metrics"]["roc_auc"])
    return results


# ─────────────────────────────────────────────
# Persistence helpers
# ─────────────────────────────────────────────


def save_model(model: Any, filepath: Union[Path, str]) -> None:
    """
    Persist a trained model to disk using pickle.

    Args:
        model:    Trained sklearn-compatible estimator.
        filepath: Destination path (.pkl).
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(model, f)
    logger.info("Model saved → %s", filepath)


def load_model(filepath: Union[Path, str]) -> Any:
    """
    Load a persisted model from disk.

    Args:
        filepath: Path to the .pkl file.

    Returns:
        Deserialized model object.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    with open(filepath, "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded ← %s", filepath)
    return model


def save_best_model(results: list[dict], scaler, disease_name: str) -> dict:
    """
    Save the best-performing model and its associated scaler.

    Args:
        results:      Sorted list of training results (best first).
        scaler:       Fitted StandardScaler.
        disease_name: Disease label used to build file names.

    Returns:
        Dict with 'model_path' and 'scaler_path'.
    """
    safe_name = disease_name.lower().replace(" ", "_")
    model_path = MODELS_DIR / f"{safe_name}_best_model.pkl"
    scaler_path = MODELS_DIR / f"{safe_name}_scaler.pkl"

    best = results[0]
    save_model(best["model"], model_path)
    save_model(scaler, scaler_path)

    logger.info("Best model (%s) and scaler saved for '%s'.", best["name"], disease_name)
    return {"model_path": model_path, "scaler_path": scaler_path}
