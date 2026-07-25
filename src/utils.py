"""
utils.py - Utility functions for the Disease Prediction System.

Provides logging setup, helper decorators, file I/O utilities,
and common constants used across the project.
"""
from __future__ import annotations

import logging
import os
import time
import functools
from pathlib import Path
from typing import Any

# ─────────────────────────────────────────────
# Project-level constants
# ─────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"

# Ensure key directories exist
for _d in (DATASETS_DIR, MODELS_DIR, ASSETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SUPPORTED_DISEASES = {
    "Heart Disease": "heart.csv",
    "Diabetes": "diabetes.csv",
    "Breast Cancer": "breast_cancer.csv",
}

RANDOM_STATE = 42
TEST_SIZE = 0.20

MODEL_NAMES = [
    "Logistic Regression",
    "Support Vector Machine",
    "Random Forest",
    "XGBoost",
]

RISK_THRESHOLDS = {
    "Low":    (0.00, 0.35),
    "Medium": (0.35, 0.65),
    "High":   (0.65, 1.01),
}


# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────

def get_logger(name: str = "disease_prediction") -> logging.Logger:
    """
    Return a configured logger.

    Args:
        name: Logger name (defaults to 'disease_prediction').

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


logger = get_logger()


# ─────────────────────────────────────────────
# Decorators
# ─────────────────────────────────────────────

def timer(func):
    """Decorator that logs the execution time of a function."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info("'%s' completed in %.3f s", func.__name__, elapsed)
        return result

    return wrapper


# ─────────────────────────────────────────────
# Risk level helper
# ─────────────────────────────────────────────

def get_risk_level(probability: float) -> str:
    """
    Map a prediction probability to a human-readable risk level.

    Args:
        probability: Float in [0, 1] representing disease probability.

    Returns:
        One of 'Low', 'Medium', or 'High'.
    """
    for level, (low, high) in RISK_THRESHOLDS.items():
        if low <= probability < high:
            return level
    return "High"


# ─────────────────────────────────────────────
# Dataset target-column map
# ─────────────────────────────────────────────

DATASET_TARGET_MAP: dict = {
    "heart.csv": "target",
    "diabetes.csv": "Outcome",
    "breast_cancer.csv": "diagnosis",
}

DATASET_LABEL_MAP: dict = {
    "heart.csv": {0: "No Heart Disease", 1: "Heart Disease"},
    "diabetes.csv": {0: "No Diabetes", 1: "Diabetes"},
    "breast_cancer.csv": {0: "Benign", 1: "Malignant"},
}


def resolve_dataset_path(filename: str) -> Path:
    """
    Return the absolute path for a dataset file.

    Args:
        filename: Dataset filename (e.g., 'heart.csv').

    Returns:
        :class:`pathlib.Path` object.
    """
    return DATASETS_DIR / filename


def ensure_dir(path: Any) -> Path:
    """
    Ensure a directory exists, creating it if necessary.

    Args:
        path: Directory path (str or Path).

    Returns:
        Resolved :class:`pathlib.Path`.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
