"""
preprocessing.py - Data loading, cleaning, and feature engineering pipeline.

Handles:
- CSV loading with basic validation
- Missing value imputation
- Duplicate removal
- Categorical encoding
- Feature scaling (StandardScaler)
- Train / test splitting
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils import (
    DATASET_TARGET_MAP,
    RANDOM_STATE,
    TEST_SIZE,
    get_logger,
    timer,
)

logger = get_logger(__name__)


# ─────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────


def load_dataset(
    source: Union[str, Path, io.BytesIO],
    filename: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load a CSV dataset from a file path or an in-memory buffer.

    Args:
        source:   File path (str / Path) or BytesIO from Streamlit uploader.
        filename: Original filename — used to resolve the target column when
                  *source* is a BytesIO buffer.

    Returns:
        Raw :class:`pd.DataFrame`.

    Raises:
        ValueError: If the source cannot be read or the file is empty.
    """
    try:
        df = pd.read_csv(source)
        if df.empty:
            raise ValueError("Loaded dataset is empty.")
        logger.info("Dataset loaded — shape: %s", df.shape)
        return df
    except Exception as exc:
        logger.error("Failed to load dataset: %s", exc)
        raise


# ─────────────────────────────────────────────
# Cleaning
# ─────────────────────────────────────────────


@timer
def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform basic data cleaning:
    - Drop fully-duplicate rows.
    - Impute numeric columns with their median.
    - Impute categorical columns with their mode.

    Args:
        df: Raw DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    initial_shape = df.shape

    # Remove exact duplicates
    df = df.drop_duplicates()
    dropped = initial_shape[0] - df.shape[0]
    if dropped:
        logger.info("Removed %d duplicate row(s).", dropped)

    # Impute missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    for col in numeric_cols:
        n_missing = df[col].isna().sum()
        if n_missing:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info("Imputed %d missing value(s) in '%s' with median %.4f.",
                        n_missing, col, median_val)

    for col in categorical_cols:
        n_missing = df[col].isna().sum()
        if n_missing:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            logger.info("Imputed %d missing value(s) in '%s' with mode '%s'.",
                        n_missing, col, mode_val)

    logger.info("Cleaning complete — shape: %s → %s", initial_shape, df.shape)
    return df


# ─────────────────────────────────────────────
# Target resolution
# ─────────────────────────────────────────────


def resolve_target_column(df: pd.DataFrame, filename: str) -> str:
    """
    Return the name of the target column for a given dataset.

    Priority:
    1. Lookup in DATASET_TARGET_MAP.
    2. Fall back to the last column.

    Args:
        df:       DataFrame.
        filename: CSV filename (e.g. 'heart.csv').

    Returns:
        Target column name.
    """
    target = DATASET_TARGET_MAP.get(filename)
    if target and target in df.columns:
        return target
    # Fallback: last column
    target = df.columns[-1]
    logger.warning("Target column not found in map; using last column: '%s'.", target)
    return target


# ─────────────────────────────────────────────
# Encoding
# ─────────────────────────────────────────────


def encode_features(
    df: pd.DataFrame,
    target_col: str,
) -> tuple[pd.DataFrame, Optional[LabelEncoder]]:
    """
    Label-encode categorical columns and encode a non-numeric target.

    Args:
        df:         Cleaned DataFrame.
        target_col: Name of the target column.

    Returns:
        Tuple of (encoded DataFrame, target LabelEncoder or None).
    """
    df = df.copy()
    target_encoder: Optional[LabelEncoder] = None

    # Encode categorical features (excluding target)
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    cat_cols = [c for c in cat_cols if c != target_col]

    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        logger.info("Label-encoded feature column: '%s'.", col)

    # Encode target if non-numeric
    if df[target_col].dtype == object:
        target_encoder = LabelEncoder()
        df[target_col] = target_encoder.fit_transform(df[target_col].astype(str))
        logger.info("Encoded target column '%s'.", target_col)

    return df, target_encoder


# ─────────────────────────────────────────────
# Split & scale
# ─────────────────────────────────────────────


@timer
def split_and_scale(
    df: pd.DataFrame,
    target_col: str,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    StandardScaler, list,
]:
    """
    Split the dataset into train/test sets and apply StandardScaler.

    Args:
        df:         Encoded DataFrame.
        target_col: Target column name.

    Returns:
        (X_train, X_test, y_train, y_test, scaler, feature_names)
    """
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].values.astype(np.float64)
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    logger.info(
        "Split — train: %d | test: %d | features: %d",
        len(X_train), len(X_test), len(feature_cols),
    )
    return X_train, X_test, y_train, y_test, scaler, feature_cols


# ─────────────────────────────────────────────
# Full pipeline
# ─────────────────────────────────────────────


@timer
def run_preprocessing_pipeline(
    source: Union[str, Path, io.BytesIO],
    filename: str,
) -> dict:
    """
    Execute the complete preprocessing pipeline end-to-end.

    Args:
        source:   File path or BytesIO buffer.
        filename: Original CSV filename.

    Returns:
        Dictionary with keys:
        - df_raw, df_clean, df_encoded
        - X_train, X_test, y_train, y_test
        - scaler, feature_names, target_col
        - target_encoder
    """
    df_raw = load_dataset(source, filename)
    df_clean = clean_dataset(df_raw.copy())
    target_col = resolve_target_column(df_clean, filename)
    df_encoded, target_encoder = encode_features(df_clean, target_col)
    X_train, X_test, y_train, y_test, scaler, feature_names = split_and_scale(
        df_encoded, target_col
    )

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "df_encoded": df_encoded,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": feature_names,
        "target_col": target_col,
        "target_encoder": target_encoder,
    }
