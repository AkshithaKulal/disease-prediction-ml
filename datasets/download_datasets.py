"""
download_datasets.py - Download public medical datasets from sklearn or UCI.

Run once before starting the application:
    python datasets/download_datasets.py

Datasets:
- Heart Disease  (UCI via sklearn)
- Diabetes       (Pima Indians — sklearn/built-in)
- Breast Cancer  (Wisconsin — sklearn built-in)
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

DATASETS_DIR = Path(__file__).parent


def download_heart_disease() -> None:
    """Download UCI Heart Disease dataset and save as heart.csv."""
    print("Downloading Heart Disease dataset …")
    try:
        # Use sklearn fetch_openml for UCI Heart Disease
        from sklearn.datasets import fetch_openml
        data = fetch_openml(name="heart", version=1, as_frame=True, parser="auto")
        df = data.frame.copy()

        # Normalise target column
        target_col = data.target_names[0] if hasattr(data, "target_names") else "target"
        if target_col not in df.columns:
            df[target_col] = data.target

        # Ensure target is binary 0/1
        df[target_col] = (df[target_col].astype(str).str.strip().replace(
            {"1": 1, "2": 1, "3": 1, "4": 1, "0": 0, ">50_1": 1, "<=50": 0}
        )).astype(int)

        df.to_csv(DATASETS_DIR / "heart.csv", index=False)
        print(f"  ✅ Saved heart.csv — shape: {df.shape}")

    except Exception as exc:
        print(f"  ⚠️  Fetch failed ({exc}). Generating synthetic heart data …")
        _generate_synthetic_heart()


def _generate_synthetic_heart() -> None:
    """Generate a synthetic Heart Disease dataset for testing."""
    rng = np.random.default_rng(42)
    n = 303
    df = pd.DataFrame({
        "age":      rng.integers(29, 77, n),
        "sex":      rng.integers(0, 2, n),
        "cp":       rng.integers(0, 4, n),
        "trestbps": rng.integers(94, 200, n),
        "chol":     rng.integers(126, 564, n),
        "fbs":      rng.integers(0, 2, n),
        "restecg":  rng.integers(0, 3, n),
        "thalach":  rng.integers(71, 202, n),
        "exang":    rng.integers(0, 2, n),
        "oldpeak":  rng.uniform(0, 6.2, n).round(1),
        "slope":    rng.integers(0, 3, n),
        "ca":       rng.integers(0, 5, n),
        "thal":     rng.integers(0, 4, n),
        "target":   rng.integers(0, 2, n),
    })
    df.to_csv(DATASETS_DIR / "heart.csv", index=False)
    print(f"  ✅ Synthetic heart.csv saved — shape: {df.shape}")


def download_diabetes() -> None:
    """Download Pima Indians Diabetes dataset and save as diabetes.csv."""
    print("Downloading Diabetes dataset …")
    try:
        from sklearn.datasets import fetch_openml
        data = fetch_openml(name="diabetes", version=1, as_frame=True, parser="auto")
        df = data.frame.copy()
        # Rename target to 'Outcome'
        if "class" in df.columns:
            df = df.rename(columns={"class": "Outcome"})
        df["Outcome"] = (df["Outcome"].astype(str).str.strip()
                         .map({"tested_positive": 1, "tested_negative": 0, "1": 1, "0": 0})
                         .fillna(df["Outcome"].astype(int)))
        df.to_csv(DATASETS_DIR / "diabetes.csv", index=False)
        print(f"  ✅ Saved diabetes.csv — shape: {df.shape}")
    except Exception as exc:
        print(f"  ⚠️  Fetch failed ({exc}). Generating synthetic diabetes data …")
        _generate_synthetic_diabetes()


def _generate_synthetic_diabetes() -> None:
    rng = np.random.default_rng(42)
    n = 768
    df = pd.DataFrame({
        "Pregnancies":              rng.integers(0, 18, n),
        "Glucose":                  rng.integers(0, 200, n),
        "BloodPressure":            rng.integers(0, 122, n),
        "SkinThickness":            rng.integers(0, 99, n),
        "Insulin":                  rng.integers(0, 846, n),
        "BMI":                      rng.uniform(0, 67.1, n).round(1),
        "DiabetesPedigreeFunction": rng.uniform(0.08, 2.42, n).round(3),
        "Age":                      rng.integers(21, 82, n),
        "Outcome":                  rng.integers(0, 2, n),
    })
    df.to_csv(DATASETS_DIR / "diabetes.csv", index=False)
    print(f"  ✅ Synthetic diabetes.csv saved — shape: {df.shape}")


def download_breast_cancer() -> None:
    """Download Wisconsin Breast Cancer dataset and save as breast_cancer.csv."""
    print("Downloading Breast Cancer dataset …")
    try:
        from sklearn.datasets import load_breast_cancer
        raw = load_breast_cancer(as_frame=True)
        df = raw.frame.copy()
        # Map numeric target to 'diagnosis': 0=Benign, 1=Malignant
        df = df.rename(columns={"target": "diagnosis"})
        # sklearn encodes: 0=malignant, 1=benign; flip to clinical convention
        df["diagnosis"] = 1 - df["diagnosis"]
        df.to_csv(DATASETS_DIR / "breast_cancer.csv", index=False)
        print(f"  ✅ Saved breast_cancer.csv — shape: {df.shape}")
    except Exception as exc:
        print(f"  ⚠️  Failed ({exc}).")
        sys.exit(1)


if __name__ == "__main__":
    download_heart_disease()
    download_diabetes()
    download_breast_cancer()
    print("\n🎉 All datasets ready in", DATASETS_DIR)
