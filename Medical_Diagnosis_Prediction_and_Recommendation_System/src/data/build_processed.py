"""Build processed datasets for heart, lung, and kidney disease.

This script reads the raw CSV files from ``data/raw/`` and creates
train/test splits plus preprocessing pipelines, then saves them under
``data/processed/`` in the format expected by ``src.data.load_data``:

    {prefix}_X_train.pkl
    {prefix}_y_train.pkl
    {prefix}_X_test.pkl
    {prefix}_y_test.pkl
    {prefix}_preprocessor.pkl

It does **not** modify any files in ``data/raw/``.

Run from the project root (where README.md lives) as:

    python -m src.data.build_processed

(or ``py -m src.data.build_processed`` on some Windows setups).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# This file lives in src/data/, so project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _split_features_target(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into X (features) and y (target), with safe encoding.

    - For numeric targets (e.g. 0/1), keep as-is.
    - For string/binary targets like YES/NO, map to 1/0.
    - For multi-class string targets (kidney dataset), factorize to 0..(n_classes-1).
    """

    df = df.copy()
    df.columns = df.columns.str.strip()

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in columns: {list(df.columns)}")

    y = df[target_col]
    X = df.drop(columns=[target_col])

    # Encode target safely
    if y.dtype == object:
        # Try common YES/NO style first
        unique = set(str(v).strip().upper() for v in y.dropna().unique())
        if unique <= {"YES", "NO"}:
            y = y.astype(str).str.strip().str.upper().map({"NO": 0, "YES": 1})
        else:
            # Generic factorization for multi-class targets
            y, _ = pd.factorize(y)
    return X, y


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create a ColumnTransformer for numeric + categorical columns."""

    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return preprocessor


def _build_and_save_for_dataset(prefix: str, csv_name: str, target_col: str) -> None:
    """Build processed data for a single dataset and save artifacts.

    This will create **both**:
    - Cleaned CSV (one per disease) in ``data/processed/``
    - Numpy/array + preprocessor artifacts as ``.pkl`` files used by the code

    Parameters
    ----------
    prefix : {"heart", "lung", "kidney"}
        Prefix used in output filenames.
    csv_name : str
        Name of the raw CSV in ``data/raw``.
    target_col : str
        Name of the target column in the CSV.
    """

    csv_path = RAW_DATA_DIR / csv_name
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    X, y = _split_features_target(df, target_col=target_col)

    # ------------------------------------------------------------------
    # Save a human-readable cleaned CSV (features + encoded target)
    # ------------------------------------------------------------------
    df_clean = X.copy()
    df_clean[target_col] = y
    clean_csv_path = PROCESSED_DATA_DIR / f"{prefix}_clean.csv"
    df_clean.to_csv(clean_csv_path, index=False)

    # Train/test split (stratified for classification)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    preprocessor = _build_preprocessor(X_train)

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Save artifacts in the format expected by src.data.load_data
    joblib.dump(X_train_proc, PROCESSED_DATA_DIR / f"{prefix}_X_train.pkl")
    joblib.dump(y_train, PROCESSED_DATA_DIR / f"{prefix}_y_train.pkl")
    joblib.dump(X_test_proc, PROCESSED_DATA_DIR / f"{prefix}_X_test.pkl")
    joblib.dump(y_test, PROCESSED_DATA_DIR / f"{prefix}_y_test.pkl")
    joblib.dump(preprocessor, PROCESSED_DATA_DIR / f"{prefix}_preprocessor.pkl")

    print(f"Saved cleaned CSV to {clean_csv_path}")
    print(f"Saved processed data for {prefix!r} to {PROCESSED_DATA_DIR}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Build processed datasets for all three diseases."""

    # 1) Heart disease: target column is numeric 'target'
    _build_and_save_for_dataset("heart", "heart.csv", target_col="target")

    # 2) Lung cancer: target column is 'PULMONARY_DISEASE' (YES/NO)
    _build_and_save_for_dataset(
        "lung",
        "Lung Cancer Dataset.csv",
        target_col="PULMONARY_DISEASE",
    )

    # 3) Kidney disease: target column is 'Target' (multi-class string)
    _build_and_save_for_dataset(
        "kidney",
        "kidney_disease_dataset.csv",
        target_col="Target",
    )


if __name__ == "__main__":  # pragma: no cover
    main()
