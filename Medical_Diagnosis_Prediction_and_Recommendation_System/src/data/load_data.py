"""Data loading utilities for heart, lung, and kidney datasets.

This module centralizes paths and functions for:
- Loading raw CSVs for EDA and preprocessing
- Loading processed train/test splits created in 02_preprocessing.ipynb

It is designed to match the notebook workflow you implemented.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

# This file lives in src/data/, so project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


# ---------------------------------------------------------------------------
# Raw data loading
# ---------------------------------------------------------------------------


def load_heart_raw() -> pd.DataFrame:
    """Load the raw heart dataset with cleaned column names."""

    df = pd.read_csv(RAW_DATA_DIR / "heart.csv")
    df.columns = df.columns.str.strip()
    return df


def load_lung_raw() -> pd.DataFrame:
    """Load the raw lung dataset with cleaned column names."""

    df = pd.read_csv(RAW_DATA_DIR / "Lung Cancer Dataset.csv")
    df.columns = df.columns.str.strip()
    return df


def load_kidney_raw() -> pd.DataFrame:
    """Load the raw kidney dataset with cleaned column names."""

    df = pd.read_csv(RAW_DATA_DIR / "kidney_disease_dataset.csv")
    df.columns = df.columns.str.strip()
    return df


def load_all_raw() -> Dict[str, pd.DataFrame]:
    """Return a dictionary with all three raw datasets.

    Keys: "heart", "lung", "kidney".
    """

    return {
        "heart": load_heart_raw(),
        "lung": load_lung_raw(),
        "kidney": load_kidney_raw(),
    }


# ---------------------------------------------------------------------------
# Processed data loading (from 02_preprocessing.ipynb)
# ---------------------------------------------------------------------------


def _load_processed_arrays(prefix: str) -> Tuple[object, object, object, object, object]:
    """Internal helper to load processed arrays for a given disease prefix.

    The prefix is one of: "heart", "lung", "kidney".
    Returns: (X_train, y_train, X_test, y_test, preprocessor)
    """

    X_train = joblib.load(PROCESSED_DATA_DIR / f"{prefix}_X_train.pkl")
    y_train = joblib.load(PROCESSED_DATA_DIR / f"{prefix}_y_train.pkl")
    X_test = joblib.load(PROCESSED_DATA_DIR / f"{prefix}_X_test.pkl")
    y_test = joblib.load(PROCESSED_DATA_DIR / f"{prefix}_y_test.pkl")
    preprocessor = joblib.load(PROCESSED_DATA_DIR / f"{prefix}_preprocessor.pkl")
    return X_train, y_train, X_test, y_test, preprocessor


def load_heart_processed():
    """Load processed Heart train/test arrays and preprocessor.

    Returns
    -------
    X_train, y_train, X_test, y_test, preprocessor
    """

    return _load_processed_arrays("heart")


def load_lung_processed():
    """Load processed Lung train/test arrays and preprocessor.

    Returns
    -------
    X_train, y_train, X_test, y_test, preprocessor
    """

    return _load_processed_arrays("lung")


def load_kidney_processed():
    """Load processed Kidney train/test arrays and preprocessor.

    Returns
    -------
    X_train, y_train, X_test, y_test, preprocessor
    """

    return _load_processed_arrays("kidney")
