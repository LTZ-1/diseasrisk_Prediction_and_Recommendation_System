"""Feature engineering utilities for heart, lung, and kidney datasets.

This module is aligned with section **3.2 Feature Engineering** in your plan.
For now it implements simple, safe transformations and leaves clear hooks for
adding domain-specific features later.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def add_basic_heart_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add basic derived features for the heart dataset.

    Examples (all optional and safe):
    - BMI-like ratio placeholder if weight/height existed (not in this dataset).
    - Age groups (bins).

    Currently, we implement age group bins as an example and return a copy to
    avoid modifying the original DataFrame in-place.
    """

    df_out = df.copy()

    if "age" in df_out.columns:
        df_out["age_group"] = pd.cut(
            df_out["age"],
            bins=[0, 40, 55, 70, np.inf],
            labels=["<=40", "41-55", "56-70", ">70"],
        )

    return df_out


def add_basic_lung_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add basic derived features for the lung dataset.

    Example:
    - Combined smoking exposure (smoking + smoking family history).
    """

    df_out = df.copy()

    smoking_cols = [
        col
        for col in df_out.columns
        if col.upper() in {"SMOKING", "SMOKING_FAMILY_HISTORY"}
    ]
    if smoking_cols:
        df_out["SMOKING_TOTAL"] = df_out[smoking_cols].sum(axis=1)

    return df_out


def add_basic_kidney_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add basic derived features for the kidney dataset.

    Examples:
    - Creatinine-to-eGFR ratio (if both columns are present).
    - Binary flags for extreme lab values.
    """

    df_out = df.copy()

    # Example: creatinine / eGFR if both available
    creat_col = "Serum creatinine (mg/dl)"
    egfr_col = "Estimated Glomerular Filtration Rate (eGFR)"

    if creat_col in df_out.columns and egfr_col in df_out.columns:
        # Avoid division by zero
        df_out["creat_egfr_ratio"] = df_out[creat_col] / (df_out[egfr_col] + 1e-3)

    return df_out


def apply_feature_engineering(
    df: pd.DataFrame,
    disease: str,
) -> pd.DataFrame:
    """Apply appropriate feature engineering for a given disease.

    Parameters
    ----------
    df : pd.DataFrame
        Input raw or preprocessed DataFrame.
    disease : {"heart", "lung", "kidney"}
        Which disease dataset is being processed.
    """

    disease = disease.lower()
    if disease == "heart":
        return add_basic_heart_features(df)
    if disease == "lung":
        return add_basic_lung_features(df)
    if disease == "kidney":
        return add_basic_kidney_features(df)

    raise ValueError(f"Unknown disease type: {disease}")
