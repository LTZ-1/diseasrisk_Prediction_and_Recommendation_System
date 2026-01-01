"""Evaluation utilities for classification models.

This module implements metric computation in line with **3.4 Model Evaluation**.
Plotting functions (confusion matrix, ROC, PR) are placed in
`src/visualization/plots.py` to keep concerns separated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


@dataclass
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None


def compute_classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_proba: Any | None = None,
) -> ClassificationMetrics:
    """Compute standard classification metrics.

    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    y_proba : array-like, optional
        Predicted probabilities for the positive class (for ROC-AUC).
    """

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    roc = roc_auc_score(y_true, y_proba) if y_proba is not None else None

    return ClassificationMetrics(
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1=f1,
        roc_auc=roc,
    )
