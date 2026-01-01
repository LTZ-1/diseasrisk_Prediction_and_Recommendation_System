"""Plotting utilities for evaluation and EDA visualizations.

This module supports **3.1 Visualization** and **3.4 Model Evaluation** by
providing reusable functions for:
- Confusion matrix heatmaps
- ROC curves
- Precision–Recall curves
- Feature importance barplots (for tree-based models)
"""

from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve


sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------


def plot_confusion_matrix(
    y_true,
    y_pred,
    title: str = "Confusion Matrix",
    figsize: tuple[int, int] = (4, 4),
) -> None:
    """Plot a confusion matrix heatmap."""

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# ROC and Precision–Recall curves
# ---------------------------------------------------------------------------


def plot_roc_curve(
    y_true,
    y_proba,
    title: str = "ROC Curve",
    label: str | None = None,
    figsize: tuple[int, int] = (5, 4),
) -> None:
    """Plot a ROC curve given true labels and predicted probabilities."""

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure(figsize=figsize)
    plt.plot(fpr, tpr, label=label or "ROC")
    plt.plot([0, 1], [0, 1], "k--")
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    if label:
        plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()


def plot_precision_recall_curve(
    y_true,
    y_proba,
    title: str = "Precision–Recall Curve",
    figsize: tuple[int, int] = (5, 4),
) -> None:
    """Plot a Precision–Recall curve."""

    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    plt.figure(figsize=figsize)
    plt.plot(rec, prec)
    plt.title(title)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------


def plot_feature_importances(
    importances: np.ndarray,
    feature_names: Iterable[str],
    top_n: int = 20,
    title: str = "Top Feature Importances",
    figsize: tuple[int, int] = (8, 6),
) -> None:
    """Bar plot of top-N feature importances.

    Parameters
    ----------
    importances : array-like
        Importance values (e.g., from RandomForest.feature_importances_).
    feature_names : iterable of str
        Names corresponding to the importances.
    top_n : int
        Number of top features to display.
    """

    importances = np.asarray(importances)
    feature_names = np.asarray(list(feature_names))

    idx = np.argsort(importances)[::-1][:top_n]

    plt.figure(figsize=figsize)
    sns.barplot(x=importances[idx], y=feature_names[idx])
    plt.title(title)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()
