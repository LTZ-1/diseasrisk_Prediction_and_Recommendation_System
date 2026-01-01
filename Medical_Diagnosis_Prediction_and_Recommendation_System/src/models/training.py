"""Model training utilities for heart, lung, and kidney disease models.

This module is aligned with section **3.3 Model Training** in your plan and
matches the logic in `03_modeling.ipynb`:

- Baseline model: Logistic Regression
- Tuned model: RandomForestClassifier with GridSearchCV + StratifiedKFold
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold


RANDOM_STATE = 42
N_FOLDS = 5


@dataclass
class TrainResult:
    """Container for training results for a single model."""

    model: Any
    best_params: Dict[str, Any] | None
    best_score: float | None


def train_baseline_logistic(X_train, y_train) -> TrainResult:
    """Train a baseline Logistic Regression classifier.

    Parameters
    ----------
    X_train, y_train : array-like
        Training data.
    """

    log_reg = LogisticRegression(max_iter=1000, n_jobs=-1, random_state=RANDOM_STATE)
    log_reg.fit(X_train, y_train)
    return TrainResult(model=log_reg, best_params=None, best_score=None)


def train_tuned_random_forest(
    X_train,
    y_train,
    param_grid: Dict[str, Any] | None = None,
    scoring: str | None = None,
    n_folds: int = N_FOLDS,
) -> TrainResult:
    """Train a tuned RandomForestClassifier with GridSearchCV.

    Parameters
    ----------
    X_train, y_train : array-like
        Training data.
    param_grid : dict, optional
        Hyperparameter grid. If None, a reasonable default is used.
    scoring : str, optional
        Scoring metric for cross-validation. If None, uses 'f1' for binary or 'f1_macro' for multiclass.
    n_folds : int, default N_FOLDS
        Number of CV folds (StratifiedKFold).
    """

    if scoring is None:
        # Determine if multiclass
        unique_labels = np.unique(y_train)
        if len(unique_labels) > 2:
            scoring = "f1_macro"
        else:
            scoring = "f1"

    if param_grid is None:
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 5],
        }

    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)

    grid = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        verbose=0,
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_params = grid.best_params_
    best_score = grid.best_score_

    return TrainResult(model=best_model, best_params=best_params, best_score=best_score)
