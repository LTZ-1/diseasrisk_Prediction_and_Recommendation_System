"""Train and save disease models for heart, lung, and kidney.

This script expects that processed data has already been generated via
``python -m src.data.build_processed`` and saved under ``data/processed``.

It will:
- Load processed train arrays for each disease
- Train a tuned RandomForestClassifier using src.models.training
- Save the trained model to ``models/{prefix}_model.pkl``

Run from the project root (where README.md lives):

    python -m src.models.build_models

(or ``py -m src.models.build_models`` on some Windows setups).
"""

from __future__ import annotations

from pathlib import Path

import joblib

from src.data.load_data import (
    load_heart_processed,
    load_lung_processed,
    load_kidney_processed,
)
from src.models.training import train_tuned_random_forest


# This file lives in src/models/, so project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def _train_and_save(prefix: str, loader_func) -> None:
    """Train a RandomForest model for a given disease and save it.

    Parameters
    ----------
    prefix : {"heart", "lung", "kidney"}
        Name prefix used for saving the model file.
    loader_func : callable
        One of ``load_heart_processed``, ``load_lung_processed``,
        ``load_kidney_processed``.
    """

    print(f"=== Training model for {prefix} ===")
    X_train, y_train, X_test, y_test, preprocessor = loader_func()

    # Train tuned RandomForest using cross-validation
    result = train_tuned_random_forest(X_train, y_train)

    model_path = MODELS_DIR / f"{prefix}_model.pkl"
    joblib.dump(result.model, model_path)
    print(f"Saved {prefix} model to {model_path}")


def main() -> None:
    """Train and save models for all diseases."""

    _train_and_save("heart", load_heart_processed)
    _train_and_save("lung", load_lung_processed)
    _train_and_save("kidney", load_kidney_processed)


if __name__ == "__main__":  # pragma: no cover
    main()
