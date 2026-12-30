"""Model training, loading, and prediction logic."""

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_prediction_api.config import settings

logger = logging.getLogger(__name__)

# Feature names for California Housing dataset
FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

TARGET_NAME = "MedHouseVal"


def create_pipeline() -> Pipeline:
    """Create the ML pipeline with preprocessing and model."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_model(save_path: Path | None = None) -> Pipeline:
    """Train the model on California Housing dataset and save it.

    Args:
        save_path: Path to save the trained model. Defaults to settings.model_path.

    Returns:
        Trained pipeline.
    """
    if save_path is None:
        save_path = settings.model_path

    logger.info("Loading California Housing dataset...")
    data = fetch_california_housing(as_frame=True)
    X = data.data[FEATURE_NAMES]
    y = data.target

    logger.info("Splitting data into train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    logger.info("Creating and training pipeline...")
    pipeline = create_pipeline()
    pipeline.fit(X_train, y_train)

    # Evaluate
    train_score = pipeline.score(X_train, y_train)
    test_score = pipeline.score(X_test, y_test)
    logger.info(f"Train R² score: {train_score:.4f}")
    logger.info(f"Test R² score: {test_score:.4f}")

    # Ensure directory exists
    save_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving model to {save_path}...")
    joblib.dump(pipeline, save_path)

    return pipeline


def load_model(model_path: Path | None = None) -> Pipeline:
    """Load the trained model from disk.

    Args:
        model_path: Path to the saved model. Defaults to settings.model_path.

    Returns:
        Loaded pipeline.

    Raises:
        FileNotFoundError: If model file doesn't exist.
    """
    if model_path is None:
        model_path = settings.model_path

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run training first."
        )

    logger.info(f"Loading model from {model_path}...")
    pipeline: Pipeline = joblib.load(model_path)
    return pipeline


def predict(pipeline: Pipeline, features: dict[str, float]) -> float:
    """Make a prediction using the trained pipeline.

    Args:
        pipeline: Trained ML pipeline.
        features: Dictionary of feature names to values.

    Returns:
        Predicted value.

    Raises:
        ValueError: If any feature value is not finite.
    """
    # Validate all features are finite
    for name, value in features.items():
        if not np.isfinite(value):
            raise ValueError(f"Feature '{name}' must be a finite number, got {value}")

    # Convert to DataFrame with correct column order
    X = pd.DataFrame([features], columns=FEATURE_NAMES)
    prediction = pipeline.predict(X)[0]
    return float(prediction)


def get_model_info(pipeline: Pipeline) -> dict[str, Any]:
    """Get model metadata.

    Args:
        pipeline: Trained ML pipeline.

    Returns:
        Dictionary with model information.
    """
    regressor = pipeline.named_steps["regressor"]
    return {
        "model_version": settings.model_version,
        "model_type": type(regressor).__name__,
        "features": FEATURE_NAMES,
        "target": TARGET_NAME,
        "n_estimators": getattr(regressor, "n_estimators", None),
        "max_depth": getattr(regressor, "max_depth", None),
    }