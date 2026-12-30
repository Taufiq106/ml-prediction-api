"""Tests for the ML Prediction API."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml_prediction_api.main import app
from ml_prediction_api.model import FEATURE_NAMES, create_pipeline


@pytest.fixture
def sample_features():
    """Sample input features for testing (California Housing dataset)."""
    return {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.9841,
        "AveBedrms": 1.0238,
        "Population": 322.0,
        "AveOccup": 2.5556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    }


@pytest.fixture
def trained_model(tmp_path):
    """Create a trained model for testing."""
    pipeline = create_pipeline()
    # Generate synthetic data for quick training
    np.random.seed(42)
    n_samples = 100
    X = pd.DataFrame(
        np.random.rand(n_samples, len(FEATURE_NAMES)) * 10,
        columns=FEATURE_NAMES,
    )
    y = np.random.rand(n_samples) * 5
    pipeline.fit(X, y)
    return pipeline


class TestHealthEndpoint:
    """Tests for health check endpoint."""

    def test_health_check(self):
        """Test health endpoint returns correct structure."""
        with TestClient(app) as client:
            response = client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert "status" in data
            assert "model_version" in data
            assert "model_loaded" in data


class TestRootEndpoint:
    """Tests for root endpoint."""

    def test_root(self):
        """Test root endpoint."""
        with TestClient(app) as client:
            response = client.get("/")
            assert response.status_code == 200
            data = response.json()
            assert data["name"] == "ML Prediction API"
            assert "docs" in data
            assert "health" in data
            assert "predict" in data


class TestModelInfoEndpoint:
    """Tests for model info endpoint."""

    def test_model_info_not_loaded(self):
        """Test model info when model not loaded."""
        with TestClient(app) as client:
            response = client.get("/model/info")
            # Model might be loaded or not depending on test setup
            assert response.status_code in (200, 503)


class TestPredictionEndpoint:
    """Tests for prediction endpoint."""

    def test_predict_valid_input(self, sample_features):
        """Test prediction with valid input returns 200."""
        with TestClient(app) as client:
            response = client.post("/predict", json=sample_features)
            assert response.status_code == 200
            data = response.json()
            assert "prediction" in data
            assert "unit" in data
            assert isinstance(data["prediction"], (int, float))
            assert data["unit"] == "hundreds of thousands of dollars ($100,000)"

    def test_predict_invalid_input(self):
        """Test prediction with invalid input (missing fields)."""
        with TestClient(app) as client:
            response = client.post("/predict", json={"MedInc": 8.3252})
            assert response.status_code == 422  # Validation error

    def test_predict_negative_values(self, sample_features):
        """Test prediction with negative values (should fail Pydantic validation)."""
        invalid_features = sample_features.copy()
        invalid_features["MedInc"] = -1.0
        with TestClient(app) as client:
            response = client.post("/predict", json=invalid_features)
            assert response.status_code == 422

    def test_predict_infinite_values(self, sample_features):
        """Test prediction with infinite values (should fail model validation)."""
        from ml_prediction_api.main import _model
        from ml_prediction_api.model import predict

        # Test model-level validation directly since JSON layer rejects non-finite
        invalid_features = sample_features.copy()
        invalid_features["MedInc"] = float("inf")
        with pytest.raises(ValueError, match="finite"):
            predict(_model, invalid_features)

    def test_predict_nan_values(self, sample_features):
        """Test prediction with NaN values (should fail model validation)."""
        from ml_prediction_api.main import _model
        from ml_prediction_api.model import predict

        # Test model-level validation directly since JSON layer rejects non-finite
        invalid_features = sample_features.copy()
        invalid_features["MedInc"] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            predict(_model, invalid_features)

    def test_predict_out_of_range(self, sample_features):
        """Test prediction with out of range values (large but finite)."""
        invalid_features = sample_features.copy()
        invalid_features["AveRooms"] = 1000  # Unrealistic but finite
        with TestClient(app) as client:
            response = client.post("/predict", json=invalid_features)
            # Should still work - model accepts any finite value
            assert response.status_code == 200


class TestSchemaValidation:
    """Tests for Pydantic schema validation."""

    def test_prediction_input_valid(self, sample_features):
        """Test valid input passes validation."""
        from ml_prediction_api.schemas import PredictionInput
        input_data = PredictionInput(**sample_features)
        assert input_data.MedInc == sample_features["MedInc"]

    def test_prediction_input_invalid_negative(self):
        """Test negative values fail validation."""
        from pydantic import ValidationError

        from ml_prediction_api.schemas import PredictionInput

        with pytest.raises(ValidationError):
            PredictionInput(
                MedInc=-1.0,
                HouseAge=41.0,
                AveRooms=6.9841,
                AveBedrms=1.0238,
                Population=322.0,
                AveOccup=2.5556,
                Latitude=37.88,
                Longitude=-122.23,
            )

    def test_prediction_input_invalid_latitude(self):
        """Test latitude out of range fails validation."""
        from pydantic import ValidationError

        from ml_prediction_api.schemas import PredictionInput

        with pytest.raises(ValidationError):
            PredictionInput(
                MedInc=8.3252,
                HouseAge=41.0,
                AveRooms=6.9841,
                AveBedrms=1.0238,
                Population=322.0,
                AveOccup=2.5556,
                Latitude=100.0,  # Invalid latitude
                Longitude=-122.23,
            )


class TestModelTraining:
    """Tests for model training functionality."""

    def test_create_pipeline(self):
        """Test pipeline creation."""
        pipeline = create_pipeline()
        assert pipeline is not None
        assert "scaler" in pipeline.named_steps
        assert "regressor" in pipeline.named_steps

    def test_train_model(self, tmp_path):
        """Test model training and saving."""
        import joblib

        from ml_prediction_api.model import train_model

        model_path = tmp_path / "test_model.joblib"
        train_model(save_path=model_path)

        assert model_path.exists()
        loaded = joblib.load(model_path)
        assert loaded is not None

    def test_load_model(self, trained_model, tmp_path):
        """Test model loading."""
        import joblib

        from ml_prediction_api.model import load_model

        model_path = tmp_path / "test_model.joblib"
        joblib.dump(trained_model, model_path)

        loaded = load_model(model_path)
        assert loaded is not None


class TestPrediction:
    """Tests for prediction function."""

    def test_predict_function(self, trained_model, sample_features):
        """Test prediction function."""
        from ml_prediction_api.model import predict

        pred = predict(trained_model, sample_features)
        assert isinstance(pred, float)
        assert pred >= 0

    def test_predict_rejects_infinite(self, trained_model, sample_features):
        """Test prediction function rejects infinite values."""
        from ml_prediction_api.model import predict

        invalid_features = sample_features.copy()
        invalid_features["MedInc"] = float("inf")
        with pytest.raises(ValueError, match="finite"):
            predict(trained_model, invalid_features)

    def test_predict_rejects_nan(self, trained_model, sample_features):
        """Test prediction function rejects NaN values."""
        from ml_prediction_api.model import predict

        invalid_features = sample_features.copy()
        invalid_features["MedInc"] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            predict(trained_model, invalid_features)


# Run with: pytest tests/ -v