# ML Prediction API

A production-ready Machine Learning Prediction API built with **FastAPI**, **scikit-learn**, and **Pydantic**. Predicts California housing prices using a Random Forest regressor.

## Features

- 🚀 **FastAPI** - High-performance async API with automatic OpenAPI docs
- 🤖 **scikit-learn** - Random Forest regressor with preprocessing pipeline
- ✅ **Pydantic v2** - Robust input validation and serialization
- 📦 **Joblib** - Efficient model serialization
- 🧪 **pytest** - Comprehensive test suite
- 🐳 **Docker-ready** - Containerized deployment support

## Quick Start

### 1. Install Dependencies

```bash
# Using pip
pip install -e ".[dev]"

# Or using uv (recommended)
uv pip install -e ".[dev]"
```

### 2. Train the Model

```bash
python -m ml_prediction_api.train
```

This trains a Random Forest model on the California Housing dataset and saves it to `models/model.joblib`.

### 3. Start the API Server

```bash
# Development mode with auto-reload
uvicorn ml_prediction_api.main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at:
- **API**: http://localhost:8000
- **Interactive Docs (Swagger UI)**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## API Endpoints

### Health Check
```bash
GET /health
```
Response:
```json
{
  "status": "healthy",
  "model_version": "1.0.0",
  "model_loaded": true
}
```

### Model Information
```bash
GET /model/info
```
Response:
```json
{
  "model_version": "1.0.0",
  "model_type": "RandomForestRegressor",
  "features": ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"],
  "target": "MedHouseVal"
}
```

### Make Prediction
```bash
POST /predict
Content-Type: application/json

{
  "MedInc": 8.3252,
  "HouseAge": 41.0,
  "AveRooms": 6.9841,
  "AveBedrms": 1.0238,
  "Population": 322.0,
  "AveOccup": 2.5556,
  "Latitude": 37.88,
  "Longitude": -122.23
}
```
Response:
```json
{
  "prediction": 4.526,
  "unit": "hundreds of thousands of dollars ($100,000)"
}
```

### cURL Example
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23
  }'
```

## Input Features

| Feature | Description | Type | Constraints |
|---------|-------------|------|-------------|
| `MedInc` | Median income in block group | float | ≥ 0 |
| `HouseAge` | Median house age in block group | float | ≥ 0 |
| `AveRooms` | Average number of rooms per household | float | > 0 |
| `AveBedrms` | Average number of bedrooms per household | float | ≥ 0 |
| `Population` | Block group population | float | ≥ 0 |
| `AveOccup` | Average household occupancy | float | > 0 |
| `Latitude` | Block group latitude | float | -90 to 90 |
| `Longitude` | Block group longitude | float | -180 to 180 |

## Project Structure

```
ml-prediction-api/
├── config.py          # Configuration management
├── main.py            # FastAPI application
├── model.py           # Model training, loading, prediction
├── schemas.py         # Pydantic request/response models
├── train.py           # Standalone training script
├── pyproject.toml     # Project configuration
├── README.md          # This file
├── models/
│   └── model.joblib   # Trained model (generated)
└── tests/
    └── test_api.py    # Test suite
```

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=.

# Run specific test file
pytest tests/test_api.py -v
```

## Configuration

Environment variables can be set in `.env` file:

```env
API_HOST=0.0.0.0
API_PORT=8000
MODEL_PATH=models/model.joblib
MODEL_VERSION=1.0.0
LOG_LEVEL=INFO
CORS_ORIGINS=["*"]
```

## Docker Deployment

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml .
RUN pip install -e .

COPY . .
RUN python train.py

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t ml-prediction-api .
docker run -p 8000:8000 ml-prediction-api
```

## Model Retraining

To retrain the model with new data or hyperparameters:

1. Modify `model.py` - adjust `create_pipeline()` or feature engineering
2. Run `python train.py`
3. Restart the API server (or it will hot-reload in dev mode)

## License

MIT License