"""FastAPI application for ML Prediction API."""

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ml_prediction_api.config import settings
from ml_prediction_api.model import get_model_info, load_model, predict
from ml_prediction_api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictionInput,
    PredictionOutput,
)

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Global model storage
_model: Any = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global _model

    # Startup
    logger.info("Starting ML Prediction API...")
    try:
        _model = load_model()
        logger.info("Model loaded successfully")
    except FileNotFoundError:
        logger.warning("Model not found. Train the model first using: python -m model")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")

    yield

    # Shutdown
    logger.info("Shutting down ML Prediction API...")


app = FastAPI(
    title="ML Prediction API",
    description="Machine Learning Prediction API for California Housing Prices",
    version=settings.model_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handle validation errors from model."""
    logger.warning(f"Validation error: {exc}")
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if _model is not None else "degraded",
        model_version=settings.model_version,
        model_loaded=_model is not None,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info() -> ModelInfoResponse:
    """Get model information."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    info = get_model_info(_model)
    return ModelInfoResponse(**info)


@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
async def predict_endpoint(input_data: PredictionInput) -> PredictionOutput:
    """Make a prediction on house prices.

    Args:
        input_data: Input features for prediction.

    Returns:
        Predicted house price.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")

    # Convert Pydantic model to dict
    features = input_data.model_dump()
    prediction = predict(_model, features)
    return PredictionOutput(prediction=prediction)


@app.get("/", tags=["Root"])
async def root() -> dict[str, str]:
    """Root endpoint with API information."""
    return {
        "name": "ML Prediction API",
        "version": settings.model_version,
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "ml_prediction_api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
    )
