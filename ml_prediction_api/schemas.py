"""Pydantic schemas for request/response validation."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class PredictionInput(BaseModel):
    """Input features for house price prediction (California Housing dataset)."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.9841,
                "AveBedrms": 1.0238,
                "Population": 322.0,
                "AveOccup": 2.5556,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }
    )

    MedInc: Annotated[float, Field(ge=0, description="Median income in block group")]
    HouseAge: Annotated[float, Field(ge=0, description="Median house age in block group")]
    AveRooms: Annotated[float, Field(gt=0, description="Average number of rooms per household")]
    AveBedrms: Annotated[float, Field(ge=0, description="Average number of bedrooms per household")]
    Population: Annotated[float, Field(ge=0, description="Block group population")]
    AveOccup: Annotated[float, Field(gt=0, description="Average household occupancy")]
    Latitude: Annotated[float, Field(ge=-90, le=90, description="Block group latitude")]
    Longitude: Annotated[float, Field(ge=-180, le=180, description="Block group longitude")]


class PredictionOutput(BaseModel):
    """Prediction result."""

    model_config = ConfigDict(
        json_schema_extra={"example": {"prediction": 4.526, "unit": "hundreds of thousands of dollars ($100,000)"}}
    )

    prediction: float = Field(description="Predicted house price in hundreds of thousands of dollars ($100,000 units)")
    unit: str = Field(default="hundreds of thousands of dollars ($100,000)", description="Unit of the prediction")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    model_version: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Model information response."""

    model_version: str
    model_type: str
    features: list[str]
    target: str