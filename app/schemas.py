from pydantic import BaseModel, Field
from typing import Literal


class PredictRequest(BaseModel):
    study_hours: float = Field(
        ...,
        ge=0.0,
        le=24.0,
        description="Daily study hours (0.0 to 24.0)",
        examples=[6.0],
    )
    attendance: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Attendance percentage (0.0 to 100.0%)",
        examples=[85.0],
    )
    previous_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Previous examination score (0.0 to 100.0)",
        examples=[72.0],
    )


class PredictResponse(BaseModel):
    prediction: Literal["Pass", "Fail"] = Field(
        ..., description="Binary student performance outcome"
    )
    probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence probability for passing grade",
        examples=[0.91],
    )


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["healthy"])
    model_loaded: bool = Field(..., examples=[True])
    app_name: str = Field(..., examples=["ModelForge"])
    version: str = Field("1.0.0", examples=["1.0.0"])


class RootResponse(BaseModel):
    message: str
    docs_url: str
    health_url: str
    predict_url: str
    metrics_url: str
