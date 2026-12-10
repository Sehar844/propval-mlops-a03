
from pydantic import BaseModel, Field, ConfigDict
from typing import List


class PropertyInput(BaseModel):
    """Validate one California housing property record."""

    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(gt=0, le=15.1)
    HouseAge: float = Field(ge=0, le=52)
    AveRooms: float = Field(gt=0)
    AveBedrms: float = Field(gt=0)
    Population: float = Field(gt=0)
    AveOccup: float = Field(gt=0)
    Latitude: float = Field(ge=32, le=42)
    Longitude: float = Field(ge=-125, le=-114)


class BatchPredictionRequest(BaseModel):
    """Validate a batch containing 1 to 50 records."""

    records: List[PropertyInput] = Field(
        min_length=1,
        max_length=50
    )


class PredictionResponse(BaseModel):
    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: str


class BatchPredictionResponse(BaseModel):
    predictions: List[float]
    count: int
    mean: float
    min: float
    max: float
    model_version: str
    latency_ms: float
    inference_source: str
