"""API input and output schemas."""

from pydantic import BaseModel, ConfigDict, Field

from mlops_final.features import INPUT_FIELDS


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    depth: float = Field(ge=0.0)
    nst: float = Field(ge=0.0)
    gap: float = Field(ge=0.0, le=360.0)
    dmin: float = Field(ge=0.0)
    rms: float = Field(ge=0.0)

    def as_model_row(self):
        return [[getattr(self, field) for field in INPUT_FIELDS]]


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability_significant: float
    threshold: float
