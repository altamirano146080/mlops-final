"""API input and output schemas."""

from pydantic import BaseModel, ConfigDict, Field

from mlops_final.features import INPUT_FIELDS


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mean_radius: float = Field(ge=0)
    mean_texture: float = Field(ge=0)
    mean_perimeter: float = Field(ge=0)
    mean_area: float = Field(ge=0)
    mean_smoothness: float = Field(ge=0)
    mean_concavity: float = Field(ge=0)
    mean_concave_points: float = Field(ge=0)
    worst_radius: float = Field(ge=0)

    def as_model_row(self):
        return [[getattr(self, field) for field in INPUT_FIELDS]]


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability_malignant: float
    threshold: float
