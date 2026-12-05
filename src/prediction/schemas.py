from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.features.schema import PCA_FEATURES

Component = Annotated[float, Field(ge=-1000, le=1000, allow_inf_nan=False)]
STRICT = ConfigDict(extra="forbid", hide_input_in_errors=True)


class _Strict(BaseModel):
    model_config = STRICT


Transaction = create_model(
    "Transaction",
    __base__=_Strict,
    Time=(float, Field(ge=0, le=1e9, allow_inf_nan=False, description="Seconds since the first transaction")),
    Amount=(float, Field(ge=0, le=1e7, allow_inf_nan=False)),
    **{name: (Component, Field(description="Anonymised PCA component")) for name in PCA_FEATURES},
)


class PredictionRequest(_Strict):
    transaction: Transaction
    explain: bool = True


class BatchRequest(_Strict):
    transactions: list[Transaction] = Field(min_length=1, max_length=10000)


class FeedbackRequest(_Strict):
    prediction_id: int = Field(ge=1)
    actual_class: Literal[0, 1]


class Factor(BaseModel):
    feature: str
    value: float
    typical: float
    typical_low: float
    typical_high: float
    contribution: float


class Explanation(BaseModel):
    method: str
    base_value: float
    summary: str
    factors: list[str]
    contributions: list[Factor]


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    prediction_id: int
    fraud_probability: float
    predicted_class: int
    prediction: str
    risk_level: str
    recommended_action: str
    threshold: float
    model_name: str
    explanation: Explanation | None
    disclaimer: str


class BatchItem(BaseModel):
    prediction_id: int
    fraud_probability: float
    predicted_class: int
    prediction: str
    risk_level: str
    recommended_action: str


class BatchResponse(BaseModel):
    count: int
    flagged: int
    results: list[BatchItem]
