"""Pydantic schemas for the Customer Churn FastAPI inference service."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ChurnPredictionRequest(BaseModel):
    """Input schema matching OpenML Telco Customer Churn (data_id=42178) raw features."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 79.85,
                "TotalCharges": 159.7,
            }
        },
    )

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0, le=120, description="Customer tenure in months.")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., gt=0.0, le=1000.0, description="Monthly charge amount.")
    TotalCharges: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100000.0,
        description="Cumulative charges; null/missing is imputed for new accounts (tenure == 0).",
    )


class ChurnPredictionResponse(BaseModel):
    """Prediction probabilities and Task 2 abstention-aware operational decision."""

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    retain_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_label: Literal["Yes", "No"]
    predicted_class: Literal[0, 1]
    decision_action: Literal["intervene", "human_review_abstain", "no_action"]
    abstention_reason: Optional[str] = None
    model_name: str
    model_version: str


class HealthResponse(BaseModel):
    """Service health payload."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: Optional[str] = None
    model_version: Optional[str] = None


class ModelInfoResponse(BaseModel):
    """Champion model provenance, validation/test metrics, and decision thresholds."""

    model_name: str
    model_version: str
    dataset: str
    selection_criterion: str
    trained_at_utc: str
    sklearn_version: str
    raw_features: List[str]
    decision_policy: Dict[str, float]
    validation_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    best_params: Dict[str, Any]
