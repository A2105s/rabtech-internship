"""Schema, response-code, and end-to-end inference tests for the Task 6 FastAPI service."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

API_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = API_DIR.parent
for path in (str(API_DIR), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from app.main import app  # noqa: E402


HIGH_RISK_SAMPLE = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 94.50,
    "TotalCharges": 94.50,
}

LOW_RISK_SAMPLE = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 64,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 64.20,
    "TotalCharges": 4108.80,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert isinstance(body["model_name"], str) and len(body["model_name"]) > 0
    assert body["model_version"] == "1.0.0"


def test_model_info_endpoint(client: TestClient) -> None:
    resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert "validation_metrics" in body
    assert "test_metrics" in body
    assert "cv_roc_auc" in body["validation_metrics"]
    assert len(body["raw_features"]) == 19


def test_predict_high_risk_and_low_risk(client: TestClient) -> None:
    r_high = client.post("/predict", json=HIGH_RISK_SAMPLE)
    assert r_high.status_code == 200
    b_high = r_high.json()
    assert 0.0 <= b_high["churn_probability"] <= 1.0
    assert 0.0 <= b_high["retain_probability"] <= 1.0
    assert pytest.approx(b_high["churn_probability"] + b_high["retain_probability"], abs=1e-4) == 1.0
    assert b_high["predicted_label"] in {"Yes", "No"}
    assert b_high["predicted_class"] in {0, 1}
    assert b_high["decision_action"] in {"intervene", "human_review_abstain", "no_action"}

    r_low = client.post("/predict", json=LOW_RISK_SAMPLE)
    assert r_low.status_code == 200
    b_low = r_low.json()
    assert b_high["churn_probability"] > b_low["churn_probability"]
    assert b_low["decision_action"] == "no_action"


def test_predict_missing_total_charges_triggers_imputation_and_abstention(client: TestClient) -> None:
    payload = dict(HIGH_RISK_SAMPLE, tenure=0, TotalCharges=None)
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["decision_action"] == "human_review_abstain"
    assert body["abstention_reason"] is not None


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {k: v for k, v in HIGH_RISK_SAMPLE.items() if k != "Contract"},
        {**HIGH_RISK_SAMPLE, "Contract": "Weekly"},
        {**HIGH_RISK_SAMPLE, "tenure": -1},
        {**HIGH_RISK_SAMPLE, "MonthlyCharges": 0},
        {**HIGH_RISK_SAMPLE, "SeniorCitizen": 2},
        {**HIGH_RISK_SAMPLE, "unexpected_field": "bad"},
        {**HIGH_RISK_SAMPLE, "MonthlyCharges": "not_a_number"},
    ],
)
def test_predict_invalid_schema_returns_422(client: TestClient, bad_payload: dict) -> None:
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422
