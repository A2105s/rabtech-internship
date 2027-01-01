# Task 6 — Customer Churn Real-Time Inference REST API

FastAPI microservice serving the serialized Task 4 champion `scikit-learn` `Pipeline` (`artifacts/champion_model.joblib`) with Task 2's abstention-aware decision policy and pinned Docker packaging.

## Architecture

1. **Request Validation (`app/schemas.py`):** Pydantic v2 `ChurnPredictionRequest` (`extra="forbid"`) enforces exact types, valid category literals, and numeric bounds matching the 19 raw features of OpenML `data_id=42178` (`TotalCharges` may be `null` for `tenure == 0` new accounts).
2. **Preprocessing & Scoring (`src/churn_pipeline.py` + `artifacts/champion_model.joblib`):** The serialized `Pipeline` applies stateless feature engineering, median/mode imputation, standard scaling, one-hot encoding, and the tuned `LogisticRegression` classifier (`C=5.0`).
3. **Abstention Routing (`app/main.py`):**
   - `intervene`: `churn_probability >= 0.65` and `TotalCharges` present
   - `human_review_abstain`: `0.40 <= churn_probability < 0.65` **or** `TotalCharges is None`
   - `no_action`: `churn_probability < 0.40` and `TotalCharges` present

## Endpoints

| Method | Path | Purpose | Status Codes |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Readiness & loaded model status | `200` |
| `GET` | `/model-info` | Champion metadata, CV/test metrics, thresholds | `200`, `503` |
| `POST` | `/predict` | Real-time single-customer churn probability & action | `200`, `422`, `503` |

## Example Request & Response

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body '{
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
  "TotalCharges": 159.7
}'
```

Observed live response:
```json
{
  "churn_probability": 0.517843,
  "retain_probability": 0.482157,
  "predicted_label": "Yes",
  "predicted_class": 1,
  "decision_action": "human_review_abstain",
  "abstention_reason": "Probability 0.5178 falls inside abstention band [0.40, 0.65).",
  "model_name": "LogisticRegression",
  "model_version": "1.0.0"
}
```

## Running Locally & Testing

```powershell
# Run API tests (12/12 passing)
..\.venv\Scripts\python.exe -m pytest tests\test_api.py -v

# Start server (from repo root)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir task-6-inference-api --host 127.0.0.1 --port 8000
```

## Docker Build & Run (From Repository Root)

```powershell
docker build -f task-6-inference-api/Dockerfile -t rabtech-churn-api:1.0.0 .
docker run --rm -p 8000:8000 rabtech-churn-api:1.0.0
```

> **Verification Note:** All 12 `pytest` tests, live `uvicorn` HTTP checks, and the `rabtech-churn-api:1.0.0` Docker build + containerized endpoint checks (`/health`, `/model-info`, `/predict` valid, `TotalCharges=null` abstention, and `422` validation) passed locally.
