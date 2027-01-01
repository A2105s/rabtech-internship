"""FastAPI application serving the Task 4 champion customer-churn model."""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status

# Ensure repo root (containing `src/` and `artifacts/`) is on sys.path both locally and in Docker.
def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "src" / "churn_pipeline.py").exists():
            return parent
    return here.parents[1]


REPO_ROOT = _resolve_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.schemas import (  # noqa: E402
    ChurnPredictionRequest,
    ChurnPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
)

DEFAULT_MODEL_PATH = REPO_ROOT / "artifacts" / "champion_model.joblib"
DEFAULT_METADATA_PATH = REPO_ROOT / "artifacts" / "model_metadata.json"

_state: Dict[str, Any] = {"model": None, "metadata": None}


def _load_artifacts() -> Tuple[Any, Dict[str, Any]]:
    model_path = Path(os.getenv("CHURN_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    meta_path = Path(os.getenv("CHURN_METADATA_PATH", str(DEFAULT_METADATA_PATH)))

    if not model_path.exists():
        raise FileNotFoundError(f"Champion model artifact not found at: {model_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found at: {meta_path}")

    model = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return model, metadata


def _apply_decision_policy(
    churn_prob: float, payload: ChurnPredictionRequest, policy: Dict[str, float]
) -> Tuple[str, str | None]:
    high_thr = float(policy.get("high_risk_threshold", 0.65))
    low_thr = float(policy.get("abstention_low_threshold", 0.40))

    if payload.TotalCharges is None:
        return (
            "human_review_abstain",
            "TotalCharges is missing (new/unbilled account); routed to human review per Task 2 policy.",
        )
    if low_thr <= churn_prob < high_thr:
        return (
            "human_review_abstain",
            f"Probability {churn_prob:.4f} falls inside abstention band [{low_thr:.2f}, {high_thr:.2f}).",
        )
    if churn_prob >= high_thr:
        return "intervene", None
    return "no_action", None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        model, metadata = _load_artifacts()
        _state["model"] = model
        _state["metadata"] = metadata
    except FileNotFoundError:
        _state["model"] = None
        _state["metadata"] = None
    yield
    _state.clear()


app = FastAPI(
    title="RabTech Customer Churn Inference API",
    description=(
        "Task 6 capstone REST service serving the Task 4 champion scikit-learn Pipeline "
        "with Task 2 abstention-aware routing."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _require_loaded() -> Tuple[Any, Dict[str, Any]]:
    if _state.get("model") is None or _state.get("metadata") is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifacts are not loaded.",
        )
    return _state["model"], _state["metadata"]


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health() -> HealthResponse:
    loaded = _state.get("model") is not None and _state.get("metadata") is not None
    meta = _state.get("metadata") or {}
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_name=meta.get("model_name"),
        model_version=meta.get("model_version"),
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Operations"])
def model_info() -> ModelInfoResponse:
    _, metadata = _require_loaded()
    return ModelInfoResponse(**metadata)


@app.post("/predict", response_model=ChurnPredictionResponse, tags=["Inference"])
def predict(payload: ChurnPredictionRequest) -> ChurnPredictionResponse:
    model, metadata = _require_loaded()
    raw_features = metadata["raw_features"]

    row_dict = payload.model_dump()
    if row_dict["TotalCharges"] is None:
        row_dict["TotalCharges"] = float("nan")

    frame = pd.DataFrame([row_dict])[raw_features]
    probs = model.predict_proba(frame)[0]
    retain_prob = float(probs[0])
    churn_prob = float(probs[1])

    policy = metadata.get("decision_policy", {})
    cls_threshold = float(policy.get("classification_threshold", 0.50))
    predicted_class = 1 if churn_prob >= cls_threshold else 0
    predicted_label = "Yes" if predicted_class == 1 else "No"
    decision_action, abstention_reason = _apply_decision_policy(churn_prob, payload, policy)

    return ChurnPredictionResponse(
        churn_probability=round(churn_prob, 6),
        retain_probability=round(retain_prob, 6),
        predicted_label=predicted_label,
        predicted_class=predicted_class,
        decision_action=decision_action,
        abstention_reason=abstention_reason,
        model_name=metadata["model_name"],
        model_version=metadata["model_version"],
    )
