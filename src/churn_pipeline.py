"""Reusable preprocessing and feature-engineering pipeline for Telco Customer Churn."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

BASE_NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

ENGINEERED_NUMERIC_FEATURES = [
    "charges_per_tenure",
    "spend_delta",
    "num_addon_services",
    "is_new_customer",
    "is_month_to_month",
    "has_fiber_internet",
]

NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ADDON_SERVICE_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

ALL_RAW_FEATURES = BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_telco_churn_dataset() -> Tuple[pd.DataFrame, pd.Series]:
    """Load OpenML Telco Customer Churn (data_id=42178) with clean numeric/binary types."""
    bunch = fetch_openml(data_id=42178, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object")

    y = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)
    X = df[ALL_RAW_FEATURES].copy()
    return X, y


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-wise domain features without fitting on dataset statistics (leakage-free)."""
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce")
    out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="coerce")
    out["SeniorCitizen"] = pd.to_numeric(out["SeniorCitizen"], errors="coerce")

    safe_tenure = np.maximum(out["tenure"].to_numpy(dtype=float), 1.0)
    total_charges = out["TotalCharges"].to_numpy(dtype=float)
    monthly_charges = out["MonthlyCharges"].to_numpy(dtype=float)

    charges_per_tenure = np.where(np.isnan(total_charges), np.nan, total_charges / safe_tenure)
    out["charges_per_tenure"] = charges_per_tenure
    out["spend_delta"] = np.where(
        np.isnan(charges_per_tenure), np.nan, monthly_charges - charges_per_tenure
    )

    addon_count = np.zeros(len(out), dtype=float)
    for col in ADDON_SERVICE_COLUMNS:
        addon_count += (out[col].astype(str).str.strip() == "Yes").to_numpy(dtype=float)
    out["num_addon_services"] = addon_count

    out["is_new_customer"] = (out["tenure"].fillna(0) <= 3).astype(float)
    out["is_month_to_month"] = (out["Contract"].astype(str).str.strip() == "Month-to-month").astype(float)
    out["has_fiber_internet"] = (out["InternetService"].astype(str).str.strip() == "Fiber optic").astype(float)
    return out[ALL_RAW_FEATURES + ENGINEERED_NUMERIC_FEATURES]


def engineered_feature_names(_transformer, _input_features) -> np.ndarray:
    """Top-level picklable feature-name callback for FunctionTransformer."""
    return np.array(ALL_RAW_FEATURES + ENGINEERED_NUMERIC_FEATURES, dtype=object)


def build_preprocessor(encoding: str = "onehot") -> Pipeline:
    """Build a reusable sklearn Pipeline for feature engineering, imputation, scaling, and encoding.

    Args:
        encoding: 'onehot' for OneHotEncoder or 'target' for cross-fitted TargetEncoder.
    """
    if encoding not in {"onehot", "target"}:
        raise ValueError(f"Unsupported encoding='{encoding}'. Expected 'onehot' or 'target'.")

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    if encoding == "onehot":
        cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        cat_encoder = TargetEncoder(
            target_type="binary",
            smooth="auto",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", cat_encoder),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(
                    add_domain_features,
                    validate=False,
                    feature_names_out=engineered_feature_names,
                ),
            ),
            ("preprocess", column_transformer),
        ]
    )
