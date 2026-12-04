"""
ML tool: predict diabetes risk with the trained XGBoost model.

predict_diabetes_risk(features: dict) -> dict (JSON-ready, never raises)

Required inputs : age (years), bmi (kg/m2), hba1c (%), blood_glucose (mg/dL)
Optional inputs : gender, hypertension, heart_disease, smoking_history
                  (if missing, the saved preprocessor fills them with the most
                   common value from training and they are listed in imputed_features)

How a prediction works:
    1. validate the user's values                       (this file)
    2. build one row with the 8 dataset columns          (this file)
    3. preprocessor.transform -> 15 numeric features      (data/output/preprocessor.joblib)
    4. model.predict_proba -> probability of diabetes     (models/model.joblib)
    5. turn the probability into low / moderate / high    (this file)

Run a quick test from the repo root:   python -m src.ml_tool
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.preprocessing import FEATURES, GENDERS, SMOKING
from src.config import MODEL_PATH, PREPROCESSOR_PATH

ROOT = Path(__file__).resolve().parent.parent

# input name -> (dataset column, min, max). Same limits as VALID_RANGES in
# scripts/preprocessing.py, so the tool accepts exactly what training accepted.
REQUIRED = {
    "age":           ("age", 1, 120),
    "bmi":           ("bmi", 10, 100),
    "hba1c":         ("HbA1c_level", 3, 20),
    "blood_glucose": ("blood_glucose_level", 40, 600),
}

# probability -> category (educational thresholds, not medical ones)
LOW_BELOW = 0.30
HIGH_ABOVE = 0.60

_preprocessor = None
_model = None


# ------------------------------------------------------------------ loading
def _load_artifacts():
    """Load the preprocessor and the model once, then reuse them."""
    global _preprocessor, _model
    if _preprocessor is None:
        _preprocessor = joblib.load(ROOT / PREPROCESSOR_PATH)
    if _model is None:
        _model = joblib.load(ROOT / MODEL_PATH)
    return _preprocessor, _model


# ------------------------------------------------------------------ helpers
def _error(message: str) -> dict:
    return {"status": "error", "message": message}


def _to_binary(value):
    """Accept yes/no, true/false, 1/0 -> 1 or 0. Anything else -> None."""
    text = str(value).strip().lower()
    if text in {"1", "1.0", "true", "yes", "y"}:
        return 1
    if text in {"0", "0.0", "false", "no", "n"}:
        return 0
    return None


def _clean_gender(value):
    text = str(value).strip().capitalize()
    return text if text in GENDERS else None


def _clean_smoking(value):
    text = str(value).strip().lower()
    if text in {"no info", "unknown", "not sure"}:
        return "No Info"
    return text if text in SMOKING else None


def _category(prob: float) -> str:
    if prob < LOW_BELOW:
        return "low"
    if prob <= HIGH_ABOVE:
        return "moderate"
    return "high"


# ------------------------------------------------------------------ main function
def predict_diabetes_risk(features: dict) -> dict:
    if not isinstance(features, dict):
        return _error("features must be a dictionary")
    try:
        row, imputed = {}, []

        # 1) required numbers: present, numeric, inside the valid range
        for name, (column, low, high) in REQUIRED.items():
            value = features.get(name)
            if value is None or str(value).strip() == "":
                return _error(f"Missing required feature: {name}")
            try:
                value = float(value)
            except (TypeError, ValueError):
                return _error(f"{name} must be a number, got {value!r}")
            if not low <= value <= high:
                return _error(f"{name}={value:g} is outside the valid range {low}-{high}")
            row[column] = value

        # 2) optional yes/no features
        for name in ("hypertension", "heart_disease"):
            value = features.get(name)
            if value is None:
                row[name] = np.nan
                imputed.append(name)
                continue
            binary = _to_binary(value)
            if binary is None:
                return _error(f"{name} must be yes/no or 1/0, got {value!r}")
            row[name] = binary

        # 3) optional categories
        value = features.get("gender")
        if value is None:
            row["gender"] = np.nan
            imputed.append("gender")
        elif _clean_gender(value) is None:
            return _error(f"gender must be one of {sorted(GENDERS)}, got {value!r}")
        else:
            row["gender"] = _clean_gender(value)

        value = features.get("smoking_history")
        if value is None:
            row["smoking_history"] = np.nan
            imputed.append("smoking_history")
        elif _clean_smoking(value) is None:
            return _error(f"smoking_history must be one of {sorted(SMOKING)}, got {value!r}")
        else:
            row["smoking_history"] = _clean_smoking(value)

        # 4) one-row table in the same column order as training
        X = pd.DataFrame([row], columns=FEATURES)
        X[["gender", "smoking_history"]] = X[["gender", "smoking_history"]].astype(object)

        # 5) preprocess, then predict
        preprocessor, model = _load_artifacts()
        X_t = pd.DataFrame(preprocessor.transform(X),
                           columns=preprocessor.get_feature_names_out())
        prob = float(model.predict_proba(X_t)[0][1])

        return {
            "status": "ok",
            "risk_probability": round(prob, 3),
            "risk_category": _category(prob),
            "imputed_features": imputed,
            "inputs_used": {k: (None if pd.isna(v) else v) for k, v in row.items()},
            "model": "xgboost",
            "note": "Educational estimate from a model trained on the Kaggle Diabetes "
                    "prediction dataset, not a medical diagnosis.",
        }
    except FileNotFoundError as e:
        return _error(f"Model file missing ({e.filename}). Run scripts/preprocessing.py "
                      f"and models/xgboostmodel.py first.")
    except Exception as e:
        return _error(f"Prediction failed: {e}")


if __name__ == "__main__":
    import json

    tests = {
        "only required (optional ones imputed)":
            {"age": 50, "bmi": 33, "hba1c": 7.0, "blood_glucose": 160},
        "all features, low values":
            {"age": 25, "bmi": 22, "hba1c": 5.0, "blood_glucose": 90, "gender": "female",
             "hypertension": "no", "heart_disease": 0, "smoking_history": "never"},
        "all features, high values":
            {"age": 65, "bmi": 36, "hba1c": 8.2, "blood_glucose": 240, "gender": "Male",
             "hypertension": "yes", "heart_disease": "yes", "smoking_history": "former"},
        "missing hba1c (error)":
            {"age": 40, "bmi": 30, "blood_glucose": 120},
        "text instead of number (error)":
            {"age": 40, "bmi": 30, "hba1c": 6, "blood_glucose": "high"},
        "out of range BMI (error)":
            {"age": 40, "bmi": 500, "hba1c": 6, "blood_glucose": 150},
        "unknown smoking value (error)":
            {"age": 40, "bmi": 30, "hba1c": 6, "blood_glucose": 150, "smoking_history": "sometimes"},
    }
    for label, features in tests.items():
        print(f"\n=== {label}")
        print(json.dumps(predict_diabetes_risk(features), indent=2))