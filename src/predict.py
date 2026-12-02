"""Load trained models and produce risk predictions."""
from functools import lru_cache

import joblib
import pandas as pd

from .config import (DISEASES, HIGH_THRESHOLD, LOW_THRESHOLD, MODEL_DIR, feature_names)
from .data import clean_input


@lru_cache(maxsize=None)
def load_model(disease: str, model: str = "xgboost"):
    path = MODEL_DIR / f"{disease}_{model}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found. Run `python -m src.train` first.")
    return joblib.load(path)


def risk_level(prob: float) -> str:
    if prob < LOW_THRESHOLD:
        return "Low"
    return "Medium" if prob < HIGH_THRESHOLD else "High"


def to_frame(disease: str, features: dict) -> pd.DataFrame:
    if disease not in DISEASES:
        raise KeyError(f"Unknown disease '{disease}'")
    names = feature_names(disease)
    missing = [n for n in names if n not in features]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    df = pd.DataFrame([[float(features[n]) for n in names]], columns=names)
    return clean_input(df, disease)


def predict(disease: str, features: dict, model: str = "xgboost", top_k: int = 5) -> dict:
    from .explain import top_factors  # imported lazily: SHAP is heavy
    df = to_frame(disease, features)
    prob = float(load_model(disease, model).predict_proba(df)[0, 1])
    out = {"disease": disease, "model": model, "probability": round(prob, 4),
           "risk": risk_level(prob)}
    if model == "xgboost":
        out["top_factors"] = top_factors(disease, df, top_k)
    return out
