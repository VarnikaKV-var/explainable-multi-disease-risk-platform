"""FastAPI backend.  Run:  uvicorn api.main:app --reload   (docs at /docs)"""
from typing import Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import DISEASES, MODEL_NAMES
from src.predict import predict

app = FastAPI(title="Explainable Multi-Disease Risk API", version="1.0.0",
              description="Diabetes, heart and liver disease risk with SHAP-based explanations.")


class PredictRequest(BaseModel):
    features: Dict[str, float] = Field(..., description="Clinical feature name -> value")
    model: str = Field("xgboost", description=f"One of {MODEL_NAMES}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/diseases")
def diseases():
    return {key: {"label": cfg["label"],
                  "features": [{k: f[k] for k in ("name", "label", "min", "max", "unit")}
                               for f in cfg["features"]]}
            for key, cfg in DISEASES.items()}


@app.post("/predict/{disease}")
def predict_endpoint(disease: str, req: PredictRequest):
    if disease not in DISEASES:
        raise HTTPException(404, f"Unknown disease '{disease}'. Choose from {list(DISEASES)}")
    if req.model not in MODEL_NAMES:
        raise HTTPException(422, f"Unknown model '{req.model}'. Choose from {MODEL_NAMES}")
    specs = {f["name"]: f for f in DISEASES[disease]["features"]}
    unknown = set(req.features) - set(specs)
    if unknown:
        raise HTTPException(422, f"Unknown features: {sorted(unknown)}")
    for name, value in req.features.items():
        s = specs[name]
        if not s["min"] <= value <= s["max"]:
            raise HTTPException(422, f"{name}={value} outside plausible range [{s['min']}, {s['max']}]")
    try:
        return predict(disease, req.features, req.model)
    except ValueError as e:
        raise HTTPException(422, str(e))
