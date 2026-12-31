from typing import List
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "w4d4_model.joblib"

class PredictionRequest(BaseModel):
    features: List[float] = Field(..., min_length=30, max_length=30)

class PredictionResponse(BaseModel):
    prediction: int
    probability_class_1: float
    model_version: str

def train_and_save_model(path: str = MODEL_PATH) -> Pipeline:
    data = load_breast_cancer()
    X, y = data.data, data.target
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced",
            random_state=42,
        )),
    ])
    pipeline.fit(X, y)
    joblib.dump(pipeline, path, compress=3)
    return pipeline

app = FastAPI(title="W4D4 ML Serving API", version="1.0.0")
model: Pipeline | None = None

@app.on_event("startup")
def load_model() -> None:
    global model
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        model = train_and_save_model(MODEL_PATH)

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    active_model = model if model is not None else train_and_save_model(MODEL_PATH)
    arr = np.array(payload.features, dtype=float).reshape(1, -1)
    pred = int(active_model.predict(arr)[0])
    prob = float(active_model.predict_proba(arr)[0, 1])
    return PredictionResponse(
        prediction=pred,
        probability_class_1=round(prob, 4),
        model_version="w4d4-rf-balanced-v1",
    )
