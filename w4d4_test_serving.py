import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
import w4d4_api as api

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

model = api.train_and_save_model(api.MODEL_PATH)
api.model = model

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]
print(f"Test ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
print(classification_report(y_test, preds, digits=4))

sample_payload = api.PredictionRequest(features=X_test[0].tolist())
resp = api.predict(sample_payload)
print("Sample /predict response:", resp.model_dump())

try:
    from fastapi.testclient import TestClient
    client = TestClient(api.app)
    h = client.get("/health")
    p = client.post("/predict", json={"features": X_test[1].tolist()})
    print("TestClient /health:", h.status_code, h.json())
    print("TestClient /predict:", p.status_code, p.json())
except Exception as exc:
    print("TestClient skipped:", type(exc).__name__, exc)
