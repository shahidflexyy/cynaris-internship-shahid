import os
import pickle
import time
import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
])
pipe.fit(X_train, y_train)

base_preds = pipe.predict(X_test)
base_probs = pipe.predict_proba(X_test)[:, 1]
print(f"Original Model -> Accuracy: {accuracy_score(y_test, base_preds):.4f} | ROC-AUC: {roc_auc_score(y_test, base_probs):.4f}")

pkl_path = "w4d3_model.pkl"
t0 = time.time()
with open(pkl_path, "wb") as f:
    pickle.dump(pipe, f)
pkl_save_ms = (time.time() - t0) * 1000

t0 = time.time()
with open(pkl_path, "rb") as f:
    pkl_model = pickle.load(f)
pkl_load_ms = (time.time() - t0) * 1000
pkl_preds = pkl_model.predict(X_test)
pkl_size_kb = os.path.getsize(pkl_path) / 1024

print(f"\n[pickle] Size: {pkl_size_kb:.2f} KB | Save: {pkl_save_ms:.2f} ms | Load: {pkl_load_ms:.2f} ms")
print(f"[pickle] Identical predictions: {np.array_equal(base_preds, pkl_preds)}")

joblib_path = "w4d3_model.joblib"
t0 = time.time()
joblib.dump(pipe, joblib_path, compress=3)
joblib_save_ms = (time.time() - t0) * 1000

t0 = time.time()
joblib_model = joblib.load(joblib_path)
joblib_load_ms = (time.time() - t0) * 1000
joblib_preds = joblib_model.predict(X_test)
joblib_size_kb = os.path.getsize(joblib_path) / 1024

print(f"\n[joblib] Size: {joblib_size_kb:.2f} KB | Save: {joblib_save_ms:.2f} ms | Load: {joblib_load_ms:.2f} ms")
print(f"[joblib] Identical predictions: {np.array_equal(base_preds, joblib_preds)}")

sample_idx = 0
print(f"\nSample #{sample_idx} -> True: {y_test[sample_idx]} | Pred: {joblib_preds[sample_idx]} | Prob: {joblib_model.predict_proba(X_test[sample_idx:sample_idx+1])[0, 1]:.4f}")
