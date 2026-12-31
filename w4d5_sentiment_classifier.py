import os
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

texts = [
    "Love this product, works smoothly and exceeded expectations",
    "Awesome build quality and super fast delivery",
    "Very happy with the result, would recommend to everyone",
    "Great value for money, clean interface and reliable",
    "Fantastic support team, solved my issue immediately",
    "Best purchase I made this year, zero complaints",
    "Crisp performance and easy setup, totally worth it",
    "Pleasantly surprised by how accurate the predictions are",
    "Terrible experience, crashed on startup and lost my work",
    "Very disappointed, slow response and constant errors",
    "Waste of money, poor quality and missing features",
    "Broken after two days, support never replied",
    "Awful documentation and frustrating setup process",
    "Not recommended, lags heavily under normal load",
    "Horrible bug after the update, completely unusable",
    "Regret buying this, overpriced and unreliable",
] * 10
labels = ([1] * 8 + [0] * 8) * 10

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=42, stratify=labels
)

lr_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
rf_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", RandomForestClassifier(n_estimators=150, random_state=42)),
])

lr_pipe.fit(X_train, y_train)
rf_pipe.fit(X_train, y_train)

for name, model in [("LogisticRegression", lr_pipe), ("RandomForestClassifier", rf_pipe)]:
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    print(f"=== {name} ===")
    print(classification_report(y_test, preds, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
    print(f"ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
    print(
        f"Summary -> Acc: {accuracy_score(y_test, preds):.4f} | "
        f"Prec: {precision_score(y_test, preds):.4f} | "
        f"Rec: {recall_score(y_test, preds):.4f}\n"
    )

os.makedirs("models", exist_ok=True)
artifact_path = os.path.join("models", "w4d5_sentiment_lr.joblib")
joblib.dump(lr_pipe, artifact_path, compress=3)
reloaded = joblib.load(artifact_path)
sample_texts = [
    "Clean API and fast response times",
    "Constant timeouts and broken deployment",
]
print("Sample predictions:", list(zip(sample_texts, reloaded.predict(sample_texts).tolist())))

bc = load_breast_cancer()
X_bc_tr, X_bc_te, y_bc_tr, y_bc_te = train_test_split(
    bc.data, bc.target, test_size=0.2, random_state=42, stratify=bc.target
)
bc_lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]).fit(X_bc_tr, y_bc_tr)
bc_rf = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=150, random_state=42))]).fit(X_bc_tr, y_bc_tr)
print(
    f"Tabular Sanity Check (Breast Cancer) -> LR Acc: {accuracy_score(y_bc_te, bc_lr.predict(X_bc_te)):.4f} | "
    f"RF Acc: {accuracy_score(y_bc_te, bc_rf.predict(X_bc_te)):.4f}"
)
