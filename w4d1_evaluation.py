import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, learning_curve, train_test_split
)
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score
)

# ─── Load dataset ────────────────────────────────────────────────────
data = load_breast_cancer()
X, y = data.data, data.target
print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, 2 classes")

# ─── 1. Single Train/Test Split (baseline) ───────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ]),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

print("\n--- Hold-Out Test Metrics ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    print(f"\n{name}:")
    print(f"  Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"  F1-Score  : {f1_score(y_test, y_pred):.4f}")
    print(f"  ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")

# ─── 2. Stratified 5-Fold Cross-Validation (ROC-AUC & F1) ────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("\n--- 5-Fold Stratified CV Results ---")
for name, model in models.items():
    auc_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    f1_scores = cross_val_score(model, X, y, cv=cv, scoring="f1")
    print(
        f"{name:20s} | ROC-AUC: {auc_scores.mean():.4f} ± {auc_scores.std():.4f} "
        f"| F1: {f1_scores.mean():.4f} ± {f1_scores.std():.4f}"
    )

# ─── 3. Learning Curve Check (Overfitting vs Underfitting) ───────────
train_sizes, train_scores, val_scores = learning_curve(
    models["Decision Tree"], X, y, cv=cv, scoring="roc_auc",
    train_sizes=np.linspace(0.2, 1.0, 5)
)
print("\n--- Decision Tree Learning Curve (Mean ROC-AUC) ---")
for size, tr, va in zip(train_sizes, train_scores.mean(axis=1), val_scores.mean(axis=1)):
    print(f"Train size {int(size):3d} | Train AUC: {tr:.4f} | Val AUC: {va:.4f} | Gap: {tr - va:.4f}")
