import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, train_test_split, cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

data = load_wine()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Wine Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y))} classes")

param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [None, 3, 5, 10],
    "min_samples_split": [2, 5],
}

t0 = time.time()
grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid.fit(X_train, y_train)
grid_time = time.time() - t0
grid_pred = grid.best_estimator_.predict(X_test)

print("\n--- GridSearchCV (Random Forest) ---")
print(f"Best Params : {grid.best_params_}")
print(f"Best CV Acc : {grid.best_score_:.4f}")
print(f"Test Acc    : {accuracy_score(y_test, grid_pred):.4f}")
print(f"Time Taken  : {grid_time:.2f}s")

t0 = time.time()
rand = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=param_grid,
    n_iter=10,
    cv=5,
    scoring="accuracy",
    random_state=42,
    n_jobs=-1,
)
rand.fit(X_train, y_train)
rand_time = time.time() - t0
rand_pred = rand.best_estimator_.predict(X_test)

print("\n--- RandomizedSearchCV (Random Forest) ---")
print(f"Best Params : {rand.best_params_}")
print(f"Best CV Acc : {rand.best_score_:.4f}")
print(f"Test Acc    : {accuracy_score(y_test, rand_pred):.4f}")
print(f"Time Taken  : {rand_time:.2f}s")

print("\n--- Bias-Variance / Regularisation Check (Logistic Regression C) ---")
for penalty in ["l1", "l2"]:
    for c_val in [0.01, 0.1, 1.0, 10.0]:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty=penalty, C=c_val, solver="saga", max_iter=5000, random_state=42
            )),
        ])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
        pipe.fit(X_train, y_train)
        train_acc = pipe.score(X_train, y_train)
        test_acc = pipe.score(X_test, y_test)
        print(
            f"{penalty.upper()} | C={c_val:4.2f} | Train: {train_acc:.4f} | "
            f"CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f} | Test: {test_acc:.4f}"
        )
