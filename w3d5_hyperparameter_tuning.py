from scipy.stats import randint
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)

# 1. Load dataset
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf = RandomForestClassifier(random_state=42)

# 2. Exhaustive GridSearchCV
param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
}
grid = GridSearchCV(rf, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)
print("=== GridSearchCV ===")
print("Best Params:", grid.best_params_)
print(f"Best CV Acc: {grid.best_score_:.4f}")
print(f"Test Acc:    {accuracy_score(y_test, grid.best_estimator_.predict(X_test)):.4f}")

# 3. RandomizedSearchCV
param_dist = {
    "n_estimators": randint(50, 200),
    "max_depth": [None, 5, 10, 15],
    "min_samples_split": randint(2, 10),
}
random_search = RandomizedSearchCV(
    rf,
    param_distributions=param_dist,
    n_iter=15,
    cv=cv,
    scoring="accuracy",
    random_state=42,
    n_jobs=-1,
)
random_search.fit(X_train, y_train)
print("\n=== RandomizedSearchCV ===")
print("Best Params:", random_search.best_params_)
print(f"Best CV Acc: {random_search.best_score_:.4f}")
print(f"Test Acc:    {accuracy_score(y_test, random_search.best_estimator_.predict(X_test)):.4f}")
