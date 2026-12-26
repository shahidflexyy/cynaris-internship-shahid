import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

np.random.seed(42)
n = 100
df = pd.DataFrame({
    "age": np.random.randint(20, 65, n).astype(float),
    "income": np.append(np.random.normal(50000, 12000, n - 3), [250000, 300000, 500000]),
    "target": np.random.randint(0, 2, n),
})

X = df[["age", "income"]]
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler(),
}

for name, scaler in scalers.items():
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    pipe = Pipeline([("scaler", scaler), ("clf", LogisticRegression())])
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=StratifiedKFold(n_splits=5))
    print(f"\n=== {name} ===")
    print(f"  train_mean: {Xtr.mean(axis=0).round(3)}")
    print(f"  train_std:  {Xtr.std(axis=0).round(3)}")
    print(f"  train_min:  {Xtr.min(axis=0).round(3)}")
    print(f"  train_max:  {Xtr.max(axis=0).round(3)}")
    print(f"  cv_mean_acc: {cv_scores.mean():.4f}")
