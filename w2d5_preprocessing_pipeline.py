import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

np.random.seed(42)
n = 200
df = pd.DataFrame({
    "age": np.random.choice([np.nan, *np.arange(22, 60)], n),
    "experience": np.random.randint(0, 25, n).astype(float),
    "salary": np.random.normal(65000, 18000, n).round(2),
    "department": np.random.choice(["Engineering", "Sales", "HR", "Marketing"], n),
    "education": np.random.choice(["Bachelors", "Masters", "PhD", np.nan], n),
    "attrition": np.random.randint(0, 2, n),
})

# Feature engineering
df["senior"] = (df["experience"] >= 10).astype(int)

X = df.drop("attrition", axis=1)
y = df["attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_cols = ["age", "experience", "salary"]
cat_cols = ["department", "education", "senior"]

num_pipeline = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc", StandardScaler()),
])

cat_pipeline = Pipeline([
    ("imp", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols),
])

# Fit ONLY on X_train to prevent data leakage
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print(f"Original X_train shape: {X_train.shape}")
print(f"Processed X_train shape: {X_train_processed.shape}")
print(f"Processed X_test shape:  {X_test_processed.shape}")
print(f"Any NaNs in train? {np.isnan(X_train_processed).any()}")
print(f"Any NaNs in test?  {np.isnan(X_test_processed).any()}")
