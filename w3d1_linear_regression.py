import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load real housing dataset
housing = fetch_california_housing(as_frame=True)
X = housing.data
y = housing.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features so Ridge and Lasso penalties apply fairly
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# 2. Train LinearRegression, Ridge, and Lasso
models = {
    "LinearRegression": LinearRegression(),
    "Ridge (alpha=1.0)": Ridge(alpha=1.0),
    "Lasso (alpha=0.01)": Lasso(alpha=0.01),
}

results = []
lr_pred = None

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    preds = model.predict(X_test_sc)
    if name == "LinearRegression":
        lr_pred = preds
        print("=== LinearRegression Coefficients ===")
        for feat, coef in zip(X.columns, model.coef_):
            print(f"  {feat:12s}: {coef:.4f}")
        print(f"  {'Intercept':12s}: {model.intercept_:.4f}\n")

    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    results.append({
        "Model": name,
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4),
    })

# 3. Print comparison table
results_df = pd.DataFrame(results)
print("=== Model Comparison Table ===")
print(results_df.to_string(index=False))

# 4. Plot Predicted vs Actual & Residuals (LinearRegression)
residuals = y_test - lr_pred
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(y_test, lr_pred, alpha=0.3, s=10)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
axes[0].set_xlabel("Actual Price")
axes[0].set_ylabel("Predicted Price")
axes[0].set_title("Predicted vs Actual (LinearRegression)")

axes[1].scatter(lr_pred, residuals, alpha=0.3, s=10)
axes[1].axhline(0, color="r", linestyle="--")
axes[1].set_xlabel("Predicted Price")
axes[1].set_ylabel("Residuals")
axes[1].set_title("Residual Plot (LinearRegression)")

plt.tight_layout()
plt.savefig("w3d1_regression_plots.png", dpi=150)
print("\nSaved plots to w3d1_regression_plots.png")
