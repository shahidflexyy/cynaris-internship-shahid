# W2D4: Train/Test Split & Cross-Validation Summary
- **Data Leakage Prevention:** Always fit scalers on `X_train` only (or inside a scikit-learn `Pipeline`), then call `.transform(X_test)`.
- **Outlier Handling:** `RobustScaler` handles the extreme income outliers best because it scales using median and IQR instead of mean/std (`StandardScaler`) or min/max (`MinMaxScaler`).
