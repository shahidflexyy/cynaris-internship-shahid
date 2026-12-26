# W2D5: End-to-End Preprocessing Pipeline Summary
- Built a leak-free `ColumnTransformer` combining median imputation + `StandardScaler` for numeric columns and mode imputation + `OneHotEncoder` for categorical columns.
- Engineered the `senior` binary feature (`experience >= 10`).
- Fitted only on `X_train` and transformed `X_test` to avoid data leakage.
