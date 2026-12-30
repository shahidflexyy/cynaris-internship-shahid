# W3D4: SVM & KNN Summary
- Both **SVM** and **KNN** rely on distances/margins, so `StandardScaler` inside a `Pipeline` is essential to prevent leakage and unequal feature scales.
- **SVM** finds the maximum-margin boundary and handles non-linear decision surfaces via kernels (e.g., `rbf`).
- **KNN** is a lazy, non-parametric learner; smaller `k` increases variance (overfitting), while larger `k` smooths boundaries (higher bias).
