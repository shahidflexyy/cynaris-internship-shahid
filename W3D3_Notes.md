# W3D3: Decision Trees & Random Forests Summary
- **Decision Trees** split data on thresholds (Gini impurity / Entropy) and do not require feature scaling, but can easily overfit if unconstrained (`max_depth` helps control this).
- **Random Forests** reduce variance by bagging many decorrelated trees and averaging their predictions.
- `feature_importances_` highlights which features contribute most to impurity reduction.
