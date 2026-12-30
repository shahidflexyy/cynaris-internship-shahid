# W3D5: Hyperparameter Tuning Summary
- **GridSearchCV** exhaustively tests every combination in a parameter grid — thorough but computationally expensive on large grids.
- **RandomizedSearchCV** samples a fixed number of combinations (`n_iter`) — much faster for wide or continuous parameter ranges.
- Pairing search with **5-fold `StratifiedKFold`** prevents overfitting hyperparameters to a single train/test split while preserving class balance.
