from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import RFE, SelectKBest, chi2, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, Normalizer, RobustScaler, StandardScaler


def compare_scalers(X: pd.DataFrame, out_png: Path) -> None:
    """Compare Standard, MinMax, Robust, and Normalizer on a skewed feature with outliers."""
    skewed_col = X[["mean area"]].copy()
    skewed_col.iloc[0, 0] = skewed_col["mean area"].max() * 3.0  # Inject extreme outlier

    scalers = {
        "Original (Skewed + Outlier)": skewed_col.to_numpy().ravel(),
        "StandardScaler": StandardScaler().fit_transform(skewed_col).ravel(),
        "MinMaxScaler": MinMaxScaler().fit_transform(skewed_col).ravel(),
        "RobustScaler": RobustScaler().fit_transform(skewed_col).ravel(),
        "Normalizer (L2 row-wise)": Normalizer().fit_transform(X)[:, X.columns.get_loc("mean area")],
    }

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
    for ax, (title, vals) in zip(axes, scalers.items()):
        sns.histplot(vals, kde=True, ax=ax, color="#2563eb")
        ax.set_title(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"Saved before/after scaler distribution plot to {out_png}")
    print("Skewed-data takeaway: RobustScaler uses median & IQR, preventing outliers from compressing normal values.")


def compare_feature_selection(X: pd.DataFrame, y: pd.Series, out_csv: Path) -> None:
    """Compare SelectKBest (f_classif vs chi2) and apply RFE with LogisticRegression (top 5)."""
    X_nonneg = MinMaxScaler().fit_transform(X)
    f_sel = SelectKBest(score_func=f_classif, k=5).fit(X_nonneg, y)
    chi_sel = SelectKBest(score_func=chi2, k=5).fit(X_nonneg, y)

    f_top5 = list(X.columns[f_sel.get_support()])
    chi_top5 = list(X.columns[chi_sel.get_support()])
    print("\nSelectKBest Top-5 (f_classif):", f_top5)
    print("SelectKBest Top-5 (chi2)     :", chi_top5)
    print("Why rankings differ: f_classif measures between-class vs within-class variance (ANOVA F-value), whereas chi2 measures squared deviation from independence on non-negative features.")

    X_std = StandardScaler().fit_transform(X)
    rfe = RFE(estimator=LogisticRegression(max_iter=1000, random_state=42), n_features_to_select=5)
    rfe.fit(X_std, y)

    rfe_df = pd.DataFrame({
        "feature": X.columns,
        "selected": rfe.support_,
        "rfe_rank": rfe.ranking_,
        "f_score": np.round(f_sel.scores_, 2),
        "chi2_score": np.round(chi_sel.scores_, 2),
    }).sort_values("rfe_rank")

    print("\nRFE Top-5 Selected Features:", list(rfe_df[rfe_df["selected"]]["feature"]))
    print("RFE Eliminated Features (rank > 1):\n", rfe_df[~rfe_df["selected"]][["feature", "rfe_rank"]].head(8).to_string(index=False))
    rfe_df.to_csv(out_csv, index=False)


if __name__ == "__main__":
    data = load_breast_cancer(as_frame=True)
    compare_scalers(data.data, Path("outputs/w2d2_scaler_distributions.png"))
    compare_feature_selection(data.data, data.target, Path("outputs/w2d2_feature_selection_summary.csv"))
