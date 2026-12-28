from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)


def build_sample_dataset() -> pd.DataFrame:
    """Create a realistic student & placement dataset with an outlier."""
    return pd.DataFrame({
        "city": ["Bengaluru", "Mumbai", "Delhi", "Bengaluru", "Chennai", "Mumbai", "Delhi", "Bengaluru"],
        "education": ["Bachelors", "Masters", "HighSchool", "PhD", "Masters", "Bachelors", "HighSchool", "PhD"],
        "role_track": ["AI/ML", "Data", "Backend", "AI/ML", "Data", "Backend", "AI/ML", "Data"],
        "study_hrs": [3.0, 5.5, 2.0, 7.5, 6.0, 4.0, 2.5, 8.0],
        "attendance": [75, 88, 68, 96, 90, 80, 72, 98],
        "projects": [1, 3, 0, 5, 4, 2, 1, 6],
        "age": [21, 24, 20, 27, 25, 22, 20, 28],
        "intern_stipend": [15000, 25000, 10000, 35000, 28000, 18000, 12000, 180000],
        "final_score": [62, 81, 54, 94, 85, 70, 58, 97],
    })


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply LabelEncoder, OneHotEncoder, and OrdinalEncoder and note trade-offs."""
    encoded = df.copy()
    encoded["track_label"] = LabelEncoder().fit_transform(df["role_track"])

    edu_order = [["HighSchool", "Bachelors", "Masters", "PhD"]]
    encoded["education_ord"] = OrdinalEncoder(categories=edu_order).fit_transform(df[["education"]])

    ohe = OneHotEncoder(sparse_output=False)
    city_ohe = ohe.fit_transform(df[["city"]])
    city_df = pd.DataFrame(city_ohe, columns=ohe.get_feature_names_out(["city"]))

    print("=== Task 1: Categorical Encoding & Trade-Offs ===")
    print("1. LabelEncoder   -> Best for 1D target labels; imposes false order on nominal inputs.")
    print("2. OrdinalEncoder -> Preserves true rank order (HighSchool < Bachelors < Masters < PhD).")
    print("3. OneHotEncoder  -> Prevents false ordering on nominal features (city), but adds columns.")
    return pd.concat([encoded, city_df], axis=1)


def scale_and_plot_distributions(df: pd.DataFrame, output_path: Path) -> None:
    """Scale numerical features with 3 scalers and plot before/after distributions."""
    values = df[["intern_stipend"]].values
    scalers = {
        "Raw Stipend": values.ravel(),
        "StandardScaler": StandardScaler().fit_transform(values).ravel(),
        "MinMaxScaler": MinMaxScaler().fit_transform(values).ravel(),
        "RobustScaler": RobustScaler().fit_transform(values).ravel(),
    }

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for ax, (title, vals) in zip(axes, scalers.items()):
        ax.hist(vals, bins=6, color="#2563eb", edgecolor="white")
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"\n=== Task 2: Feature Scaling & Plot Saved ({output_path}) ===")
    for name, vals in scalers.items():
        print(f"{name:15s} -> min={vals.min():.2f}, median={np.median(vals):.2f}, max={vals.max():.2f}")


def select_top_features(df: pd.DataFrame, k: int = 5) -> None:
    """Identify top k features using SelectKBest and document why each matters."""
    feature_cols = [
        "study_hrs", "attendance", "projects", "age", "intern_stipend",
        "education_ord", "track_label", "city_Bengaluru", "city_Chennai", "city_Delhi", "city_Mumbai",
    ]
    reasons = {
        "study_hrs": "Directly drives concept mastery and exam performance.",
        "attendance": "Captures consistent class engagement and syllabus coverage.",
        "projects": "Reflects hands-on implementation depth and problem-solving.",
        "education_ord": "Higher academic training correlates with stronger baseline rigor.",
        "age": "Acts as a proxy for prior academic/technical maturity.",
        "intern_stipend": "Signals market-validated technical skill (though skewed by outliers).",
    }
    selector = SelectKBest(score_func=f_regression, k=k)
    selector.fit(df[feature_cols], df["final_score"])
    ranking = pd.DataFrame({"feature": feature_cols, "f_score": selector.scores_}).sort_values(
        by="f_score", ascending=False
    )

    print(f"\n=== Task 3: Top {k} Features via SelectKBest ===")
    for _, row in ranking.head(k).iterrows():
        feat = row["feature"]
        print(f"- {feat:14s} (F={row['f_score']:6.2f}): {reasons.get(feat, 'Strong statistical signal.')}")


if __name__ == "__main__":
    raw_df = build_sample_dataset()
    encoded_df = encode_categorical_features(raw_df)
    scale_and_plot_distributions(encoded_df, Path("outputs/scaler_distributions.png"))
    select_top_features(encoded_df, k=5)
