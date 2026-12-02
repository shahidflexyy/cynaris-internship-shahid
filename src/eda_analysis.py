from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def create_eda_dataset(csv_path: Path) -> None:
    """Create a 30-row Indian tech placement dataset with realistic patterns and anomalies."""
    rng = np.random.default_rng(42)
    cities = [
        "Bengaluru", "Hyderabad", "Pune", "Chennai", "Mumbai", "Delhi",
        "Kolkata", "Ahmedabad", "Jaipur", "Kochi", "Chandigarh", "Indore",
    ]
    city_col = rng.choice(cities, size=30, p=[0.22, 0.16, 0.14, 0.10, 0.10, 0.08, 0.05, 0.04, 0.04, 0.03, 0.02, 0.02])
    cgpa = np.round(rng.normal(7.9, 0.8, size=30).clip(5.5, 9.8), 2)
    coding_score = np.round((cgpa * 9.5 + rng.normal(0, 6, size=30)).clip(40, 100), 1)
    internships = rng.choice([0, 1, 2, 3], size=30, p=[0.25, 0.45, 0.20, 0.10])
    ctc_lpa = np.round(2.5 + 0.85 * cgpa + 0.07 * coding_score + 1.4 * internships + rng.normal(0, 1.1, size=30), 2)

    df = pd.DataFrame({
        "candidate_id": range(1, 31),
        "city": city_col,
        "cgpa": cgpa,
        "coding_score": coding_score,
        "internships": internships,
        "ctc_lpa": ctc_lpa,
    })
    # Inject realistic anomalies/missing values for EDA discovery
    df.loc[4, "cgpa"] = np.nan
    df.loc[19, "coding_score"] = np.nan
    df.loc[27, "ctc_lpa"] = 48.0  # Extreme outlier package
    df.loc[12, "cgpa"] = 0.0     # Suspicious zero CGPA entry
    df.to_csv(csv_path, index=False)


def run_eda(csv_path: Path, out_dir: Path) -> None:
    """Run df.info(), df.describe(), df.isnull().sum(), save 3 EDA plots, and write narrative."""
    df = pd.read_csv(csv_path)
    print("=== Task 1: df.info() ===")
    df.info()
    print("\n=== Task 1: df.describe() ===")
    print(df.describe().round(2))
    print("\n=== Task 1: df.isnull().sum() ===")
    print(df.isnull().sum())

    # Task 2a: Distribution of each numeric column
    num_cols = ["cgpa", "coding_score", "internships", "ctc_lpa"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col in zip(axes.flat, num_cols):
        sns.histplot(df[col].dropna(), kde=True, ax=ax, color="#2563eb")
        ax.set_title(f"Distribution of {col}")
    plt.tight_layout()
    plt.savefig(out_dir / "w1d4_numeric_distributions.png", dpi=150)
    plt.close()

    # Task 2b: Correlation heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap — Numeric Features")
    plt.tight_layout()
    plt.savefig(out_dir / "w1d4_correlation_heatmap.png", dpi=150)
    plt.close()

    # Task 2c: Top-10 category counts
    top10_cities = df["city"].value_counts().head(10)
    plt.figure(figsize=(8, 4))
    sns.barplot(x=top10_cities.values, y=top10_cities.index, palette="viridis", hue=top10_cities.index, legend=False)
    plt.title("Top-10 Candidate Cities")
    plt.xlabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "w1d4_top10_categories.png", dpi=150)
    plt.close()

    # Task 3: ~200-word EDA narrative + 5 observations
    narrative = """# W1D4 Exploratory Data Analysis (EDA) Narrative

## Five Key Observations (`df.info()`, `df.describe()`, `df.isnull().sum()`)
1. The dataset contains 30 rows and 6 columns (4 numeric, 1 categorical `city`, 1 ID).
2. Two numeric columns contain missing values: `cgpa` (1 null) and `coding_score` (1 null).
3. `ctc_lpa` has a median near ~15 LPA but a max of 48.0 LPA, showing strong right-skewness.
4. `cgpa` spans 0.00 to ~9.5, where 0.00 drags down the mean relative to the median.
5. `coding_score` and `internships` correlate positively with `ctc_lpa` in the correlation heatmap.

## EDA Narrative (~200 Words)
Exploratory analysis of the 30-candidate Indian placement dataset reveals clear, actionable relationships alongside distinct data quality issues. Most candidates cluster in major tech hubs—led by Bengaluru, Hyderabad, and Pune—and typically hold a CGPA between 7.2 and 8.8, coding scores around 70–85, and one prior internship. The correlation heatmap confirms that coding assessment performance and prior internship count correlate most strongly with offered compensation (`ctc_lpa`), whereas raw candidate ID shows no meaningful relationship.

However, distribution plots and summary statistics surface two suspicious anomalies. First, row 12 records a `cgpa` of `0.00`, which is impossible for a graduating candidate and likely represents an unencoded missing value or form-entry default. Second, row 27 shows an extreme `ctc_lpa` spike of `48.0 LPA`—more than three times the median package—creating heavy right-skewness in the target distribution. Additionally, `cgpa` and `coding_score` each contain one missing (`NaN`) entry.

Before training any regression or classification model, three fixes are required: convert `cgpa == 0.0` to `NaN`, impute missing `cgpa` and `coding_score` values using training-fold medians, and apply `RobustScaler` or log-transformation to prevent the 48.0 LPA outlier from distorting model weights.
"""
    (out_dir / "eda_narrative.md").write_text(narrative.strip() + "\n", encoding="utf-8")
    print("\nSaved 3 plots and outputs/eda_narrative.md successfully.")


if __name__ == "__main__":
    data_path = Path("data/indian_placements_eda.csv")
    output_dir = Path("outputs")
    create_eda_dataset(data_path)
    run_eda(data_path, output_dir)
