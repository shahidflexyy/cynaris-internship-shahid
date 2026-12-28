from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split


def run_smote_experiment(out_png: Path) -> None:
    """Apply SMOTE strictly on training data and compare test F1 before vs. after."""
    X, y = make_classification(
        n_samples=600, n_features=10, weights=[0.90, 0.10], random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    before_counts = Counter(y_train)
    baseline_clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)
    f1_before = f1_score(y_test, baseline_clf.predict(X_test))

    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    after_counts = Counter(y_res)

    smote_clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_res, y_res)
    preds_after = smote_clf.predict(X_test)
    f1_after = f1_score(y_test, preds_after)

    print("Train counts before SMOTE:", before_counts)
    print("Train counts after SMOTE :", after_counts)
    print(f"Minority Test F1 -> Baseline: {f1_before:.4f} | After SMOTE: {f1_after:.4f}")
    print("\nClassification Report (After SMOTE):\n", classification_report(y_test, preds_after))

    summary_df = pd.DataFrame({
        "Stage": ["Before SMOTE (Train)", "After SMOTE (Train)"],
        "Majority (0)": [before_counts[0], after_counts[0]],
        "Minority (1)": [before_counts[1], after_counts[1]],
    }).set_index("Stage")

    ax = summary_df.plot(kind="bar", figsize=(6.5, 4), color=["#2563eb", "#f97316"], rot=0)
    ax.set_title("Training Class Distribution Before vs. After SMOTE")
    ax.set_ylabel("Sample Count")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"Saved class distribution plot to {out_png}")


if __name__ == "__main__":
    run_smote_experiment(Path("outputs/w2d3_smote_distribution.png"))
