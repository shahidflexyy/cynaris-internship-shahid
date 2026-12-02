from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_training_curves(out_dir: Path) -> None:
    """Plot ML model training vs. validation loss and accuracy curves across 20 epochs."""
    rng = np.random.default_rng(42)
    epochs = np.arange(1, 21)
    train_loss = 2.5 * np.exp(-0.15 * epochs) + 0.05 * rng.normal(size=20)
    val_loss = 2.8 * np.exp(-0.12 * epochs) + 0.10 * rng.normal(size=20)
    train_acc = 1.0 - 0.90 * np.exp(-0.20 * epochs) + 0.01 * rng.normal(size=20)
    val_acc = 1.0 - 0.95 * np.exp(-0.18 * epochs) + 0.015 * rng.normal(size=20)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(epochs, train_loss, marker="o", label="Train Loss", color="#2563eb")
    ax1.plot(epochs, val_loss, marker="s", linestyle="--", label="Val Loss", color="#dc2626")
    ax1.set_title("Training vs. Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, train_acc, marker="o", label="Train Accuracy", color="#16a34a")
    ax2.plot(epochs, val_acc, marker="s", linestyle="--", label="Val Accuracy", color="#d97706")
    ax2.set_title("Training vs. Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.grid(alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_dir / "w1d5_training_curves.png", dpi=150)
    plt.close()


def plot_placement_insights(csv_path: Path, out_dir: Path) -> None:
    """Create Seaborn boxplot and regression trend plots on cleaned Indian placement data."""
    df = pd.read_csv(csv_path)
    clean_df = df[(df["cgpa"] > 0) & (df["ctc_lpa"] < 40)].dropna().copy()

    sns.set_theme(style="whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    sns.boxplot(data=clean_df, x="internships", y="ctc_lpa", hue="internships", palette="Blues", legend=False, ax=ax1)
    sns.stripplot(data=clean_df, x="internships", y="ctc_lpa", color="#1e293b", size=6, ax=ax1)
    ax1.set_title("CTC (LPA) Distribution by Internship Count")
    ax1.set_xlabel("Number of Internships")
    ax1.set_ylabel("CTC (LPA)")

    sns.regplot(data=clean_df, x="coding_score", y="ctc_lpa", scatter_kws={"alpha": 0.75}, line_kws={"color": "#dc2626"}, ax=ax2)
    ax2.set_title("Coding Assessment Score vs. Offered CTC")
    ax2.set_xlabel("Coding Score (0–100)")
    ax2.set_ylabel("CTC (LPA)")

    plt.tight_layout()
    plt.savefig(out_dir / "w1d5_placement_visuals.png", dpi=150)
    plt.close()
    print("Saved outputs/w1d5_training_curves.png and outputs/w1d5_placement_visuals.png successfully.")


if __name__ == "__main__":
    output_dir = Path("outputs")
    placement_csv = Path("data/indian_placements_eda.csv")
    plot_training_curves(output_dir)
    plot_placement_insights(placement_csv, output_dir)
