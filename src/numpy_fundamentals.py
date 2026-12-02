from pathlib import Path
import numpy as np


def inspect_arrays() -> None:
    """Create 1D, 2D, and 3D NumPy arrays and verify their shapes."""
    arr_1d = np.array([10, 20, 30, 40, 50])
    arr_2d = np.array([[1, 2, 3], [4, 5, 6]])
    arr_3d = np.arange(24).reshape(2, 3, 4)

    print("=== Task 1: 1D, 2D, 3D Arrays & Shapes ===")
    print(f"1D shape: {arr_1d.shape} | 2D shape: {arr_2d.shape} | 3D shape: {arr_3d.shape}")


def run_array_operations() -> None:
    """Perform broadcasting, vectorised ops, and matrix multiplication without loops."""
    scores = np.array([[80, 85, 90], [70, 75, 80], [90, 92, 95]], dtype=float)
    bonus = np.array([5, 3, 2])  # 1D array broadcast across rows of 2D scores
    broadcasted = scores + bonus
    normalized = (scores - scores.mean(axis=0)) / scores.std(axis=0)
    weights = np.array([[0.3], [0.3], [0.4]])
    weighted_scores = scores @ weights

    print("\n=== Task 2: Broadcasting, Vectorised Ops & Matrix Multiplication ===")
    print(f"Broadcasted (+bonus):\n{broadcasted}")
    print(f"Z-score normalized:\n{np.round(normalized, 3)}")
    print(f"Weighted scores (scores @ weights):\n{weighted_scores.ravel()}")


def analyze_csv_dataset(csv_path: Path) -> None:
    """Compute mean, std, and correlation matrix on a CSV dataset using NumPy."""
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    means = np.mean(data, axis=0)
    stds = np.std(data, axis=0)
    corr_matrix = np.corrcoef(data, rowvar=False)

    print("\n=== Task 3: CSV Dataset Statistics (Hours, Attendance, Score) ===")
    print(f"Mean: {np.round(means, 2)}")
    print(f"Std : {np.round(stds, 2)}")
    print(f"Correlation Matrix:\n{np.round(corr_matrix, 3)}")


if __name__ == "__main__":
    inspect_arrays()
    run_array_operations()
    analyze_csv_dataset(Path("data/student_scores.csv"))
