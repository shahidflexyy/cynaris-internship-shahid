from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Load dataset
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Compare scaled SVM (linear & RBF) vs KNN across k values
models = {
    "SVM (Linear)": SVC(kernel="linear", C=1.0, random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
    "KNN (k=3)": KNeighborsClassifier(n_neighbors=3),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "KNN (k=11)": KNeighborsClassifier(n_neighbors=11),
}

print("=== SVM vs KNN Comparison (Scaled) ===")
for name, clf in models.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"  {name:15s}: {acc:.4f}")
