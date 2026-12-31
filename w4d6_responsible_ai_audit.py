import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
n_samples = 1000
group = rng.binomial(1, 0.65, size=n_samples)
base_score = rng.normal(loc=0.0, scale=1.0, size=n_samples)
feature_a = base_score + np.where(group == 1, 0.6, -0.3)
feature_b = rng.normal(loc=0.0, scale=1.0, size=n_samples)
y = ((0.8 * feature_a + 0.5 * feature_b + rng.normal(0, 0.6, n_samples)) > 0.2).astype(int)

X = pd.DataFrame({"feature_a": feature_a, "feature_b": feature_b})
X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
    X, y, group, test_size=0.3, random_state=42, stratify=y
)

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])
clf.fit(X_train, y_train)
preds = clf.predict(X_test)

def fairness_report(label, y_true, y_pred, grp):
    rate_priv = y_pred[grp == 1].mean()
    rate_unpriv = y_pred[grp == 0].mean()
    di = rate_unpriv / rate_priv if rate_priv > 0 else 0.0
    dp_diff = abs(rate_priv - rate_unpriv)

    def tpr_fpr(mask):
        yt, yp = y_true[mask], y_pred[mask]
        tp = np.sum((yt == 1) & (yp == 1))
        fn = np.sum((yt == 1) & (yp == 0))
        fp = np.sum((yt == 0) & (yp == 1))
        tn = np.sum((yt == 0) & (yp == 0))
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        return tpr, fpr

    tpr_priv, fpr_priv = tpr_fpr(grp == 1)
    tpr_unpriv, fpr_unpriv = tpr_fpr(grp == 0)
    print(f"=== {label} ===")
    print(f"Accuracy         : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Pos Rate (Priv=1): {rate_priv:.4f} | (Unpriv=0): {rate_unpriv:.4f}")
    print(f"Disparate Impact : {di:.4f} (80% rule flag: {'PASS' if di >= 0.8 else 'BIAS_RISK'})")
    print(f"DP Difference    : {dp_diff:.4f}")
    print(f"TPR Gap          : {abs(tpr_priv - tpr_unpriv):.4f} | FPR Gap: {abs(fpr_priv - fpr_unpriv):.4f}\n")

fairness_report("Baseline LogisticRegression", y_test, preds, g_test)

sample_weights = np.ones(len(y_train), dtype=float)
for g_val in [0, 1]:
    for y_val in [0, 1]:
        mask = (g_train == g_val) & (y_train == y_val)
        expected = (g_train == g_val).mean() * (y_train == y_val).mean() * len(y_train)
        observed = mask.sum()
        sample_weights[mask] = expected / observed if observed > 0 else 1.0

rw_clf = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])
rw_clf.fit(X_train, y_train, model__sample_weight=sample_weights)
rw_preds = rw_clf.predict(X_test)
fairness_report("Reweighed LogisticRegression", y_test, rw_preds, g_test)

coefs = clf.named_steps["model"].coef_[0]
print("Feature Contributions (std-space weights):", dict(zip(X.columns, np.round(coefs, 4))))

try:
    import shap
    explainer = shap.LinearExplainer(clf.named_steps["model"], clf.named_steps["scaler"].transform(X_train))
    shap_vals = explainer.shap_values(clf.named_steps["scaler"].transform(X_test))
    print("SHAP mean |value|:", dict(zip(X.columns, np.round(np.abs(shap_vals).mean(axis=0), 4))))
except Exception as exc:
    print("SHAP fallback note:", type(exc).__name__)

bc = load_breast_cancer()
print(f"Reference W4D1 Dataset Check: {bc.data.shape[0]} rows, {bc.data.shape[1]} features")
