# Model Card — Week 4 Evaluation & Fairness Audit

- **Model Details:** Logistic Regression & Random Forest classifiers evaluated in Week 4 (`w4d1_evaluation.py`, `w4d2_tuning_regularisation.py`, `w4d6_responsible_ai_audit.py`).
- **Intended Use:** Educational benchmarking and fairness-audit workflows; not approved for standalone clinical, legal, or credit-denial decisions.
- **Factors:** Demographic proxies, representation balance, and deployment domain shifts (e.g., urban vs. rural).
- **Metrics:** Precision, Recall, F1-Score, ROC-AUC, Stratified K-Fold CV, Disparate Impact (80% rule), Demographic Parity difference, and TPR/FPR gaps.
- **Ethical Considerations & Caveats:** Accuracy alone can mask sub-group disparities; reweighing improves parity but can trade off raw accuracy.

## India AI Bias Case Analysis (UIDAI / Aadhaar Facial Authentication)
Published audits and policy discussions around biometric facial recognition in India (including UIDAI/Aadhaar-scale deployments) have highlighted lower accuracy rates for darker skin tones and lighting/camera variance. Root causes stem from representation and measurement bias: training and calibration sets under-representing diverse complexions, low-resolution mobile sensors in rural areas, and evaluation aggregates that report overall pass rates instead of sub-group false-rejection rates. Proposed fixes include expanding diverse demographic calibration data, enforcing sub-group false-reject thresholds before rollout, supporting multi-modal fallback authentication (OTP/iris/assisted verification), and aligning audits with India's DPDP Act 2023 accountability expectations.
