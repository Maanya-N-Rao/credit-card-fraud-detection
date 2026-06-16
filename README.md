# Credit Card Fraud Detection

Robust fraud classifier handling severe class imbalance (0.17% fraud rate) on 284,807 transactions.

## Key Results
- XGBoost: **F1 = 0.82, ROC-AUC = 0.97**
- SMOTE for class imbalance · SHAP for explainability

## Tech Stack
Python · XGBoost · SMOTE (imbalanced-learn) · SHAP · Scikit-learn · Seaborn

## Run
pip install -r requirements.txt
python fraud_detection.py
