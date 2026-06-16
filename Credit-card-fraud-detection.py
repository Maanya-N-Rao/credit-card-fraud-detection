# fraud_detection.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, roc_auc_score,
                              f1_score, confusion_matrix, roc_curve)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── 1. Synthetic Data (mirrors Kaggle creditcard.csv structure) ────────────────
np.random.seed(42)
N = 284_807
FRAUD_RATE = 0.0017

n_fraud  = int(N * FRAUD_RATE)
n_normal = N - n_fraud

# PCA-like V features
def gen_transactions(n, is_fraud):
    base = -2 if is_fraud else 0
    V = np.random.randn(n, 28) + base * np.eye(28, 28)[:n].T[:28].T * 0.3
    time   = np.random.uniform(0, 172792, n)
    amount = np.random.exponential(50 if is_fraud else 88, n)
    label  = np.ones(n, dtype=int) if is_fraud else np.zeros(n, dtype=int)
    return np.column_stack([time, V, amount, label])

cols = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
normal_data = gen_transactions(n_normal, False)
fraud_data  = gen_transactions(n_fraud,  True)
df = pd.DataFrame(np.vstack([normal_data, fraud_data]), columns=cols)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Dataset: {df.shape[0]:,} transactions | Fraud: {df['Class'].mean():.4%}")

# ── 2. EDA ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Credit Card Fraud — EDA', fontsize=14, fontweight='bold')

axes[0].bar(['Normal','Fraud'], df['Class'].value_counts().values,
            color=['steelblue','crimson'], edgecolor='k')
axes[0].set_title('Class Distribution')
axes[0].set_ylabel('Count')

axes[1].hist(df[df['Class']==0]['Amount'], bins=60, alpha=0.6, label='Normal', color='steelblue')
axes[1].hist(df[df['Class']==1]['Amount'], bins=60, alpha=0.8, label='Fraud',  color='crimson')
axes[1].set_xlim(0, 500); axes[1].set_title('Transaction Amount'); axes[1].legend()

corr_top = df[[f'V{i}' for i in range(1,6)] + ['Amount','Class']].corr()['Class'].drop('Class')
axes[2].bar(corr_top.index, corr_top.values, color='steelblue', edgecolor='k')
axes[2].set_title('Feature Correlation with Fraud')
axes[2].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('eda_fraud.png', dpi=150, bbox_inches='tight')
plt.show()

# ── 3. Preprocessing ──────────────────────────────────────────────────────────
scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled']   = scaler.fit_transform(df[['Time']])

feat_cols = [f'V{i}' for i in range(1, 29)] + ['Amount_scaled', 'Time_scaled']
X = df[feat_cols].values
y = df['Class'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# ── 4. SMOTE ──────────────────────────────────────────────────────────────────
sm = SMOTE(random_state=42, k_neighbors=5)
X_res, y_res = sm.fit_resample(X_train, y_train)
print(f"After SMOTE → {y_res.sum():,} fraud / {(y_res==0).sum():,} normal")

# ── 5. Models ─────────────────────────────────────────────────────────────────
results = {}

# Logistic Regression
lr = LogisticRegression(max_iter=1000, C=0.1, random_state=42)
lr.fit(X_res, y_res)
lr_pred  = lr.predict(X_test)
lr_proba = lr.predict_proba(X_test)[:, 1]
results['Logistic Regression'] = {
    'f1':  f1_score(y_test, lr_pred),
    'auc': roc_auc_score(y_test, lr_proba),
    'proba': lr_proba, 'pred': lr_pred
}

# XGBoost
xgb_model = xgb.XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=1, random_state=42,
    use_label_encoder=False, eval_metric='auc'
)
xgb_model.fit(X_res, y_res, verbose=False)
xgb_pred  = xgb_model.predict(X_test)
xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
results['XGBoost'] = {
    'f1':  f1_score(y_test, xgb_pred),
    'auc': roc_auc_score(y_test, xgb_proba),
    'proba': xgb_proba, 'pred': xgb_pred
}

# SVM (on subset for speed)
idx = np.random.choice(len(X_res), 20_000, replace=False)
svm = SVC(kernel='rbf', C=1, gamma='scale', probability=True, random_state=42)
svm.fit(X_res[idx], y_res[idx])
svm_pred  = svm.predict(X_test)
svm_proba = svm.predict_proba(X_test)[:, 1]
results['SVM'] = {
    'f1':  f1_score(y_test, svm_pred),
    'auc': roc_auc_score(y_test, svm_proba),
    'proba': svm_proba, 'pred': svm_pred
}

print("\n📊 Model Comparison:")
print(f"{'Model':<22} {'F1':>6} {'AUC':>6}")
print("-" * 36)
for name, m in results.items():
    print(f"{name:<22} {m['f1']:>6.4f} {m['auc']:>6.4f}")

# ── 6. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Fraud Detection — Model Results', fontsize=14, fontweight='bold')

# ROC Curves
for name, m in results.items():
    fpr, tpr, _ = roc_curve(y_test, m['proba'])
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={m['auc']:.3f})")
axes[0].plot([0,1],[0,1],'k--')
axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR')
axes[0].set_title('ROC Curves'); axes[0].legend()

# Confusion Matrix (XGBoost)
cm = confusion_matrix(y_test, xgb_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=['Normal','Fraud'], yticklabels=['Normal','Fraud'])
axes[1].set_title('XGBoost Confusion Matrix')

# SHAP Feature Importance
explainer = shap.TreeExplainer(xgb_model)
shap_vals  = explainer.shap_values(X_test[:500])
shap_mean  = np.abs(shap_vals).mean(axis=0)
top_idx    = np.argsort(shap_mean)[-10:]
axes[2].barh([feat_cols[i] for i in top_idx], shap_mean[top_idx], color='steelblue')
axes[2].set_title('SHAP Feature Importance (XGBoost)')

plt.tight_layout()
plt.savefig('fraud_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Chart saved: fraud_results.png")