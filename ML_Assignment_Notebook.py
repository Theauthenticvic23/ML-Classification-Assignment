# ============================================================
# MACHINE LEARNING CLASSIFICATION ASSIGNMENT
# Author: Adesina Victor Oluwapelumi
# Matric No: KDUSEN23001
# Dataset: Heart Disease UCI (Kaggle)
# ============================================================

# ============================================================
# CELL 1 — Import Libraries
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             f1_score, confusion_matrix,
                             ConfusionMatrixDisplay, classification_report)

# Plot styling
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 120

print("All libraries imported successfully.")


# ============================================================
# CELL 2 — TASK 1: Load and Inspect the Dataset
# ============================================================
# Dataset: Heart Disease UCI
# Source: https://www.kaggle.com/datasets/ronitf/heart-disease-uci
# Target column: 'target' (1 = disease present, 0 = no disease)

df = pd.read_csv('/kaggle/input/heart-disease-uci/heart.csv')

print("=" * 50)
print("TASK 1: DATASET INSPECTION")
print("=" * 50)

print(f"\nNumber of Rows    : {df.shape[0]}")
print(f"Number of Columns : {df.shape[1]}")
print(f"\nColumn Names:\n{list(df.columns)}")

print(f"\nMissing Values Per Column:")
print(df.isnull().sum())
print(f"\nTotal Missing Values: {df.isnull().sum().sum()}")

print(f"\nData Types:")
print(df.dtypes)

print(f"\nBasic Statistics:")
df.describe()


# ============================================================
# CELL 3 — Dataset Preview
# ============================================================
print("First 5 rows of the dataset:")
df.head()


# ============================================================
# CELL 4 — Visualisation 1: Target Distribution
# ============================================================
fig, ax = plt.subplots(figsize=(6, 4))
counts = df['target'].value_counts()
bars = ax.bar(['No Disease (0)', 'Disease (1)'], counts.values,
               color=['#4C72B0', '#DD8452'], edgecolor='white', linewidth=0.8)
ax.set_title('Target Variable Distribution', fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel('Condition', fontsize=11)
ax.set_ylabel('Count', fontsize=11)
for bar, count in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            str(count), ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('target_distribution.png', bbox_inches='tight')
plt.show()
print("Figure 1: Target distribution chart saved.")


# ============================================================
# CELL 5 — Visualisation 2: Missing Values Heatmap
# ============================================================
fig, ax = plt.subplots(figsize=(10, 3))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False,
            cmap='YlOrRd', ax=ax)
ax.set_title('Missing Values Heatmap (Yellow = Missing)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('missing_values_heatmap.png', bbox_inches='tight')
plt.show()
print("Figure 2: Missing values heatmap saved.")


# ============================================================
# CELL 6 — Visualisation 3: Feature Correlation Heatmap
# ============================================================
fig, ax = plt.subplots(figsize=(11, 8))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, linewidths=0.5, ax=ax, annot_kws={"size": 8})
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', bbox_inches='tight')
plt.show()
print("Figure 3: Correlation heatmap saved.")


# ============================================================
# CELL 7 — TASK 2: Prepare the Dataset
# ============================================================
print("=" * 50)
print("TASK 2: DATA PREPARATION")
print("=" * 50)

df_clean = df.copy()

# --- Handle Missing Values ---
# Numeric columns: fill with median (robust to outliers)
numeric_cols = df_clean.select_dtypes(include=['float64', 'int64']).columns.tolist()
if 'target' in numeric_cols:
    numeric_cols.remove('target')

for col in numeric_cols:
    missing = df_clean[col].isnull().sum()
    if missing > 0:
        median_val = df_clean[col].median()
        df_clean[col].fillna(median_val, inplace=True)
        print(f"  Filled {missing} missing values in '{col}' with median ({median_val:.2f})")

# Categorical columns: fill with mode
categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
for col in categorical_cols:
    missing = df_clean[col].isnull().sum()
    if missing > 0:
        mode_val = df_clean[col].mode()[0]
        df_clean[col].fillna(mode_val, inplace=True)
        print(f"  Filled {missing} missing values in '{col}' with mode ('{mode_val}')")

print(f"\nMissing values after handling: {df_clean.isnull().sum().sum()}")

# --- Encode Categorical Features ---
le = LabelEncoder()
for col in categorical_cols:
    df_clean[col] = le.fit_transform(df_clean[col])
    print(f"  Encoded categorical column: '{col}'")

print("\nData preparation complete.")
print(f"Final dataset shape: {df_clean.shape}")
df_clean.head()


# ============================================================
# CELL 8 — Train/Test Split
# ============================================================
X = df_clean.drop('target', axis=1)
y = df_clean['target']

# Scale features (important for Logistic Regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size : {X_train.shape[0]} samples")
print(f"Testing set size  : {X_test.shape[0]} samples")
print(f"Features used     : {X_train.shape[1]}")


# ============================================================
# CELL 9 — TASK 3: Build the 3 Classification Models
# ============================================================
print("=" * 50)
print("TASK 3: MODEL TRAINING")
print("=" * 50)

# 1. Logistic Regression
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
print("✓ Logistic Regression trained")

# 2. Decision Tree
dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
print("✓ Decision Tree trained")

# 3. Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
print("✓ Random Forest trained")

print("\nAll 3 models trained successfully!")


# ============================================================
# CELL 10 — TASK 4: Evaluate the Models
# ============================================================
print("=" * 50)
print("TASK 4: MODEL EVALUATION")
print("=" * 50)

models = {
    'Logistic Regression': lr_pred,
    'Decision Tree':       dt_pred,
    'Random Forest':       rf_pred
}

results = []
for name, pred in models.items():
    acc  = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, average='weighted', zero_division=0)
    f1   = f1_score(y_test, pred, average='weighted', zero_division=0)
    results.append({'Model': name, 'Accuracy': acc, 'Precision': prec, 'F1-Score': f1})

    print(f"\n{'─'*40}")
    print(f"Model     : {name}")
    print(f"Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"Precision : {prec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, pred)}")

results_df = pd.DataFrame(results)
print("\nSummary Table:")
print(results_df.to_string(index=False))


# ============================================================
# CELL 11 — Visualisation 4: Confusion Matrices
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Confusion Matrices — All Three Models',
             fontsize=14, fontweight='bold', y=1.02)

colors = ['Blues', 'Greens', 'Oranges']
for ax, (name, pred), cmap in zip(axes, models.items(), colors):
    cm = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=['No Disease', 'Disease'])
    disp.plot(ax=ax, colorbar=False, cmap=cmap)
    ax.set_title(name, fontsize=12, fontweight='bold', pad=8)
    ax.set_xlabel('Predicted Label', fontsize=10)
    ax.set_ylabel('True Label', fontsize=10)

plt.tight_layout()
plt.savefig('confusion_matrices.png', bbox_inches='tight')
plt.show()
print("Figure 4: Confusion matrices saved.")


# ============================================================
# CELL 12 — Visualisation 5: Model Performance Comparison Bar Chart
# ============================================================
metrics = ['Accuracy', 'Precision', 'F1-Score']
x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(9, 5))
bars1 = ax.bar(x - width, results_df.loc[0, metrics], width, label='Logistic Regression',
               color='#4C72B0', edgecolor='white')
bars2 = ax.bar(x,          results_df.loc[1, metrics], width, label='Decision Tree',
               color='#55A868', edgecolor='white')
bars3 = ax.bar(x + width,  results_df.loc[2, metrics], width, label='Random Forest',
               color='#DD8452', edgecolor='white')

ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=12)
ax.set_ylabel('Score', fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.set_ylim(0, 1.1)
ax.legend(fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.2f}', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 4), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('model_comparison.png', bbox_inches='tight')
plt.show()
print("Figure 5: Model comparison chart saved.")


# ============================================================
# CELL 13 — Visualisation 6: Feature Importance (Random Forest)
# ============================================================
importances = rf_model.feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 6))
colors_fi = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(feat_imp)))
feat_imp.plot(kind='barh', ax=ax, color=colors_fi, edgecolor='white')
ax.set_title('Feature Importance — Random Forest', fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel('Importance Score', fontsize=11)
ax.axvline(feat_imp.mean(), color='navy', linestyle='--', linewidth=1.2,
           label=f'Mean ({feat_imp.mean():.3f})')
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig('feature_importance.png', bbox_inches='tight')
plt.show()
print("Figure 6: Feature importance chart saved.")


# ============================================================
# CELL 14 — Final Summary
# ============================================================
best_model = results_df.loc[results_df['Accuracy'].idxmax(), 'Model']
best_acc   = results_df['Accuracy'].max()

print("=" * 50)
print("FINAL SUMMARY")
print("=" * 50)
print(f"\nBest Performing Model : {best_model}")
print(f"Best Accuracy         : {best_acc*100:.2f}%")
print(f"\nAll results:")
print(results_df.to_string(index=False))
print("\nAll tasks completed successfully!")
print("Author: Adesina Victor Oluwapelumi | KDUSEN23001")
