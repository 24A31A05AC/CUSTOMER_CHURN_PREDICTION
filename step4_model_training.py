"""
Customer Churn Prediction Using Classification Models
Step 4: Model Training and Evaluation

Uses the train/test files saved by Step 2:
    X_train.csv, X_test.csv, y_train.csv, y_test.csv
All five models are trained on the SAME training set and evaluated on the
SAME test set.
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, classification_report)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
FIG_DIR = "model_figures"
os.makedirs(FIG_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


# ======================================================================
# 1. LOAD THE PREPROCESSED TRAIN / TEST DATA (created in Step 2)
# ======================================================================
for f in ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]:
    if not os.path.exists(f):
        raise FileNotFoundError(f"{f} not found. Run step2_preprocessing.py "
                                f"first (it creates this file).")

X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv")["Churn"]
y_test = pd.read_csv("y_test.csv")["Churn"]

print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
print(f"Churn rate -> train: {y_train.mean():.4f} | test: {y_test.mean():.4f}")


# ======================================================================
# 2. SCALING
# ======================================================================
# Only the three real-valued columns need scaling. The other columns are
# already 0/1. Scaling is placed INSIDE a Pipeline, so the scaler learns its
# mean/std from the training data only (no data leakage).
# Logistic Regression, KNN and SVM are sensitive to feature scale.
# Decision Tree and Random Forest are not, so they get no scaler.
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def with_scaler(model):
    scaler = ColumnTransformer(
        [("scale", StandardScaler(), NUM_COLS)], remainder="passthrough")
    return Pipeline([("prep", scaler), ("model", model)])


# ======================================================================
# 3. DEFINE THE FIVE MODELS
# ======================================================================
# Settings are fixed, reasonable values (no hyperparameter tuning yet).
models = {
    "Logistic Regression": with_scaler(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),

    # An unlimited-depth tree memorizes the training data, so depth is capped.
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=20, random_state=RANDOM_STATE),

    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, n_jobs=-1,
        random_state=RANDOM_STATE),

    "KNN": with_scaler(KNeighborsClassifier(n_neighbors=11)),

    # probability=True lets SVM output probabilities, needed for ROC-AUC.
    "SVM (RBF)": with_scaler(
        SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
}


# ======================================================================
# 4. TRAIN, PREDICT, EVALUATE
# ======================================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows, roc_data, conf_mats, reports = [], {}, {}, {}

for name, model in models.items():
    print(f"\nTraining {name} ...")
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    y_pred = model.predict(X_test)                 # class labels (0/1)
    y_prob = model.predict_proba(X_test)[:, 1]     # probability of churn

    # 5-fold cross-validated ROC-AUC on the TRAINING data only, to see how
    # stable each model is (the test set is not touched here).
    cv_auc = cross_val_score(model, X_train, y_train, cv=cv,
                             scoring="roc_auc", n_jobs=-1)

    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Train Accuracy": accuracy_score(y_train, model.predict(X_train)),
        "CV ROC-AUC (train)": cv_auc.mean(),
        "Train Time (s)": train_time,
    })
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))
    conf_mats[name] = confusion_matrix(y_test, y_pred)
    reports[name] = classification_report(
        y_test, y_pred, target_names=["Stayed (0)", "Churned (1)"])

results = pd.DataFrame(rows).set_index("Model")


# ======================================================================
# 5. RESULTS
# ======================================================================
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")

print("\n" + "=" * 78)
print("TEST-SET COMPARISON (positive class = Churn = 1)")
print("=" * 78)
print(results[["Accuracy", "Precision", "Recall", "F1-Score",
               "ROC-AUC"]].to_string())

print("\n" + "=" * 78)
print("OVERFITTING / STABILITY CHECK")
print("=" * 78)
check = results[["Train Accuracy", "Accuracy", "CV ROC-AUC (train)",
                 "ROC-AUC", "Train Time (s)"]].copy()
check["Train-Test Acc Gap"] = check["Train Accuracy"] - check["Accuracy"]
print(check.to_string())

print("\n" + "=" * 78)
print("CONFUSION MATRICES  [[TN FP], [FN TP]]")
print("=" * 78)
for name, cm in conf_mats.items():
    tn, fp, fn, tp = cm.ravel()
    print(f"{name:20s} TN={tn:4d} FP={fp:4d} FN={fn:4d} TP={tp:4d}")

print("\n" + "=" * 78)
print("CLASSIFICATION REPORTS")
print("=" * 78)
for name, rep in reports.items():
    print(f"\n--- {name} ---\n{rep}")

print("=" * 78)
print("RANKING BY EACH METRIC")
print("=" * 78)
for metric in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
    best = results[metric].idxmax()
    print(f"Best {metric:9s}: {best} ({results.loc[best, metric]:.4f})")

results.to_csv("model_comparison_results.csv")
print("\nSaved: model_comparison_results.csv")


# ======================================================================
# 6. GRAPHS
# ======================================================================
# 6a. ROC curves
fig, ax = plt.subplots(figsize=(7, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate (Recall)")
ax.set_title("ROC Curves on the Test Set")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/roc_curves.png", dpi=130)
plt.close(fig)

# 6b. Metric comparison bar chart
metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
fig, ax = plt.subplots(figsize=(11, 5))
results[metrics].plot(kind="bar", ax=ax, width=0.8)
ax.set_title("Model Comparison on the Test Set")
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.set_ylim(0, 1)
ax.set_xticklabels(results.index, rotation=0)
ax.legend(loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/metric_comparison.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# 6c. Confusion matrices
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
for ax, (name, cm) in zip(axes, conf_mats.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Stayed", "Churned"],
                yticklabels=["Stayed", "Churned"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/confusion_matrices.png", dpi=130)
plt.close(fig)

# 6d. Top features from the models that expose them
rf = models["Random Forest"]
lr = models["Logistic Regression"]
rf_imp = pd.Series(rf.feature_importances_, index=X_train.columns)
# Order of columns after the ColumnTransformer: scaled numeric first, then rest
lr_cols = NUM_COLS + [c for c in X_train.columns if c not in NUM_COLS]
lr_coef = pd.Series(lr.named_steps["model"].coef_[0], index=lr_cols)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
rf_imp.sort_values().tail(12).plot(kind="barh", ax=axes[0], color="#4C9BE8")
axes[0].set_title("Random Forest: Top 12 Feature Importances")
top_lr = lr_coef.reindex(lr_coef.abs().sort_values().tail(12).index)
top_lr.plot(kind="barh", ax=axes[1],
            color=["#E8604C" if v > 0 else "#4C9BE8" for v in top_lr])
axes[1].set_title("Logistic Regression: Top 12 Coefficients\n"
                  "(red = raises churn, blue = lowers churn)")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/feature_importance.png", dpi=130)
plt.close(fig)

print(f"\nTop 8 Random Forest features:\n"
      f"{rf_imp.sort_values(ascending=False).head(8).round(4).to_string()}")
print(f"\nTop 8 Logistic Regression coefficients (by size):\n"
      f"{lr_coef.reindex(lr_coef.abs().sort_values(ascending=False).head(8).index).round(3).to_string()}")
print(f"\nFigures saved in: {FIG_DIR}/")
import joblib

joblib.dump(models, "trained_models.joblib")
print("Trained models saved successfully.")