import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score,
)

sns.set_style("whitegrid")

# Load trained models from Step 4
models = joblib.load("trained_models.joblib")

# Load test data from Step 2
X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv")["Churn"]

print("Models loaded:", list(models.keys()))
print("Test data shape:", X_test.shape)

X_test_map = {}
# y_test: true labels of your held-out test set (0 = stayed, 1 = churned)
# By default every model is evaluated on X_test.
# If some models were trained on scaled data (e.g. Logistic Regression, SVM),
# give them their scaled test set here; otherwise leave the dict empty.
X_test_map = {
    # "Logistic Regression": X_test_scaled,
    # "SVM":                 X_test_scaled,
}

# If you saved models with joblib instead, load them like this:
# import joblib
# models = {"Random Forest": joblib.load("rf_model.pkl"), ...}

# ---------------------------------------------------------------------------
# 2. Get predictions and scores from each model
# ---------------------------------------------------------------------------
results, preds, scores = [], {}, {}

for name, model in models.items():
    X_eval = X_test_map.get(name, X_test)
    y_pred = model.predict(X_eval)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_eval)[:, 1]
    else:  # e.g. SVC(probability=False)
        y_score = model.decision_function(X_eval)

    preds[name], scores[name] = y_pred, y_score
    results.append({
        "Model":     name,
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1-Score":  f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_test, y_score),
        "PR-AUC":    average_precision_score(y_test, y_score),
    })

results_df = (pd.DataFrame(results)
              .sort_values(["F1-Score", "Recall"], ascending=False)
              .reset_index(drop=True))
results_df.index += 1  # rank starts at 1

print("=" * 80)
print("MODEL COMPARISON TABLE (sorted by F1-Score, then Recall)")
print("=" * 80)
print(results_df.round(4).to_string())
results_df.to_csv("model_comparison_results.csv", index_label="Rank")

# Highlighted table (works in Jupyter)
try:
    from IPython.display import display
    display(results_df.round(4).style
            .highlight_max(subset=results_df.columns[1:], color="lightgreen")
            .set_caption("Model comparison (best value per metric in green)"))
except Exception:
    pass

# Class balance reminder
print("\nTest-set class distribution:")
print(pd.Series(y_test).value_counts().rename({0: "Stayed (0)", 1: "Churned (1)"}))

# ---------------------------------------------------------------------------
# 3. Metric comparison graphs
# ---------------------------------------------------------------------------
metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

# 3a. One grouped bar chart with all five metrics
plot_df = results_df.melt(id_vars="Model", value_vars=metrics,
                          var_name="Metric", value_name="Score")
plt.figure(figsize=(14, 6))
ax = sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="viridis")
plt.title("Model Performance Comparison - All Metrics", fontsize=14, fontweight="bold")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.legend(loc="lower right", ncol=5)
plt.tight_layout()
plt.savefig("comparison_all_metrics.png", dpi=300)
plt.show()

# 3b. Individual chart per metric
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for ax, metric in zip(axes.ravel(), metrics):
    order = results_df.sort_values(metric, ascending=False)
    sns.barplot(data=order, x=metric, y="Model", ax=ax, palette="Blues_r")
    for i, v in enumerate(order[metric]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1)
    ax.set_title(f"{metric} Comparison", fontweight="bold")
    ax.set_ylabel("")
axes.ravel()[-1].axis("off")
plt.tight_layout()
plt.savefig("comparison_individual_metrics.png", dpi=300)
plt.show()

# ---------------------------------------------------------------------------
# 4. Confusion matrices (counts + row-normalised)
# ---------------------------------------------------------------------------
n = len(models)
fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 8))
for j, name in enumerate(models):
    cm = confusion_matrix(y_test, preds[name])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    labels = ["Stayed", "Churned"]

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=axes[0, j])
    axes[0, j].set_title(f"{name}\n(counts)", fontweight="bold")
    axes[0, j].set_xlabel("Predicted"); axes[0, j].set_ylabel("Actual")

    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Oranges", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=axes[1, j])
    axes[1, j].set_title(f"{name}\n(% of each actual class)", fontweight="bold")
    axes[1, j].set_xlabel("Predicted"); axes[1, j].set_ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=300)
plt.show()

print("\nConfusion matrix breakdown (TN, FP, FN, TP):")
for name in models:
    tn, fp, fn, tp = confusion_matrix(y_test, preds[name]).ravel()
    print(f"{name:22s} TN={tn:5d}  FP={fp:5d}  FN={fn:5d}  TP={tp:5d}")

# ---------------------------------------------------------------------------
# 5. Classification report for each model
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("CLASSIFICATION REPORTS")
print("=" * 80)
with open("classification_reports.txt", "w") as f:
    for name in models:
        report = classification_report(
            y_test, preds[name],
            target_names=["Stayed (0)", "Churned (1)"], digits=4)
        print(f"\n--- {name} ---\n{report}")
        f.write(f"--- {name} ---\n{report}\n\n")

# ---------------------------------------------------------------------------
# 6. ROC curves (all models) + Precision-Recall curves
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for name in models:
    fpr, tpr, _ = roc_curve(y_test, scores[name])
    axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", label="Random guess")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate (Recall)")
axes[0].set_title("ROC Curves - All Models", fontweight="bold")
axes[0].legend(loc="lower right")

for name in models:
    p, r, _ = precision_recall_curve(y_test, scores[name])
    axes[1].plot(r, p, lw=2,
                 label=f"{name} (AP = {average_precision_score(y_test, scores[name]):.3f})")
axes[1].axhline(np.mean(y_test), color="k", ls="--", label="Baseline (churn rate)")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curves - All Models\n(better for imbalanced data)",
                  fontweight="bold")
axes[1].legend(loc="upper right")

plt.tight_layout()
plt.savefig("roc_and_pr_curves.png", dpi=300)
plt.show()

# ---------------------------------------------------------------------------
# 7. Best-model summary (computed from the real results)
# ---------------------------------------------------------------------------
best_f1 = results_df.sort_values("F1-Score", ascending=False).iloc[0]
best_rec = results_df.sort_values("Recall", ascending=False).iloc[0]
best_auc = results_df.sort_values("ROC-AUC", ascending=False).iloc[0]

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"Best F1-Score : {best_f1['Model']}  ({best_f1['F1-Score']:.4f})")
print(f"Best Recall   : {best_rec['Model']}  ({best_rec['Recall']:.4f})")
print(f"Best ROC-AUC  : {best_auc['Model']}  ({best_auc['ROC-AUC']:.4f})")
print("\nFiles saved: model_comparison_results.csv, classification_reports.txt,")
print("comparison_all_metrics.png, comparison_individual_metrics.png,")
print("confusion_matrices.png, roc_and_pr_curves.png")
