"""
Step 6: Model Improvement and Optimization
Customer Churn Prediction Using Classification Models

Requires (from Steps 4-5): X_train, X_test, y_train, y_test, models, results_df
    pip install imbalanced-learn joblib

Leakage rules followed:
  * Scaling and SMOTE live INSIDE the CV pipeline (fit on training folds only).
  * Hyperparameters AND the threshold are chosen with training data only
    (cross-validation / out-of-fold predictions).
  * The test set is used once, at the very end, for the final comparison.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, precision_recall_curve, classification_report,
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE


sns.set_style("whitegrid")
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 0. LOAD DATA, MODELS AND RESULTS
# ---------------------------------------------------------------------------
X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv")["Churn"]
y_test = pd.read_csv("y_test.csv")["Churn"]

models = joblib.load("trained_models.joblib")
results_df = pd.read_csv("model_comparison_results.csv")

if "Model" not in results_df.columns:
    results_df = results_df.rename(
        columns={results_df.columns[0]: "Model"}
    )

if "F1-Score" in results_df.columns:
    results_df = results_df.sort_values(
        ["F1-Score", "Recall"], ascending=False
    )
elif "F1" in results_df.columns:
    results_df = results_df.sort_values(
        ["F1", "Recall"], ascending=False
    )
else:
    raise ValueError("F1-Score column not found in results CSV")

print("Training data:", X_train.shape)
print("Test data:", X_test.shape)
print("Available models:", list(models.keys()))

# ---------------------------------------------------------------------------
# 1. SELECT THE BEST MODEL
# ---------------------------------------------------------------------------
BEST_MODEL_NAME = None
MIN_RECALL = None
SCORING = "f1"

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

best_name = BEST_MODEL_NAME or results_df.iloc[0]["Model"]
baseline_model = models[best_name]
base_estimator = clone(baseline_model)

# Extract the classifier and preprocessing from Step 4 pipelines
if hasattr(base_estimator, "named_steps"):
    prep_transformer = base_estimator.named_steps.get("prep")
    classifier = clone(base_estimator.named_steps["model"])
else:
    prep_transformer = None
    classifier = clone(base_estimator)

est_type = type(classifier).__name__

print(f"\nSelected model: {best_name}")
print(f"Classifier type: {est_type}")

# ---------------------------------------------------------------------------
# 2. Hyperparameter grids (edit freely)
# ---------------------------------------------------------------------------
PARAM_GRIDS = {
    "LogisticRegression": {"clf__C": [0.01, 0.1, 1, 10, 100],
                           "clf__penalty": ["l2"], "clf__solver": ["lbfgs"],
                           "clf__max_iter": [2000]},
    "DecisionTreeClassifier": {"clf__max_depth": [3, 5, 7, 10, None],
                               "clf__min_samples_split": [2, 10, 20],
                               "clf__min_samples_leaf": [1, 5, 10],
                               "clf__criterion": ["gini", "entropy"]},
    "RandomForestClassifier": {"clf__n_estimators": [200, 400],
                               "clf__max_depth": [8, 12, None],
                               "clf__min_samples_split": [2, 10],
                               "clf__min_samples_leaf": [1, 4],
                               "clf__max_features": ["sqrt", "log2"]},
    "GradientBoostingClassifier": {"clf__n_estimators": [100, 200, 300],
                                   "clf__learning_rate": [0.03, 0.1],
                                   "clf__max_depth": [2, 3, 4],
                                   "clf__subsample": [0.8, 1.0]},
    "SVC": {"clf__C": [0.1, 1, 10], "clf__kernel": ["rbf", "linear"],
            "clf__gamma": ["scale", "auto"]},
    "KNeighborsClassifier": {"clf__n_neighbors": [3, 5, 7, 11, 15],
                             "clf__weights": ["uniform", "distance"],
                             "clf__p": [1, 2]},
    "XGBClassifier": {"clf__n_estimators": [200, 400],
                      "clf__max_depth": [3, 5],
                      "clf__learning_rate": [0.03, 0.1],
                      "clf__subsample": [0.8, 1.0]},
}
if est_type not in PARAM_GRIDS:
    raise ValueError(f"Add a parameter grid for {est_type} in PARAM_GRIDS.")
param_grid = PARAM_GRIDS[est_type]

# ---------------------------------------------------------------------------
# 3. Imbalance strategies compared inside CV
#    A) cost-sensitive learning (class_weight / scale_pos_weight)
#    B) SMOTE oversampling (training folds only)
# ---------------------------------------------------------------------------
neg, pos = np.bincount(np.asarray(y_train).astype(int))
print(f"Training class counts -> stayed: {neg}, churned: {pos} "
      f"(churn rate {pos / (neg + pos):.1%})")

def build_pipeline(strategy):
    model = clone(classifier)
    steps = []

    # Apply the same preprocessing used in Step 4
    if prep_transformer is not None:
        steps.append(("prep", clone(prep_transformer)))

    if strategy == "smote":
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))

    else:
        if "class_weight" in model.get_params(deep=False):
            model.set_params(class_weight="balanced")
        else:
            return None

    if est_type == "SVC":
        model.set_params(probability=True, random_state=RANDOM_STATE)

    steps.append(("clf", model))

    return ImbPipeline(steps)

searches = {}
for strategy in ["class_weight", "smote"]:
    pipe = build_pipeline(strategy)
    if pipe is None:
        print(f"[{strategy}] not supported by {est_type}, skipped.")
        continue
    gs = GridSearchCV(pipe, param_grid, scoring=SCORING, cv=cv,
                  n_jobs=2, refit=True, verbose=1)
    gs.fit(X_train, y_train)                    # TRAIN data only
    searches[strategy] = gs
    print(f"[{strategy}] best CV {SCORING}: {gs.best_score_:.4f} | {gs.best_params_}")

best_strategy = max(searches, key=lambda s: searches[s].best_score_)
best_search = searches[best_strategy]
tuned_model = best_search.best_estimator_       # refit on full training set
print(f"\nChosen imbalance strategy: {best_strategy}")
print(f"Best parameters: {best_search.best_params_}")

cv_summary = pd.DataFrame({
    "Strategy": list(searches),
    f"Best CV {SCORING}": [s.best_score_ for s in searches.values()],
})
print(cv_summary.round(4).to_string(index=False))


# ---------------------------------------------------------------------------
# 4. Threshold optimisation (out-of-fold predictions on TRAINING data)
# ---------------------------------------------------------------------------
def get_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


method = "predict_proba" if hasattr(tuned_model, "predict_proba") else "decision_function"
oof = cross_val_predict(clone(tuned_model), X_train, y_train, cv=cv, method=method, n_jobs=2)
oof_scores = oof[:, 1] if oof.ndim == 2 else oof

prec, rec, thr = precision_recall_curve(y_train, oof_scores)
prec, rec = prec[:-1], rec[:-1]
f1_curve = 2 * prec * rec / (prec + rec + 1e-12)

valid = np.ones_like(f1_curve, dtype=bool)
if MIN_RECALL is not None:
    valid = rec >= MIN_RECALL
    if not valid.any():
        print(f"No threshold reaches recall >= {MIN_RECALL}; falling back to max F1.")
        valid = np.ones_like(f1_curve, dtype=bool)

idx = np.argmax(np.where(valid, f1_curve, -1))
best_threshold = float(thr[idx])
print(f"\nOptimal threshold (from CV on training data): {best_threshold:.4f}")
print(f"  OOF precision={prec[idx]:.3f}  recall={rec[idx]:.3f}  F1={f1_curve[idx]:.3f}")

plt.figure(figsize=(9, 5))
plt.plot(thr, prec, label="Precision")
plt.plot(thr, rec, label="Recall")
plt.plot(thr, f1_curve, label="F1-Score", lw=2.5)
plt.axvline(best_threshold, color="k", ls="--", label=f"Chosen = {best_threshold:.3f}")
plt.xlabel("Decision threshold")
plt.ylabel("Score")
plt.title("Threshold Optimisation (out-of-fold, training data)", fontweight="bold")
plt.legend()
plt.tight_layout()
plt.savefig("threshold_optimization.png", dpi=300)
plt.show()

# ---------------------------------------------------------------------------
# 5. Final evaluation on the untouched TEST set (first and only use)
# ---------------------------------------------------------------------------
def evaluate(label, y_true, y_score, y_pred):
    return {
        "Model": label,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_score),
    }

# Baseline = original Step 4 model at default threshold
X_test_base = X_test
base_score = get_scores(baseline_model, X_test_base)
base_pred = baseline_model.predict(X_test_base)

# Tuned model, default threshold (isolates the effect of tuning + imbalance handling)
tuned_score = get_scores(tuned_model, X_test)
default_cut = 0.5 if method == "predict_proba" else 0.0
tuned_pred_default = (tuned_score >= default_cut).astype(int)

# Tuned model + optimised threshold
tuned_pred_opt = (tuned_score >= best_threshold).astype(int)

comparison = pd.DataFrame([
    evaluate("Original (before)", y_test, base_score, base_pred),
    evaluate(f"Tuned + {best_strategy} (thr={default_cut})", y_test, tuned_score, tuned_pred_default),
    evaluate(f"Tuned + {best_strategy} + opt. threshold ({best_threshold:.3f})",
             y_test, tuned_score, tuned_pred_opt),
]).set_index("Model")

print("\n" + "=" * 90)
print(f"BEFORE vs AFTER IMPROVEMENT - {best_name} (test set)")
print("=" * 90)
print(comparison.round(4).to_string())

delta = comparison.iloc[-1] - comparison.iloc[0]
print("\nChange (final improved - original):")
print(delta.round(4).to_string())
comparison.to_csv("before_after_comparison.csv")

# ---------------------------------------------------------------------------
# 6. Visualisations
# ---------------------------------------------------------------------------
metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
comparison[metrics].T.plot(kind="bar", figsize=(12, 6), colormap="viridis", rot=0)
plt.title(f"{best_name}: Before vs After Improvement", fontweight="bold")
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig("before_after_metrics.png", dpi=300)
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (title, pred) in zip(axes, [("Original", base_pred),
                                    ("Tuned (default thr.)", tuned_pred_default),
                                    ("Tuned + optimised thr.", tuned_pred_opt)]):
    sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues",
                cbar=False, xticklabels=["Stayed", "Churned"],
                yticklabels=["Stayed", "Churned"], ax=ax)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("before_after_confusion_matrices.png", dpi=300)
plt.show()

plt.figure(figsize=(7, 6))
for label, sc in [("Original", base_score), ("Improved", tuned_score)]:
    fpr, tpr, _ = roc_curve(y_test, sc)
    plt.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {roc_auc_score(y_test, sc):.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve: Before vs After", fontweight="bold")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("before_after_roc.png", dpi=300)
plt.show()

print("\nClassification report - improved model + optimised threshold:")
print(classification_report(y_test, tuned_pred_opt,
                            target_names=["Stayed (0)", "Churned (1)"], digits=4))

# ---------------------------------------------------------------------------
# 7. Save the improved model (pipeline + threshold + metadata)
# ---------------------------------------------------------------------------
artifact = {
    "pipeline": tuned_model,
    "threshold": best_threshold,
    "score_method": method,
    "model_name": best_name,
    "imbalance_strategy": best_strategy,
    "best_params": best_search.best_params_,
    "feature_names": list(getattr(X_train, "columns", [])),
    "test_metrics": comparison.iloc[-1].to_dict(),
}
joblib.dump(artifact, "improved_churn_model.joblib")
print("\nSaved: improved_churn_model.joblib")
print("Also saved: before_after_comparison.csv, threshold_optimization.png,")
print("before_after_metrics.png, before_after_confusion_matrices.png, before_after_roc.png")

# --- How to use the saved model later -------------------------------------
# art = joblib.load("improved_churn_model.joblib")
# s = art["pipeline"].predict_proba(new_df)[:, 1]   # or decision_function
# churn_flag = (s >= art["threshold"]).astype(int)
