"""
Step 7: Novelty Implementation
Customer Churn Prediction Using Classification Models

Features
  1. Churn probability (%) for every customer
  2. Low / Medium / High churn-risk levels
  3. Per-customer explanations with SHAP (main factors driving each prediction)
  4. Rule-based customer-retention suggestions

Requires (from earlier steps): X_train, X_test, y_test  (encoded but UNSCALED
features, same as Step 6) and the file improved_churn_model.joblib from Step 6.
    pip install shap joblib
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap

sns.set_style("whitegrid")
RANDOM_STATE = 42
# Load datasets created in earlier steps
X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv")["Churn"]
# ---------------------------------------------------------------------------
# 0. CONFIGURATION
# ---------------------------------------------------------------------------
MODEL_PATH = "improved_churn_model.joblib"

# Risk tiers on churn probability (%). Edit to match business needs.
LOW_MAX = 30     # probability <  30%        -> Low
HIGH_MIN = 60    # probability >= 60%        -> High ; in between -> Medium

TOP_N_FACTORS = 3          # factors reported per customer
SHAP_SAMPLE_FOR_PLOTS = 500  # rows used for global SHAP plots (speed)
BACKGROUND_SIZE = 100        # background rows for Linear/Kernel explainers

# ---------------------------------------------------------------------------
# 1. Load improved model
# ---------------------------------------------------------------------------
artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
opt_threshold = artifact["threshold"]
print(f"Loaded model : {artifact['model_name']}")
print(f"Strategy     : {artifact['imbalance_strategy']}")
print(f"Opt. threshold (Step 6): {opt_threshold:.4f}")

if not hasattr(pipeline, "predict_proba"):
    raise RuntimeError("This model has no predict_proba; probabilities in % need it.")

clf = pipeline.named_steps["clf"]
prep = pipeline.named_steps.get("prep")

if prep is not None:
    feature_names = list(prep.get_feature_names_out())
else:
    feature_names = list(X_train.columns)


def to_model_space(X):
    """Apply the same preprocessing used by the trained model."""
    X = pd.DataFrame(X, columns=X_train.columns)

    if prep is None:
        return X

    transformed = prep.transform(X)

    return pd.DataFrame(
        transformed,
        columns=feature_names,
        index=X.index
    )

# ---------------------------------------------------------------------------
# 2. Feature 1 + 2: churn probability (%) and risk level
# ---------------------------------------------------------------------------
def risk_level(prob_pct):
    return np.select([prob_pct < LOW_MAX, prob_pct < HIGH_MIN],
                     ["Low", "Medium"], default="High")


def predict_customers(X):
    """Return probability %, risk level and threshold-based churn flag."""
    proba = pipeline.predict_proba(X)[:, 1]
    pct = proba * 100
    return pd.DataFrame({
        "Churn_Probability_%": np.round(pct, 2),
        "Risk_Level": risk_level(pct),
        "Predicted_Churn": (proba >= opt_threshold).astype(int),
    }, index=X.index)


pred_df = predict_customers(X_test)

print("\n" + "=" * 70)
print("CHURN PROBABILITY AND RISK LEVELS (test set)")
print("=" * 70)
print(pred_df.head(10).to_string())

# Validate the tiers against what REALLY happened
tier_check = (pred_df.assign(Actual_Churn=np.asarray(y_test))
              .groupby("Risk_Level")
              .agg(Customers=("Actual_Churn", "size"),
                   Actual_Churners=("Actual_Churn", "sum"),
                   Actual_Churn_Rate=("Actual_Churn", "mean"),
                   Avg_Predicted_Prob=("Churn_Probability_%", "mean"))
              .reindex(["Low", "Medium", "High"]))
tier_check["Actual_Churn_Rate"] = (tier_check["Actual_Churn_Rate"] * 100).round(2)
tier_check["Avg_Predicted_Prob"] = tier_check["Avg_Predicted_Prob"].round(2)
print("\nRisk-tier validation (actual churn rate should rise Low -> High):")
print(tier_check.to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
order = ["Low", "Medium", "High"]
colors = {"Low": "#4CAF50", "Medium": "#FFC107", "High": "#F44336"}
counts = pred_df["Risk_Level"].value_counts().reindex(order).fillna(0)
axes[0].bar(order, counts.values, color=[colors[o] for o in order])
for i, v in enumerate(counts.values):
    axes[0].text(i, v, int(v), ha="center", va="bottom", fontweight="bold")
axes[0].set_title("Customers per Risk Level", fontweight="bold")
axes[0].set_ylabel("Customers")

axes[1].bar(order, tier_check["Actual_Churn_Rate"].values,
            color=[colors[o] for o in order])
for i, v in enumerate(tier_check["Actual_Churn_Rate"].values):
    axes[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold")
axes[1].set_title("Actual Churn Rate per Risk Level", fontweight="bold")
axes[1].set_ylabel("Actual churn rate (%)")
plt.tight_layout()
plt.savefig("risk_level_distribution.png", dpi=300)
plt.show()

# ---------------------------------------------------------------------------
# 3. Feature 3: SHAP explanations
# ---------------------------------------------------------------------------
X_train_m = to_model_space(X_train)
X_test_m = to_model_space(X_test)
background = shap.sample(X_train_m, min(BACKGROUND_SIZE, len(X_train_m)),
                         random_state=RANDOM_STATE)

clf_type = type(clf).__name__
TREE_MODELS = {"RandomForestClassifier", "DecisionTreeClassifier",
               "GradientBoostingClassifier", "XGBClassifier", "LGBMClassifier",
               "ExtraTreesClassifier"}
if clf_type in TREE_MODELS:
    explainer = shap.TreeExplainer(clf)
elif clf_type == "LogisticRegression":
    explainer = shap.LinearExplainer(clf, background)
else:  # SVC, KNN, ...: model-agnostic (slower)
    explainer = shap.KernelExplainer(lambda d: clf.predict_proba(d)[:, 1], background)
print(f"\nSHAP explainer: {type(explainer).__name__} for {clf_type}")


def _positive_class(values):
    """Normalise SHAP output to a 2-D array (rows x features) for the churn class."""
    if isinstance(values, list):
        return np.asarray(values[1])
    values = np.asarray(values)
    return values[:, :, 1] if values.ndim == 3 else values


def _base_value():
    ev = np.atleast_1d(explainer.expected_value)
    return float(ev[1] if len(ev) > 1 else ev[0])


def compute_shap(Xm):
    if type(explainer).__name__ == "KernelExplainer":
        return _positive_class(explainer.shap_values(Xm, nsamples=200))
    return _positive_class(explainer.shap_values(Xm))


# Global importance on a sample of the test set
n_plot = min(SHAP_SAMPLE_FOR_PLOTS, len(X_test_m))
X_plot_m = X_test_m.sample(n_plot, random_state=RANDOM_STATE)
shap_plot = compute_shap(X_plot_m)
X_plot_raw = X_test.loc[X_plot_m.index]

plt.figure()
shap.summary_plot(shap_plot, X_plot_m, plot_type="bar", show=False)
plt.title("Global Feature Importance (mean |SHAP|)", fontweight="bold")
plt.tight_layout()
plt.savefig("shap_global_importance.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure()
shap.summary_plot(shap_plot, X_plot_m, show=False)
plt.title("SHAP Summary: how each feature pushes churn risk", fontweight="bold")
plt.tight_layout()
plt.savefig("shap_summary_beeswarm.png", dpi=300, bbox_inches="tight")
plt.show()

global_imp = (pd.Series(np.abs(shap_plot).mean(axis=0), index=feature_names)
              .sort_values(ascending=False))
print("\nTop 10 global churn drivers (mean |SHAP|):")
print(global_imp.head(10).round(4).to_string())

# ---------------------------------------------------------------------------
# 4. Feature 4: retention suggestions
#    Rule-based business heuristics keyed on feature-name keywords.
#    They are NOT learned from data - edit the keywords to match YOUR columns.
# ---------------------------------------------------------------------------
RETENTION_RULES = [
    (["contract"],
     "Offer a discount or perk for moving to a 1- or 2-year contract."),
    (["tenure", "months", "age_of_account"],
     "Run an onboarding / early-life programme: welcome calls, usage tips, loyalty rewards."),
    (["monthlycharges", "monthly_charges", "charges", "price", "bill", "fee"],
     "Review the plan: propose a cheaper or better-value bundle, or a limited-time bill credit."),
    (["techsupport", "tech_support", "support", "complaint", "ticket", "call"],
     "Provide proactive, priority technical support and follow up on open issues."),
    (["onlinesecurity", "online_security", "backup", "protection"],
     "Offer free trial of security/backup add-ons to increase product stickiness."),
    (["internetservice", "internet_service", "fiber", "speed", "outage", "network"],
     "Check service quality for this customer and offer a speed upgrade or technical visit."),
    (["payment", "electroniccheck", "electronic_check", "paperless", "billing"],
     "Encourage automatic payments (bank/card) with a small incentive."),
    (["streaming", "movies", "tv"],
     "Offer a bundled entertainment package or temporary free streaming add-on."),
    (["seniorcitizen", "senior", "age"],
     "Offer a dedicated assistance line and simplified senior-friendly plans."),
    (["partner", "dependents", "family"],
     "Promote family / multi-line plans with shared discounts."),
    (["usage", "data", "minutes", "logins", "activity", "last_"],
     "Re-engage with personalised usage tips and targeted offers to raise product use."),
]

RISK_ACTIONS = {
    "High":   "URGENT: personal outreach by the retention team within 48 hours with a tailored offer.",
    "Medium": "Proactive engagement: targeted email/SMS campaign and a satisfaction check-in.",
    "Low":    "Maintain the relationship: loyalty rewards, periodic surveys, cross-sell opportunities.",
}


def suggest_for_feature(feature):
    key = feature.lower().replace(" ", "")
    for keywords, text in RETENTION_RULES:
        if any(k in key for k in keywords):
            return text
    return (f"Investigate '{feature}' for this customer and tailor a personal "
            f"retention offer around it.")


# ---------------------------------------------------------------------------
# 5. Combined report builder
# ---------------------------------------------------------------------------
def build_report(X, top_n=TOP_N_FACTORS):
    """Probability %, risk tier, top SHAP factors and suggestions for each row of X."""
    preds = predict_customers(X)
    Xm = to_model_space(X)
    sv = compute_shap(Xm)

    rows = []
    for i, idx in enumerate(X.index):
        order_ = np.argsort(-np.abs(sv[i]))[:top_n]
        factors, increase_risk = [], []
        for j in order_:
            f, val, s = feature_names[j], Xm.iloc[i, j], sv[i, j]
            direction = "increases" if s > 0 else "decreases"
            factors.append(f"{f}={val:.4g} ({direction} risk, SHAP {s:+.3f})")
            if s > 0:
                increase_risk.append(f)

        suggestions = [RISK_ACTIONS[preds.loc[idx, "Risk_Level"]]]
        for f in increase_risk:
            s_text = suggest_for_feature(f)
            if s_text not in suggestions:
                suggestions.append(s_text)

        rows.append({
            "Customer": idx,
            "Churn_Probability_%": preds.loc[idx, "Churn_Probability_%"],
            "Risk_Level": preds.loc[idx, "Risk_Level"],
            "Predicted_Churn": preds.loc[idx, "Predicted_Churn"],
            "Top_Factors": " | ".join(factors),
            "Retention_Suggestions": " || ".join(suggestions),
        })
    return pd.DataFrame(rows).set_index("Customer")


def analyze_customer(X_row, show_waterfall=True):
    """Pretty-print the full analysis for one customer (a 1-row DataFrame)."""
    rep = build_report(X_row).iloc[0]
    print("\n" + "=" * 70)
    print(f"CUSTOMER {X_row.index[0]}")
    print("=" * 70)
    print(f"Churn probability : {rep['Churn_Probability_%']:.2f}%")
    print(f"Risk level        : {rep['Risk_Level']}")
    print("Main factors      :")
    for f in rep["Top_Factors"].split(" | "):
        print(f"   - {f}")
    print("Retention actions :")
    for s in rep["Retention_Suggestions"].split(" || "):
        print(f"   * {s}")

    if show_waterfall:
        Xm = to_model_space(X_row)
        sv = compute_shap(Xm)[0]
        expl = shap.Explanation(values=sv, base_values=_base_value(),
                                data=Xm.iloc[0].values, feature_names=feature_names)
        plt.figure()
        shap.plots.waterfall(expl, max_display=10, show=False)
        plt.title(f"SHAP explanation - customer {X_row.index[0]}", fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"shap_waterfall_customer_{X_row.index[0]}.png",
                    dpi=300, bbox_inches="tight")
        plt.show()


# ---------------------------------------------------------------------------
# 6. Run on your real test data
# ---------------------------------------------------------------------------
print("\nBuilding full churn-risk report for the test set ...")
report = build_report(X_test)
report.insert(3, "Actual_Churn", np.asarray(y_test))
report.to_csv("churn_risk_report.csv")
print(f"Saved: churn_risk_report.csv ({len(report)} customers)")

# Highest-risk customers
top_risk = report.sort_values("Churn_Probability_%", ascending=False).head(10)
print("\nTop 10 highest-risk customers:")
print(top_risk[["Churn_Probability_%", "Risk_Level", "Actual_Churn",
                "Top_Factors"]].to_string())

# Detailed view: one High, one Medium and one Low customer (if they exist)
for level in ["High", "Medium", "Low"]:
    subset = report[report["Risk_Level"] == level]
    if len(subset):
        analyze_customer(X_test.loc[[subset.index[0]]])

# ---------------------------------------------------------------------------
# 7. Score brand-new customers (same columns as X_train)
# ---------------------------------------------------------------------------
# new_customers = pd.DataFrame([{...}], columns=feature_names)   # encoded like X_train
# print(build_report(new_customers).T)
