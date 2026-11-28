"""
churn_utils.py - shared helpers for the Customer Churn Prediction project.

Used by BOTH export_app_artifacts.py (run once after Step 6) and app.py
(the Streamlit dashboard), so the raw-input -> model-feature conversion is
identical during export-time verification and at prediction time.
"""

import re
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Raw input -> model features (replicates your Step 2 preprocessing)
# ---------------------------------------------------------------------------

def engineer_features(df):
    """OPTIONAL HOOK. If you created extra columns in Step 2 (e.g. an
    average-charge ratio), add the same code here. It runs on the RAW columns
    before encoding, both in the export check and in the app."""
    return df


def preprocess_raw(df_raw, cfg, feature_names):
    """Convert raw customer data (as typed in the form) into the exact encoded
    feature matrix the model was trained on.

    cfg keys: raw_feature_cols, numeric_cols, binary_maps, label_encoders, onehot_cols
    """
    df = df_raw[cfg["raw_feature_cols"]].copy()
    df = engineer_features(df)

    for c in cfg.get("numeric_cols", []):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c, mapping in cfg.get("binary_maps", {}).items():
        df[c] = df[c].map(mapping)
    for c, enc in cfg.get("label_encoders", {}).items():
        df[c] = enc.transform(df[c].astype(str))

    onehot = list(cfg.get("onehot_cols", []))
    if onehot:
        df = pd.get_dummies(df, columns=onehot, dtype=int)

    # Missing dummy columns (including a dropped reference category) become 0;
    # extra columns are discarded; the order matches training exactly.
    out = df.reindex(columns=feature_names, fill_value=0).astype(float)
    if out.isna().any().any():
        bad = out.columns[out.isna().any()].tolist()
        raise ValueError(f"Could not encode value(s) for: {bad}")
    return out


def build_schema(df_raw, cfg):
    """Describe each form field (type, options, range, default) from the real data."""
    schema = []
    for c in cfg["raw_feature_cols"]:
        s = df_raw[c]
        if c in cfg.get("numeric_cols", []):
            vals = pd.to_numeric(s, errors="coerce").dropna()
            uniq = set(vals.unique().tolist())
            if uniq <= {0, 1}:
                schema.append({"name": c, "type": "binary01",
                               "default": int(vals.mode().iloc[0])})
            else:
                is_int = bool(np.all(np.isclose(vals, np.round(vals))))
                schema.append({"name": c, "type": "numeric", "is_int": is_int,
                               "min": float(vals.min()), "max": float(vals.max()),
                               "default": float(vals.median())})
        else:
            if c in cfg.get("binary_maps", {}):
                options = [str(k) for k in cfg["binary_maps"][c].keys()]
            elif c in cfg.get("label_encoders", {}):
                options = [str(k) for k in cfg["label_encoders"][c].classes_]
            else:
                options = sorted(s.dropna().astype(str).unique().tolist())
            mode = str(s.dropna().astype(str).mode().iloc[0])
            schema.append({"name": c, "type": "categorical", "options": options,
                           "default": mode if mode in options else options[0]})
    return schema


def pretty(name):
    """'MonthlyCharges' / 'monthly_charges' -> 'Monthly Charges'."""
    name = name.replace("_", " ")
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).strip().title()


# ---------------------------------------------------------------------------
# Model-space helpers, probability and risk
# ---------------------------------------------------------------------------

def to_model_space(pipeline, X_enc, feature_names):
    """Apply the pipeline's scaler (if it has one) so SHAP sees what the classifier sees."""
    X = pd.DataFrame(X_enc, columns=feature_names)
    scaler = pipeline.named_steps.get("scaler")
    if scaler is None:
        return X
    return pd.DataFrame(scaler.transform(X), columns=feature_names, index=X.index)


def effective_cutoffs(threshold_pct, low_max=30.0, high_min=60.0):
    """Keep tiers consistent with the decision threshold: 'Low' is always below
    it and 'High' is always at/above it."""
    return min(low_max, threshold_pct), max(high_min, threshold_pct)


def risk_level(prob_pct, threshold_pct, low_max=30.0, high_min=60.0):
    lo, hi = effective_cutoffs(threshold_pct, low_max, high_min)
    if prob_pct < lo:
        return "Low"
    if prob_pct < hi:
        return "Medium"
    return "High"


# ---------------------------------------------------------------------------
# SHAP (imported lazily so the module loads even if shap is missing)
# ---------------------------------------------------------------------------

TREE_MODELS = {"RandomForestClassifier", "DecisionTreeClassifier",
               "GradientBoostingClassifier", "XGBClassifier", "LGBMClassifier",
               "ExtraTreesClassifier"}


def make_explainer(clf, background_model_space):
    import shap
    name = type(clf).__name__
    if name in TREE_MODELS:
        return shap.TreeExplainer(clf)
    if name == "LogisticRegression":
        return shap.LinearExplainer(clf, background_model_space)
    return shap.KernelExplainer(lambda d: clf.predict_proba(d)[:, 1], background_model_space)


def _positive_class(values):
    if isinstance(values, list):
        return np.asarray(values[1])
    values = np.asarray(values)
    return values[:, :, 1] if values.ndim == 3 else values


def shap_matrix(explainer, Xm):
    """SHAP values (rows x features) for the churn class."""
    kind = type(explainer).__name__
    if kind == "KernelExplainer":
        vals = explainer.shap_values(Xm, nsamples=200)
    elif kind == "TreeExplainer":
        vals = explainer.shap_values(Xm, check_additivity=False)
    else:
        vals = explainer.shap_values(Xm)
    return _positive_class(vals)


def local_contributions(explainer, Xm):
    return pd.Series(shap_matrix(explainer, Xm)[0], index=Xm.columns)


def fallback_contributions(clf, Xm):
    """Used only if SHAP is unavailable: exact contributions for linear models."""
    if hasattr(clf, "coef_"):
        return pd.Series(np.ravel(clf.coef_) * Xm.iloc[0].values, index=Xm.columns)
    return None


# ---------------------------------------------------------------------------
# Retention suggestions (rule-based business heuristics - edit to your columns)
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
     "Offer a free trial of security/backup add-ons to increase product stickiness."),
    (["internetservice", "internet_service", "fiber", "speed", "outage", "network"],
     "Check service quality for this customer and offer a speed upgrade or technical visit."),
    (["payment", "electroniccheck", "electronic_check", "paperless", "billing"],
     "Encourage automatic payments (bank/card) with a small incentive."),
    (["streaming", "movies", "tv"],
     "Offer a bundled entertainment package or a temporary free streaming add-on."),
    (["seniorcitizen", "senior", "age"],
     "Offer a dedicated assistance line and simplified, senior-friendly plans."),
    (["partner", "dependents", "family"],
     "Promote family / multi-line plans with shared discounts."),
    (["usage", "data", "minutes", "logins", "activity", "last_"],
     "Re-engage with personalised usage tips and targeted offers to raise product use."),
]

RISK_ACTIONS = {
    "High":   "URGENT: personal outreach by the retention team within 48 hours with a tailored offer.",
    "Medium": "Proactive engagement: targeted email/SMS campaign and a satisfaction check-in.",
    "Low":    "Maintain the relationship: loyalty rewards, periodic surveys and cross-sell opportunities.",
}


def suggest_for_feature(feature):
    key = feature.lower().replace(" ", "")
    for keywords, text in RETENTION_RULES:
        if any(k in key for k in keywords):
            return text
    return (f"Investigate '{pretty(feature)}' for this customer and tailor a "
            f"personal retention offer around it.")


def build_suggestions(risk, risk_increasing_features):
    """Return (overall action for the risk tier, [(feature, suggestion), ...])."""
    seen, items = set(), []
    for f in risk_increasing_features:
        text = suggest_for_feature(f)
        if text not in seen:
            seen.add(text)
            items.append((f, text))
    return RISK_ACTIONS[risk], items
