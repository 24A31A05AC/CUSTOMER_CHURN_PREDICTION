"""
engine.py - dataset-agnostic churn engine (no Streamlit code in here).

Give it ANY customer CSV that has a churn/target column and it will:
  clean + encode the data inside an sklearn Pipeline (so preprocessing is saved
  with the model), train 5 classifiers, compare them, tune the best one with
  GridSearchCV, optimise the decision threshold, explain predictions with SHAP
  and score new customers.

Leakage rules: all fitting (imputing, scaling, encoding, tuning, threshold) is
done on the training split only; the test split is used only for evaluation.
"""

import warnings

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

import churn_utils as cu

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

RANDOM_STATE = 42
POSITIVE_WORDS = {"yes", "y", "true", "1", "churn", "churned", "left", "exited",
                  "attrited", "attrited customer", "cancelled", "canceled"}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class BalancedGradientBoosting(GradientBoostingClassifier):
    """GradientBoosting that applies balanced sample weights (it has no class_weight)."""

    def fit(self, X, y, sample_weight=None):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight)


def model_zoo():
    return {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced",
                                                random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                n_jobs=-1, random_state=RANDOM_STATE),
        "Gradient Boosting": BalancedGradientBoosting(random_state=RANDOM_STATE),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
    }


PARAM_GRIDS = {
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10, 100]},
    "Decision Tree": {"clf__max_depth": [3, 5, 7, 10],
                      "clf__min_samples_leaf": [1, 5, 10, 20]},
    "Random Forest": {"clf__n_estimators": [200, 400],
                      "clf__max_depth": [8, 12, None],
                      "clf__min_samples_leaf": [1, 4]},
    "Gradient Boosting": {"clf__n_estimators": [100, 200],
                          "clf__learning_rate": [0.05, 0.1],
                          "clf__max_depth": [2, 3, 4]},
    "SVM": {"clf__C": [0.5, 1, 5], "clf__gamma": ["scale", "auto"]},
}

TREE_TYPES = (DecisionTreeClassifier, RandomForestClassifier, GradientBoostingClassifier)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def guess_target(df):
    for c in df.columns:
        if any(k in c.lower() for k in ["churn", "exited", "attrition", "left", "cancel"]):
            return c
    return df.columns[-1]


def guess_id_columns(df, target=None):
    ids = []
    for c in df.columns:
        if c == target:
            continue
        name = c.lower()
        if (name in {"id", "customerid", "customer_id", "userid", "user_id", "rownumber",
                     "clientnum", "unnamed: 0"} or name.endswith("_id")
                or (df[c].nunique(dropna=True) == len(df) and not pd.api.types.is_float_dtype(df[c]))):
            ids.append(c)
    return ids


def guess_positive_value(series):
    vals = series.dropna().unique().tolist()
    for v in vals:
        if str(v).strip().lower() in POSITIVE_WORDS:
            return v
    return series.value_counts().idxmin()  # churners are normally the minority


def prepare_data(df, target, positive_value, id_cols=()):
    """Return X (clean features), y (0/1) and an info dict describing what was done."""
    d = df.drop(columns=[c for c in id_cols if c in df.columns]).copy()
    d = d.dropna(subset=[target])
    y = (d[target].astype(str) == str(positive_value)).astype(int)
    if y.nunique() < 2:
        raise ValueError("Target has only one class after encoding - check the churn value you selected.")
    X = d.drop(columns=[target])

    dropped = {}
    for c in list(X.columns):
        s = X[c]
        if s.isna().all():
            dropped[c] = "all values missing"; X = X.drop(columns=c); continue
        if s.nunique(dropna=True) <= 1:
            dropped[c] = "constant column"; X = X.drop(columns=c); continue
        if not pd.api.types.is_numeric_dtype(s):
            txt = s.astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
            conv = pd.to_numeric(txt, errors="coerce")
            if txt.notna().sum() and conv.notna().sum() >= 0.95 * txt.notna().sum():
                X[c] = conv                      # e.g. TotalCharges stored as text
            elif s.nunique(dropna=True) > 50:
                dropped[c] = "too many unique text values (likely a free-text/ID field)"
                X = X.drop(columns=c)
            else:
                X[c] = txt.astype(object)         # keep NaN for the imputer

    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    for c in num_cols:
        X[c] = X[c].astype(float)
    if not num_cols and not cat_cols:
        raise ValueError("No usable feature columns left.")
    info = {"num_cols": num_cols, "cat_cols": cat_cols, "dropped": dropped,
            "n_rows": int(len(X)), "churn_rate": float(y.mean()),
            "target": target, "positive_value": positive_value}
    return X, y, info


def build_schema(X, info):
    """Form-field description for every feature, derived from the real data."""
    schema = []
    for c in X.columns:
        s = X[c]
        if c in info["num_cols"]:
            vals = s.dropna()
            if set(vals.unique().tolist()) <= {0.0, 1.0}:
                schema.append({"name": c, "type": "binary01",
                               "default": int(vals.mode().iloc[0])})
            else:
                schema.append({"name": c, "type": "numeric",
                               "is_int": bool(np.all(np.isclose(vals, np.round(vals)))),
                               "min": float(vals.min()), "max": float(vals.max()),
                               "default": float(vals.median())})
        else:
            opts = sorted(s.dropna().astype(str).unique().tolist())
            schema.append({"name": c, "type": "categorical", "options": opts,
                           "default": str(s.dropna().astype(str).mode().iloc[0])})
    return schema


def align_columns(df, info):
    """Make any incoming dataframe match the training columns/dtypes."""
    X = pd.DataFrame(index=df.index)
    for c in info["num_cols"]:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float) if c in df else np.nan
    for c in info["cat_cols"]:
        if c in df:
            s = df[c].astype(str).str.strip()
            X[c] = s.where(df[c].notna(), np.nan).astype(object)
        else:
            X[c] = np.nan
    return X[info["num_cols"] + info["cat_cols"]]


# ---------------------------------------------------------------------------
# Pipeline, metrics, thresholds
# ---------------------------------------------------------------------------
def build_pipeline(model, info):
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    transformers = []
    if info["num_cols"]:
        transformers.append(("num", num, info["num_cols"]))
    if info["cat_cols"]:
        transformers.append(("cat", cat, info["cat_cols"]))
    prep = ColumnTransformer(transformers, sparse_threshold=0)
    return Pipeline([("prep", prep), ("clf", model)])


def metrics_row(label, y_true, score, pred):
    return {"Model": label,
            "Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred, zero_division=0),
            "F1-Score": f1_score(y_true, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_true, score),
            "PR-AUC": average_precision_score(y_true, score)}


def best_threshold(y_true, scores, min_recall=None):
    prec, rec, thr = precision_recall_curve(y_true, scores)
    prec, rec = prec[:-1], rec[:-1]
    if len(thr) == 0:
        return 0.5
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    ok = np.ones_like(f1, dtype=bool) if min_recall is None else rec >= min_recall
    if not ok.any():
        ok = np.ones_like(f1, dtype=bool)
    return float(thr[np.argmax(np.where(ok, f1, -1))])


def _curves(y_true, score, pred, label, store):
    fpr, tpr, _ = roc_curve(y_true, score)
    store["roc"][label] = {"fpr": fpr, "tpr": tpr, "auc": float(roc_auc_score(y_true, score))}
    store["confusion"][label] = confusion_matrix(y_true, pred, labels=[0, 1])
    store["reports"][label] = pd.DataFrame(classification_report(
        y_true, pred, labels=[0, 1], target_names=["Stayed (0)", "Churned (1)"],
        output_dict=True, zero_division=0)).T


# ---------------------------------------------------------------------------
# Explainability (SHAP, grouped back to the ORIGINAL columns)
# ---------------------------------------------------------------------------
def _positive_class(values):
    if isinstance(values, list):
        return np.asarray(values[1])
    values = np.asarray(values)
    return values[:, :, 1] if values.ndim == 3 else values


class ChurnExplainer:
    def __init__(self, pipeline, background_raw, info):
        self.info = info
        self.prep = pipeline.named_steps["prep"]
        self.clf = pipeline.named_steps["clf"]
        names = list(self.prep.get_feature_names_out())
        self.origin = [self._origin(n) for n in names]
        bg = self.prep.transform(background_raw)
        self.kind, self.explainer = None, None
        try:
            import shap
            if isinstance(self.clf, TREE_TYPES):
                self.explainer, self.kind = shap.TreeExplainer(self.clf), "tree"
            elif isinstance(self.clf, LogisticRegression):
                self.explainer, self.kind = shap.LinearExplainer(self.clf, bg), "linear"
            else:
                self.explainer, self.kind = shap.KernelExplainer(
                    lambda d: self.clf.predict_proba(d)[:, 1], bg[:50]), "kernel"
        except Exception:
            self.explainer, self.kind = None, None
        self.available = self.explainer is not None or hasattr(self.clf, "coef_")

    def _origin(self, name):
        part = name.split("__", 1)[1]
        if name.startswith("num__"):
            return part
        best = None
        for c in self.info["cat_cols"]:
            if part.startswith(c + "_") and (best is None or len(c) > len(best)):
                best = c
        return best or part

    def contributions(self, X_raw):
        """DataFrame (rows x ORIGINAL columns) of SHAP values for the churn class."""
        Xt = self.prep.transform(X_raw)
        if self.explainer is not None:
            if self.kind == "kernel":
                sv = self.explainer.shap_values(Xt, nsamples=150)
            elif self.kind == "tree":
                sv = self.explainer.shap_values(Xt, check_additivity=False)
            else:
                sv = self.explainer.shap_values(Xt)
            sv = _positive_class(sv)
        elif hasattr(self.clf, "coef_"):
            sv = Xt * np.ravel(self.clf.coef_)
        else:
            return None
        grouped = pd.DataFrame(sv, columns=self.origin).T.groupby(level=0).sum().T
        grouped.index = X_raw.index
        return grouped

    def global_importance(self, X_raw):
        c = self.contributions(X_raw)
        return None if c is None else c.abs().mean().sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Segment analysis (all numbers are computed from the uploaded data)
# ---------------------------------------------------------------------------
def _fmt(v):
    try:
        f = float(v)
        return str(int(f)) if f.is_integer() else f"{f:.4g}"
    except (TypeError, ValueError):
        return str(v)


def feature_segments(X, y, info, col, min_n=25, n_bins=4):
    """Churn rate per segment of one feature (categories, or quantile bins for numbers)."""
    s, overall = X[col], float(y.mean() * 100)
    cols = ["Feature", "Segment", "Customers", "Churned", "Churn rate (%)",
            "Above overall (pp)", "kind", "value", "edge_lo", "edge_hi"]
    rows = []
    if col in info["num_cols"] and s.nunique(dropna=True) > 8:
        try:
            cats = pd.qcut(s, q=n_bins, duplicates="drop")
        except ValueError:
            return pd.DataFrame(columns=cols)
        d = pd.DataFrame({"seg": cats, "y": y, "v": s})
        for k, (iv, g) in enumerate(d.groupby("seg", observed=True)):
            lo = -np.inf if k == 0 else float(iv.left)
            n_groups = d["seg"].nunique()
            hi = np.inf if k == n_groups - 1 else float(iv.right)
            rows.append((col, f"{_fmt(g['v'].min())} to {_fmt(g['v'].max())}", len(g),
                         int(g["y"].sum()), g["y"].mean() * 100, "num", None, lo, hi))
    elif col in info["num_cols"]:
        d = pd.DataFrame({"seg": s, "y": y}).dropna()
        for v, g in d.groupby("seg"):
            rows.append((col, _fmt(v), len(g), int(g["y"].sum()), g["y"].mean() * 100,
                         "discrete", float(v), float(v), float(v)))
    else:
        d = pd.DataFrame({"seg": s.fillna("(missing)").astype(str), "y": y})
        for v, g in d.groupby("seg"):
            rows.append((col, v, len(g), int(g["y"].sum()), g["y"].mean() * 100,
                         "cat", v, np.nan, np.nan))
    out = pd.DataFrame(rows, columns=["Feature", "Segment", "Customers", "Churned",
                                      "Churn rate (%)", "kind", "value", "edge_lo", "edge_hi"])
    out["Above overall (pp)"] = out["Churn rate (%)"] - overall
    out = out[out["Customers"] >= min_n]
    return out[cols].reset_index(drop=True)


def segment_analysis(X, y, info, min_n=25):
    parts = [feature_segments(X, y, info, c, min_n) for c in X.columns]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def rank_drivers(seg_df):
    """Features ranked by the spread of churn rate across their segments."""
    if seg_df.empty:
        return pd.DataFrame(columns=["Feature", "Spread (pp)", "Highest-churn segment"])
    rows = []
    for f, g in seg_df.groupby("Feature"):
        if len(g) < 2:
            continue
        top = g.loc[g["Churn rate (%)"].idxmax()]
        rows.append({"Feature": f, "Spread (pp)": g["Churn rate (%)"].max() - g["Churn rate (%)"].min(),
                     "Highest-churn segment": f"{top['Segment']} ({top['Churn rate (%)']:.1f}%)"})
    return pd.DataFrame(rows).sort_values("Spread (pp)", ascending=False).reset_index(drop=True)


def customer_segments(seg_df, values, min_gap=3.0, top=3):
    """Above-average-churn segments that a given customer belongs to."""
    hits = []
    for _, r in seg_df.iterrows():
        v = values.get(r["Feature"])
        if v is None:
            continue
        if r["kind"] == "cat":
            ok = str(v) == r["value"]
        else:
            try:
                f = float(v)
                ok = (f == r["edge_lo"]) if r["kind"] == "discrete" else (r["edge_lo"] < f <= r["edge_hi"])
            except (TypeError, ValueError):
                ok = False
        if ok and r["Above overall (pp)"] >= min_gap:
            hits.append(r)
    if not hits:
        return pd.DataFrame()
    return pd.DataFrame(hits).sort_values("Churn rate (%)", ascending=False).head(top)


# ---------------------------------------------------------------------------
# Full project run
# ---------------------------------------------------------------------------
def train_project(df, target, positive_value, id_cols=(), selected_models=None,
                  test_size=0.2, tune=True, min_recall=None, progress=None):
    """Train, compare, tune, threshold-optimise and package everything."""
    log = progress or (lambda frac, msg: None)
    log(0.02, "Preparing data ...")
    X, y, info = prepare_data(df, target, positive_value, id_cols)
    schema = build_schema(X, info)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)

    zoo = model_zoo()
    names = [m for m in (selected_models or list(zoo)) if m in zoo]
    store = {"roc": {}, "confusion": {}, "reports": {}}
    rows, fitted = [], {}

    for i, name in enumerate(names):
        log(0.05 + 0.45 * i / len(names), f"Training {name} ...")
        pipe = build_pipeline(zoo[name], info).fit(X_train, y_train)
        score = pipe.predict_proba(X_test)[:, 1]
        pred = (score >= 0.5).astype(int)
        rows.append(metrics_row(name, y_test, score, pred))
        _curves(y_test, score, pred, name, store)
        fitted[name] = pipe

    results = (pd.DataFrame(rows).sort_values(["F1-Score", "Recall"], ascending=False)
               .reset_index(drop=True))
    best_name = results.loc[0, "Model"]
    baseline = fitted[best_name]
    base_score = baseline.predict_proba(X_test)[:, 1]
    base_pred = (base_score >= 0.5).astype(int)

    # ---- improvement: GridSearchCV + threshold (training data only) ----
    best_params, cv_score, threshold = {}, None, 0.5
    tuned = baseline
    if tune:
        log(0.55, f"Tuning {best_name} with GridSearchCV ...")
        folds = max(2, min(5, int(np.bincount(y_train).min())))
        cv = StratifiedKFold(folds, shuffle=True, random_state=RANDOM_STATE)
        gs = GridSearchCV(build_pipeline(clone(zoo[best_name]), info), PARAM_GRIDS[best_name],
                          scoring="f1", cv=cv, n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)
        tuned, best_params, cv_score = gs.best_estimator_, gs.best_params_, float(gs.best_score_)
        log(0.85, "Optimising decision threshold ...")
        oof = cross_val_predict(clone(tuned), X_train, y_train, cv=cv,
                                method="predict_proba", n_jobs=-1)[:, 1]
        threshold = best_threshold(y_train, oof, min_recall)

    tuned_score = tuned.predict_proba(X_test)[:, 1]
    rows_cmp = [metrics_row("Before (default model, threshold 0.50)", y_test, base_score, base_pred)]
    if tune:
        rows_cmp.append(metrics_row("After tuning (threshold 0.50)", y_test, tuned_score,
                                    (tuned_score >= 0.5).astype(int)))
    final_pred = (tuned_score >= threshold).astype(int)
    rows_cmp.append(metrics_row(f"After tuning + optimised threshold ({threshold:.2f})",
                                y_test, tuned_score, final_pred))
    comparison = pd.DataFrame(rows_cmp).set_index("Model")
    improved_label = f"Improved {best_name}"
    _curves(y_test, tuned_score, final_pred, improved_label, store)

    # ---- explainability ----
    log(0.92, "Computing SHAP importance ...")
    background = X_train.sample(min(100, len(X_train)), random_state=RANDOM_STATE)
    global_imp = None
    try:
        ex = ChurnExplainer(tuned, background, info)
        sample = X_test.sample(min(200, len(X_test)), random_state=RANDOM_STATE)
        global_imp = ex.global_importance(sample)
    except Exception:
        pass

    bundle = {
        "pipeline": tuned, "threshold": threshold, "best_name": best_name,
        "best_params": best_params, "cv_f1": cv_score, "tuned": bool(tune),
        "info": info, "schema": schema, "results": results, "comparison": comparison,
        "roc": store["roc"], "confusion": store["confusion"], "reports": store["reports"],
        "improved_label": improved_label, "global_importance": global_imp,
        "background": background, "X_test": X_test, "y_test": y_test.values,
        "dropped": info["dropped"],
        "X_all": X, "y_all": y,
        "ids": (df.loc[X.index, [c for c in id_cols if c in df.columns]]
                if len(id_cols) else None),
        "model_names": names,
    }
    log(1.0, "Done")
    return bundle


def save_bundle(bundle, path="saved_churn_model.joblib"):
    joblib.dump(bundle, path)


def load_bundle(path="saved_churn_model.joblib"):
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Scoring new customers
# ---------------------------------------------------------------------------
def risk_for(prob, bundle, low_max=30.0, high_min=60.0):
    return cu.risk_level(prob * 100, bundle["threshold"] * 100, low_max, high_min)


def score_dataframe(bundle, df, explainer=None, top_n=3, low_max=30.0, high_min=60.0,
                    max_explain_rows=500):
    """Probability %, risk tier, churn flag, top factors and retention hint per row."""
    X = align_columns(df, bundle["info"])
    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    out = pd.DataFrame({
        "Churn_Probability_%": np.round(proba * 100, 2),
        "Risk_Level": [risk_for(p, bundle, low_max, high_min) for p in proba],
        "Predicted_Churn": np.where(proba >= bundle["threshold"], "Churn", "No Churn"),
    }, index=df.index)

    can_explain = (explainer is not None and explainer.available
                   and len(X) <= (30 if explainer.kind == "kernel" else max_explain_rows))
    if can_explain:
        contrib = explainer.contributions(X)
        if contrib is not None:
            factors, advice = [], []
            for idx in X.index:
                row = contrib.loc[idx]
                top = row.reindex(row.abs().sort_values(ascending=False).index)[:top_n]
                factors.append(" | ".join(
                    f"{cu.pretty(f)}={X.loc[idx, f]} ({'up' if v > 0 else 'down'})"
                    for f, v in top.items()))
                ups = [f for f, v in top.items() if v > 0]
                action, items = cu.build_suggestions(
                    out.loc[idx, "Risk_Level"], ups)
                advice.append(" || ".join([action] + [t for _, t in items]))
            out["Top_Factors"], out["Retention_Suggestions"] = factors, advice
    return out
