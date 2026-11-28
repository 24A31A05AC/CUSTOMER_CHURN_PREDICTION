"""
export_app_artifacts.py - run ONCE in your notebook after Step 6.

It bundles everything the Streamlit dashboard needs into app_artifacts.joblib:
  * preprocessing config (raw form input -> encoded model features)
  * form schema (field types / options / ranges taken from YOUR dataset)
  * results of Steps 5 and 6 (comparison table, ROC curves, confusion matrices,
    classification reports, before/after improvement)
  * global SHAP importance and a small background sample

It VERIFIES that raw data -> preprocess_raw() reproduces your real X_test
exactly (and gives identical model probabilities) before saving. If that check
fails, nothing is saved and the error tells you what differs.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (confusion_matrix, roc_curve, roc_auc_score,
                             classification_report)

import churn_utils as cu


def _looks_numeric(series, min_share=0.95):
    """True for object columns that are really numbers (e.g. TotalCharges with blanks)."""
    s = series.dropna().astype(str).str.strip()
    s = s[s != ""]
    if s.empty:
        return False
    return pd.to_numeric(s, errors="coerce").notna().mean() >= min_share


def export_app_artifacts(
    df_raw, raw_feature_cols, X_train, X_test, y_test, models,
    results_df=None, comparison=None, X_test_map=None,
    binary_maps=None, label_encoders=None, numeric_cols=None, onehot_cols=None,
    model_path="improved_churn_model.joblib", out_path="app_artifacts.joblib",
    low_max=30, high_min=60, compute_shap=True,
):
    """
    df_raw           : DataFrame BEFORE encoding/scaling (same row index as X_train/X_test)
    raw_feature_cols : the raw columns a user will type into the form (no target / ID)
    X_train, X_test  : encoded, UNSCALED features used in Step 6
    y_test           : true test labels
    models           : the dict of 5 trained models from Step 5
    results_df       : Step 5 comparison table (read from model_comparison_results.csv if None)
    comparison       : Step 6 before/after table (read from before_after_comparison.csv if None)
    X_test_map       : Step 5 dict of scaled test sets for models trained on scaled data
    binary_maps      : e.g. {"Partner": {"No": 0, "Yes": 1}} if you mapped columns manually
    label_encoders   : e.g. {"gender": fitted LabelEncoder} if you used LabelEncoder
    numeric_cols / onehot_cols : auto-detected if None
    """
    X_test_map = X_test_map or {}
    binary_maps = binary_maps or {}
    label_encoders = label_encoders or {}

    # ---- 1. Load the improved model from Step 6 --------------------------
    art = joblib.load(model_path)
    pipeline, threshold = art["pipeline"], art["threshold"]
    feature_names = list(X_train.columns)
    if art.get("feature_names") and list(art["feature_names"]) != feature_names:
        raise ValueError("X_train columns differ from the features stored with the model in Step 6.")

    # ---- 2. Preprocessing config -----------------------------------------
    df_raw = df_raw.copy()
    raw_feature_cols = list(raw_feature_cols)
    if numeric_cols is None:
        numeric_cols = []
        for c in raw_feature_cols:
            if c in binary_maps or c in label_encoders:
                continue
            if pd.api.types.is_numeric_dtype(df_raw[c]):
                numeric_cols.append(c)
            elif _looks_numeric(df_raw[c]):
                numeric_cols.append(c)
                print(f"[info] '{c}' is stored as text but contains numbers -> treated as numeric")
    if onehot_cols is None:
        onehot_cols = [c for c in raw_feature_cols
                       if c not in numeric_cols and c not in binary_maps and c not in label_encoders]

    cfg = {"raw_feature_cols": raw_feature_cols, "numeric_cols": list(numeric_cols),
           "binary_maps": binary_maps, "label_encoders": label_encoders,
           "onehot_cols": list(onehot_cols)}
    print("Numeric      :", cfg["numeric_cols"])
    print("Binary-mapped:", list(binary_maps))
    print("Label-encoded:", list(label_encoders))
    print("One-hot      :", cfg["onehot_cols"])

    # ---- 3. VERIFY: raw -> features reproduces your real X_test ----------
    try:
        raw_test = df_raw.loc[X_test.index]
    except KeyError as e:
        raise KeyError("df_raw must share its row index with X_test (do not reset_index "
                       "between preprocessing and the split).") from e
    X_chk = cu.preprocess_raw(raw_test, cfg, feature_names)
    ref = X_test[feature_names].astype(float)
    if not np.allclose(X_chk.values, ref.values, atol=1e-6, equal_nan=True):
        diff_cols = [c for c in feature_names
                     if not np.allclose(X_chk[c].values, ref[c].values, atol=1e-6)]
        raise ValueError(
            "Preprocessing mismatch - the app would NOT reproduce your training features.\n"
            f"Columns that differ: {diff_cols[:15]}\n"
            "Fix cfg (binary_maps / label_encoders / numeric_cols / onehot_cols) or add your "
            "Step 2 feature engineering to engineer_features() in churn_utils.py.")
    p_ref = pipeline.predict_proba(X_test)[:, 1]
    p_new = pipeline.predict_proba(X_chk)[:, 1]
    assert np.allclose(p_ref, p_new), "Probabilities differ after preprocessing."
    print(f"[OK] Preprocessing verified on {len(X_test)} test rows "
          f"(features and probabilities identical).")

    # ---- 4. Form schema ----------------------------------------------------
    schema = cu.build_schema(df_raw, cfg)

    # ---- 5. Dashboard data (actual results from Steps 5 and 6) -------------
    if results_df is None:
        results_df = pd.read_csv("model_comparison_results.csv", index_col="Rank")
    if comparison is None:
        comparison = pd.read_csv("before_after_comparison.csv", index_col=0)

    y_true = np.asarray(y_test)
    roc, cms, reports = {}, {}, {}

    def record(label, y_score, y_pred):
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc[label] = {"fpr": fpr, "tpr": tpr, "auc": float(roc_auc_score(y_true, y_score))}
        cms[label] = confusion_matrix(y_true, y_pred)
        reports[label] = pd.DataFrame(classification_report(
            y_true, y_pred, target_names=["Stayed (0)", "Churned (1)"],
            output_dict=True, zero_division=0)).T

    for name, model in models.items():
        Xe = X_test_map.get(name, X_test)
        score = (model.predict_proba(Xe)[:, 1] if hasattr(model, "predict_proba")
                 else model.decision_function(Xe))
        record(name, score, model.predict(Xe))

    imp_label = f"Improved {art['model_name']}"
    p_imp = pipeline.predict_proba(X_test)[:, 1]
    record(imp_label, p_imp, (p_imp >= threshold).astype(int))

    # Global SHAP importance (optional)
    global_importance = None
    background = X_train.sample(min(100, len(X_train)), random_state=42)
    if compute_shap:
        try:
            clf = pipeline.named_steps["clf"]
            bg_m = cu.to_model_space(pipeline, background, feature_names)
            sample = X_test.sample(min(300, len(X_test)), random_state=42)
            sm = cu.to_model_space(pipeline, sample, feature_names)
            expl = cu.make_explainer(clf, bg_m)
            vals = cu.shap_matrix(expl, sm)
            global_importance = pd.Series(np.abs(vals).mean(axis=0),
                                          index=feature_names).sort_values(ascending=False)
            print("[OK] Global SHAP importance computed.")
        except Exception as e:  # SHAP is a nice-to-have here
            print(f"[warn] Global SHAP importance skipped: {e}")

    bundle = {
        "cfg": cfg,
        "schema": schema,
        "feature_names": feature_names,
        "background": background,
        "defaults": {"low_max": low_max, "high_min": high_min},
        "dashboard": {
            "results": results_df.reset_index(drop=True),
            "comparison": comparison,
            "roc": roc,
            "confusion": cms,
            "reports": reports,
            "global_importance": global_importance,
            "improved_label": imp_label,
            "n_test": int(len(y_true)),
            "test_churn_rate": float(np.mean(y_true)),
        },
    }
    joblib.dump(bundle, out_path)
    print(f"\nSaved {out_path}. Keep it next to {model_path}, app.py and churn_utils.py.")
    return bundle
