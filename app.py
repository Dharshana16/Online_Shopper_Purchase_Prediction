# app.py — Final
# Live training (no pickle), Hold-out / K-Fold, best-model selection, comparative explanation,
# About Dataset section, global permutation importance, SHAP & LIME for the best model.
# No emojis in this file.

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ===== Manual ML algorithms (your hardcoded ones) =====
from algorithms.decision_tree import DecisionTreeManual
from algorithms.random_forest import RandomForestManual
from algorithms.gradient_boosting import GradientBoostingManual

# Optional XAI libs
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

try:
    from lime.lime_tabular import LimeTabularExplainer
    HAS_LIME = True
except Exception:
    HAS_LIME = False

st.set_page_config(page_title="Online Shopper Purchase Prediction", layout="wide")
st.title("Online Shopper Purchase Prediction — Manual ML (Live Training + Explainability)")

# ---------------- Feature Descriptions ----------------
FEATURE_DESCRIPTIONS = {
    "Administrative": "Number of administrative pages visited",
    "Administrative_Duration": "Total time spent on administrative pages (seconds)",
    "Informational": "Number of informational pages visited",
    "Informational_Duration": "Time spent on informational pages (seconds)",
    "ProductRelated": "Number of product-related pages visited",
    "ProductRelated_Duration": "Time spent on product-related pages (seconds)",
    "BounceRates": "Percentage of single-page visits (visitor leaves immediately)",
    "ExitRates": "Percentage of exits from a given page",
    "PageValues": "Expected monetary value of visiting the page",
    "SpecialDay": "Closeness of visit date to a special day (0 to 1)",
    "Month": "Month of the visit",
    "OperatingSystems": "Operating system used by the visitor",
    "Browser": "Browser used for the session",
    "Region": "Geographic region of the visitor",
    "TrafficType": "Type of traffic source (direct, referral, ad, etc.)",
    "VisitorType": "Type of visitor (New, Returning, Other)",
    "Weekend": "Whether the visit occurred on a weekend (0 or 1)",
    "Revenue": "Target variable, 1 = purchase made, 0 = no purchase"
}

# ---------------- Helpers ----------------
def to_binary(preds):
    preds = np.asarray(preds)
    if np.any(np.isin(preds, [-1, 1])):  # -1/+1 → 0/1
        return (preds == 1).astype(int)
    if set(np.unique(preds)).issubset({0, 1}):
        return preds.astype(int)
    return np.round(preds).astype(int)

def rf_confidence(rf, X):
    try:
        all_preds = np.array([t.predict(X) for t in rf.trees])
        all_preds = np.where(all_preds == 1, 1, 0)
        return all_preds.mean(axis=0)
    except Exception:
        return np.zeros(X.shape[0])

def gb_confidence(gb, X):
    try:
        pred = np.full(X.shape[0], np.mean(gb.initial_pred))
        for t in gb.models:
            pred += gb.learning_rate * t.predict(X)
        return np.clip(pred, 0, 1)
    except Exception:
        return np.zeros(X.shape[0])

def clean_df(df):
    df = df.copy()
    for col in ["Weekend", "Revenue"]:
        if col in df.columns and df[col].dtype == bool:
            df[col] = df[col].astype(int)
    df.fillna(0, inplace=True)
    if "Revenue" not in df.columns:
        raise ValueError("Dataset must contain a 'Revenue' target column.")
    return df

def encode_scale_fit(X_train, X_test):
    """Fit encoders/scaler on X_train; transform both."""
    encoders = {}
    for col in ["Month", "VisitorType"]:
        if col in X_train.columns:
            le = LabelEncoder()
            X_train[col] = le.fit_transform(X_train[col].astype(str))
            X_test[col]  = le.transform(X_test[col].astype(str))
            encoders[col] = le
    if "Weekend" in X_train.columns:
        X_train["Weekend"] = X_train["Weekend"].astype(int)
        X_test["Weekend"]  = X_test["Weekend"].astype(int)
    numeric_cols = X_train.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    scaler = StandardScaler()
    if numeric_cols:
        X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
        X_test[numeric_cols]  = scaler.transform(X_test[numeric_cols])
    return X_train, X_test, encoders, scaler

def fit_full_model_for_predict(df_full, model_name):
    """Train chosen model on FULL dataset (for prediction step)."""
    df_full = clean_df(df_full)
    X = df_full.drop("Revenue", axis=1).copy()
    y = df_full["Revenue"].astype(int).copy()

    encoders = {}
    for col in ["Month", "VisitorType"]:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
    if "Weekend" in X.columns:
        X["Weekend"] = X["Weekend"].astype(int)

    numeric_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    scaler = StandardScaler()
    if numeric_cols:
        X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

    if model_name == "DecisionTreeManual":
        model = DecisionTreeManual(max_depth=5, min_samples_split=5)
    elif model_name == "RandomForestManual":
        model = RandomForestManual(n_trees=10, max_depth=5, sample_size=0.8)
    else:
        model = GradientBoostingManual(n_estimators=20, learning_rate=0.1, max_depth=3)

    model.fit(X.values, y.values)
    return model, encoders, scaler, X.columns.tolist()

def split_holdout_preprocess(df, test_size=0.2, random_state=42):
    """Hold-out: split → fit encoders/scaler on train → transform both; return splits + objects."""
    df = clean_df(df)
    X_all = df.drop("Revenue", axis=1)
    y_all = df["Revenue"].astype(int)
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=test_size, stratify=y_all, random_state=random_state
    )
    X_tr, X_te, enc, sc = encode_scale_fit(X_tr_raw.copy(), X_te_raw.copy())
    return X_tr, X_te, y_tr, y_te, enc, sc

def kfold_generate_metrics(df, k=5, random_state=42):
    """K-Fold: per fold fit encoders/scaler on train fold, train & collect metrics.
       Returns averaged metrics, averaged ROC per model, and averaged confusion matrix scaled to average test size."""
    df = clean_df(df)
    X_raw = df.drop("Revenue", axis=1)
    y_raw = df["Revenue"].astype(int)
    kf = KFold(n_splits=k, shuffle=True, random_state=random_state)

    models_names = ["DecisionTreeManual", "RandomForestManual", "GradientBoostingManual"]
    per_model_metrics = {m: [] for m in models_names}
    per_model_roc = {m: [] for m in models_names}
    cm_list = []
    test_sizes = []

    for tr_idx, te_idx in kf.split(X_raw, y_raw):
        X_tr_raw, X_te_raw = X_raw.iloc[tr_idx].copy(), X_raw.iloc[te_idx].copy()
        y_tr, y_te = y_raw.iloc[tr_idx].copy(), y_raw.iloc[te_idx].copy()
        test_sizes.append(len(y_te))

        X_tr, X_te, enc, sc = encode_scale_fit(X_tr_raw, X_te_raw)
        Xtr, Xte = X_tr.values, X_te.values
        ytr, yte = y_tr.values, y_te.values

        models = {
            "DecisionTreeManual": DecisionTreeManual(max_depth=5, min_samples_split=5),
            "RandomForestManual": RandomForestManual(n_trees=10, max_depth=5, sample_size=0.8),
            "GradientBoostingManual": GradientBoostingManual(n_estimators=20, learning_rate=0.1, max_depth=3),
        }

        cm_fold_sum = np.zeros((2, 2), dtype=int)

        for name, m in models.items():
            m.fit(Xtr, ytr)
            y_pred = to_binary(m.predict(Xte))
            if name == "RandomForestManual":
                probs = rf_confidence(m, Xte)
            elif name == "GradientBoostingManual":
                probs = gb_confidence(m, Xte)
            else:
                probs = y_pred.astype(float)

            acc = accuracy_score(yte, y_pred)
            prec = precision_score(yte, y_pred, zero_division=0)
            rec = recall_score(yte, y_pred, zero_division=0)
            f1 = f1_score(yte, y_pred, zero_division=0)
            auc = roc_auc_score(yte, probs) if np.unique(probs).size > 1 else np.nan
            per_model_metrics[name].append((acc, prec, rec, f1, auc))

            try:
                fpr, tpr, _ = roc_curve(yte, probs)
                per_model_roc[name].append((fpr, tpr))
            except Exception:
                pass

            cm_fold_sum += confusion_matrix(yte, y_pred)

        cm_list.append(cm_fold_sum)

    # Average metrics
    rows = []
    for name, vals in per_model_metrics.items():
        arr = np.array(vals)  # (k, 5)
        mean = np.nanmean(arr, axis=0)
        rows.append({
            "Model": name,
            "Accuracy": mean[0],
            "Precision": mean[1],
            "Recall": mean[2],
            "F1-score": mean[3],
            "ROC-AUC": mean[4],
        })
    results_df = pd.DataFrame(rows).sort_values("F1-score", ascending=False)

    # Average ROC (interpolate to common grid)
    roc_avg = {}
    grid = np.linspace(0, 1, 200)
    for name, curves in per_model_roc.items():
        if not curves:
            continue
        tprs = []
        for fpr, tpr in curves:
            tpr_interp = np.interp(grid, fpr, tpr)
            tpr_interp[0] = 0.0
            tprs.append(tpr_interp)
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        auc_mean = np.trapz(mean_tpr, grid)
        roc_avg[name] = (grid, mean_tpr, auc_mean)

    # Averaged confusion matrix scaled to average test size (clean integers)
    target_n = int(round(np.mean(test_sizes))) if len(test_sizes) > 0 else 0
    if target_n > 0 and len(cm_list) > 0:
        prop_sum = np.zeros((2, 2), dtype=float)
        for cm, n in zip(cm_list, test_sizes):
            prop_sum += (cm / max(n, 1))
        prop_avg = prop_sum / len(cm_list)        # average proportions
        cm_to_plot = np.round(prop_avg * target_n).astype(int)
    else:
        cm_to_plot = np.round(np.mean(np.array(cm_list), axis=0)).astype(int)

    return results_df, roc_avg, cm_to_plot

# ---------- Comparative Explainability helpers ----------
def comparative_explanation(df: pd.DataFrame):
    """
    Build an explanation dict:
      - winner: model with highest F1
      - deltas vs winner
      - bullet-point narrative
    """
    df = df.copy()
    if "ROC-AUC" not in df.columns:
        df["ROC-AUC"] = np.nan

    df_sorted = df.sort_values("F1-score", ascending=False)
    winner_row = df_sorted.iloc[0]
    winner = winner_row["Model"]

    # Deltas vs winner
    deltas = {}
    for _, r in df.iterrows():
        name = r["Model"]
        deltas[name] = {
            "ΔF1": float(winner_row["F1-score"] - r["F1-score"]),
            "ΔRecall": float(winner_row["Recall"] - r["Recall"]),
            "ΔPrecision": float(winner_row["Precision"] - r["Precision"]),
            "ΔAccuracy": float(winner_row["Accuracy"] - r["Accuracy"]),
            "ΔAUC": float((winner_row["ROC-AUC"] if not np.isnan(winner_row["ROC-AUC"]) else 0.0) -
                          (r["ROC-AUC"] if not np.isnan(r["ROC-AUC"]) else 0.0)),
        }

    bullets = []
    bullets.append(
        f"{winner} selected as best because it achieved the highest F1-score ({winner_row['F1-score']:.3f}), "
        f"balancing Precision ({winner_row['Precision']:.3f}) and Recall ({winner_row['Recall']:.3f})."
    )
    if not np.isnan(winner_row["ROC-AUC"]):
        bullets.append(f"It also shows a strong ROC-AUC ({winner_row['ROC-AUC']:.3f}), indicating better ranking ability.")

    losers = df_sorted.iloc[1:]
    for _, row in losers.iterrows():
        name = row["Model"]
        d = deltas[name]
        why = []
        if d["ΔRecall"] > 0.0:
            why.append(f"lower Recall (−{d['ΔRecall']:.3f}) leading to more missed purchases")
        if d["ΔF1"] > 0.0:
            why.append(f"lower F1 (−{d['ΔF1']:.3f})")
        if d["ΔAUC"] > 0.0:
            why.append(f"lower ROC-AUC (−{d['ΔAUC']:.3f})")
        if d["ΔAccuracy"] > 0.0 and d["ΔF1"] <= 0.0:
            why.append(f"lower Accuracy (−{d['ΔAccuracy']:.3f})")
        if not why:
            why.append("less stable across folds or thresholds")
        bullets.append(f"Why not {name}? " + "; ".join(why) + ".")

    return {
        "winner": winner,
        "winner_row": winner_row,
        "deltas": deltas,
        "bullets": bullets,
        "table": df_sorted.reset_index(drop=True),
    }

def permutation_importance(model, X: np.ndarray, y: np.ndarray, metric_fn, n_repeats=8, rng_seed=42):
    """
    Model-agnostic permutation importance:
      metric_fn should be higher-is-better (e.g., f1_score).
      returns importance per feature (average drop in metric).
    """
    rng = np.random.RandomState(rng_seed)
    base_pred = to_binary(model.predict(X))
    base_score = metric_fn(y, base_pred, zero_division=0)

    n_features = X.shape[1]
    importances = np.zeros(n_features, dtype=float)

    for j in range(n_features):
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            perm = X_perm[:, j].copy()
            rng.shuffle(perm)
            X_perm[:, j] = perm
            y_pred_perm = to_binary(model.predict(X_perm))
            s = metric_fn(y, y_pred_perm, zero_division=0)
            drops.append(max(0.0, base_score - s))
        importances[j] = float(np.mean(drops))
    return importances

# ---------------- UI: Upload + Config ----------------
st.markdown("### 1) Upload Dataset")
uploaded = st.file_uploader("Upload the Online Shoppers Intention CSV", type=["csv"])

# About Dataset section (appears immediately after upload)
if uploaded is not None:
    df_preview = pd.read_csv(uploaded)
    df_preview = clean_df(df_preview)

    st.markdown("### About the Dataset")
    st.write(f"Rows: {len(df_preview)} | Columns: {df_preview.shape[1]}")
    st.write("Target column: Revenue (1 = purchase, 0 = no purchase)")

    # Data types and missing values
    info_cols = []
    for c in df_preview.columns:
        info_cols.append({
            "Feature": c,
            "Dtype": str(df_preview[c].dtype),
            "Missing": int(df_preview[c].isna().sum()),
            "Unique": int(df_preview[c].nunique()),
            "Min": float(df_preview[c].min()) if pd.api.types.is_numeric_dtype(df_preview[c]) else None,
            "Max": float(df_preview[c].max()) if pd.api.types.is_numeric_dtype(df_preview[c]) else None,
            "Description": FEATURE_DESCRIPTIONS.get(c, "")
        })
    info_df = pd.DataFrame(info_cols)
    st.dataframe(info_df, use_container_width=True)

    with st.expander("Preview first 10 rows"):
        st.dataframe(df_preview.head(10), use_container_width=True)

st.markdown("### 2) Select Training Method")
train_mode = st.radio("Training method:", ["Hold-out Split", "K-Fold Cross Validation"], horizontal=True)

test_size = None
k_value = None
if train_mode == "Hold-out Split":
    test_size = st.slider("Test size (%)", 10, 50, 20, step=5) / 100
else:
    k_value = st.slider("K (folds)", 3, 10, 5, step=1)

train_btn = st.button("Train", disabled=(uploaded is None), use_container_width=True)

# ---------------- Train & Evaluate ----------------
if train_btn and uploaded is not None:
    st.session_state.clear()

    uploaded.seek(0)     # <--- ADD THIS LINE
    df = pd.read_csv(uploaded)

    df = clean_df(df)
    st.info(f"Dataset loaded: {len(df)} rows, {df.shape[1]} columns.")

    results_df = None
    roc_curves = {}
    cm_to_plot = None
    best_model_name = None

    with st.spinner("Training models..."):
        if train_mode == "Hold-out Split":
            X_tr, X_te, y_tr, y_te, enc_tr, sc_tr = split_holdout_preprocess(df, test_size=test_size)
            Xtr, Xte = X_tr.values, X_te.values
            ytr, yte = y_tr.values, y_te.values

            models = {
                "DecisionTreeManual": DecisionTreeManual(max_depth=5, min_samples_split=5),
                "RandomForestManual": RandomForestManual(n_trees=10, max_depth=5, sample_size=0.8),
                "GradientBoostingManual": GradientBoostingManual(n_estimators=20, learning_rate=0.1, max_depth=3),
            }

            rows = []
            for name, m in models.items():
                m.fit(Xtr, ytr)
                y_pred = to_binary(m.predict(Xte))
                if name == "RandomForestManual":
                    probs = rf_confidence(m, Xte)
                elif name == "GradientBoostingManual":
                    probs = gb_confidence(m, Xte)
                else:
                    probs = y_pred.astype(float)

                acc = accuracy_score(yte, y_pred)
                prec = precision_score(yte, y_pred, zero_division=0)
                rec = recall_score(yte, y_pred, zero_division=0)
                f1 = f1_score(yte, y_pred, zero_division=0)
                auc = roc_auc_score(yte, probs) if np.unique(probs).size > 1 else np.nan
                rows.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-score": f1, "ROC-AUC": auc})

                try:
                    fpr, tpr, _ = roc_curve(yte, probs)
                    roc_curves[name] = (fpr, tpr, auc)
                except Exception:
                    pass

            # Hold-out CM: strictly from test set only using best model
            results_df = pd.DataFrame(rows).sort_values("F1-score", ascending=False)
            best_model_name = results_df.iloc[0]["Model"]
            best_tmp_model = {
                "DecisionTreeManual": DecisionTreeManual(max_depth=5, min_samples_split=5),
                "RandomForestManual": RandomForestManual(n_trees=10, max_depth=5, sample_size=0.8),
                "GradientBoostingManual": GradientBoostingManual(n_estimators=20, learning_rate=0.1, max_depth=3),
            }[best_model_name]
            best_tmp_model.fit(Xtr, ytr)
            y_pred_best = to_binary(best_tmp_model.predict(Xte))
            cm_to_plot = confusion_matrix(yte, y_pred_best)

        else:  # K-Fold CV → averaged test CM scaled to average test size
            results_df, roc_curves, cm_to_plot = kfold_generate_metrics(df, k=k_value)
            best_model_name = results_df.iloc[0]["Model"]

        # Train BEST model on FULL dataset for downstream prediction + XAI
        best_model, enc_full, sc_full, cols_full = fit_full_model_for_predict(df, best_model_name)

    # ---- Save to session state for prediction & explainability ----
    st.session_state.trained = True
    st.session_state.df_full = df
    st.session_state.results_df = results_df
    st.session_state.roc_curves = roc_curves
    st.session_state.cm_to_plot = cm_to_plot
    st.session_state.best_model_name = best_model_name
    st.session_state.best_model = best_model
    st.session_state.enc_full = enc_full
    st.session_state.sc_full = sc_full
    st.session_state.cols_full = cols_full
    st.session_state.train_mode = train_mode
    st.session_state.test_size = test_size
    st.session_state.k_value = k_value

# ---------------- Results + Prediction ----------------
if st.session_state.get("trained", False):
    df_res = st.session_state.results_df
    roc_curves = st.session_state.roc_curves
    cm = st.session_state.cm_to_plot
    best_model_name = st.session_state.best_model_name

    st.markdown("### Training Complete")
    if st.session_state.train_mode == "Hold-out Split":
        st.caption(f"Test size: {int(st.session_state.test_size * 100)}% (Confusion Matrix from test set only)")
    else:
        st.caption(f"K-Fold: {st.session_state.k_value} folds — Confusion Matrix averaged to per-fold test size")

    st.dataframe(df_res, use_container_width=True)

    # Bar chart
    fig_bar, ax = plt.subplots(figsize=(10, 4))
    df_res.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]].plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Model Performance Comparison")
    st.pyplot(fig_bar)

    # Combined / Averaged ROC
    st.markdown("#### ROC Curve (Combined / Averaged)")
    if roc_curves:
        fig_roc, ax = plt.subplots(figsize=(6, 5))
        colors = ["blue", "green", "red"]
        for (name, (fpr, tpr, auc)), col in zip(roc_curves.items(), colors):
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=col, linewidth=2)
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve Comparison")
        ax.legend()
        st.pyplot(fig_roc)
    else:
        st.info("ROC curves not available (constant probabilities).")

    # Confusion Matrix (readable labels)
    st.markdown("#### Confusion Matrix")
    fig_cm, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred: No Purchase (0)", "Pred: Purchase (1)"],
                yticklabels=["Actual: No Purchase (0)", "Actual: Purchase (1)"],
                ax=ax)
    ax.set_title("Confusion Matrix")
    st.pyplot(fig_cm)

    # -------- Comparative Explainability (Why this model, not others) --------
    st.markdown("### Model Selection — Comparative Explanation")
    comp = comparative_explanation(df_res)
    for b in comp["bullets"]:
        st.markdown(f"- {b}")

    with st.expander("Detailed comparison table (with deltas vs best)"):
        disp = comp["table"].copy()
        wr = comp["winner_row"]
        disp["ΔF1 vs Best"] = (wr["F1-score"] - disp["F1-score"]).round(3)
        disp["ΔRecall vs Best"] = (wr["Recall"] - disp["Recall"]).round(3)
        disp["ΔPrecision vs Best"] = (wr["Precision"] - disp["Precision"]).round(3)
        disp["ΔAUC vs Best"] = (wr["ROC-AUC"] - disp["ROC-AUC"]).round(3)
        st.dataframe(disp, use_container_width=True)

    # -------- Global Explainability: Permutation Importance (all models) --------
    st.markdown("### Global Explainability — Feature Importance (Permutation)")

    # Small consistent eval split for importance
    X_full = st.session_state.df_full.drop("Revenue", axis=1)
    y_full = st.session_state.df_full["Revenue"].astype(int)
    Xs, Xt, ys, yt = train_test_split(X_full, y_full, test_size=0.2, stratify=y_full, random_state=123)
    Xs_tr, Xt_te, enc_eval, sc_eval = encode_scale_fit(Xs.copy(), Xt.copy())
    X_eval = Xt_te.values
    y_eval = yt.values

    # Train quick copies for importance
    models_for_imp = {
        "DecisionTreeManual": DecisionTreeManual(max_depth=5, min_samples_split=5),
        "RandomForestManual": RandomForestManual(n_trees=10, max_depth=5, sample_size=0.8),
        "GradientBoostingManual": GradientBoostingManual(n_estimators=20, learning_rate=0.1, max_depth=3),
    }
    for name, m in models_for_imp.items():
        m.fit(Xs_tr.values, ys.values)

    col1, col2, col3 = st.columns(3)
    for (name, m), col in zip(models_for_imp.items(), [col1, col2, col3]):
        imps = permutation_importance(m, X_eval, y_eval, f1_score, n_repeats=8)
        fi_df = pd.DataFrame({"feature": Xs_tr.columns, "importance": imps}).sort_values("importance", ascending=False).head(10)
        with col:
            st.markdown(f"{name} — Top Features")
            fig, ax = plt.subplots(figsize=(4.2, 3.2))
            ax.barh(fi_df["feature"][::-1], fi_df["importance"][::-1])
            ax.set_title("Permutation Importance (ΔF1)")
            plt.tight_layout()
            st.pyplot(fig)

    # -------- Prediction with BEST model only --------
    st.markdown("---")
    st.markdown(f"Predict Using Best Model — {best_model_name}")

    with st.form("predict_form"):
        left, right = st.columns(2)

        # Month choices (calendar order without Jan)
        cal_order = ["Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        if "Month" in st.session_state.enc_full:
            enc_months = list(st.session_state.enc_full["Month"].classes_)
            month_choices = [m for m in cal_order if m in enc_months]
        else:
            month_choices = cal_order

        visitor_choices = (
            list(st.session_state.enc_full["VisitorType"].classes_)
            if "VisitorType" in st.session_state.enc_full
            else ["Returning_Visitor", "New_Visitor", "Other"]
        )

        Administrative = left.number_input("Administrative (count)", 0, 100, 5)
        Administrative_Duration = left.number_input("Administrative_Duration (sec)", 0.0, value=100.0)
        Informational = left.number_input("Informational (count)", 0, 100, 2)
        Informational_Duration = left.number_input("Informational_Duration (sec)", 0.0, value=50.0)
        ProductRelated = left.number_input("ProductRelated (count)", 0, 1000, 50)
        ProductRelated_Duration = left.number_input("ProductRelated_Duration (sec)", 0.0, value=500.0)
        BounceRates = left.number_input("BounceRates (0–1)", 0.0, 1.0, 0.02, step=0.001)
        ExitRates = left.number_input("ExitRates (0–1)", 0.0, 1.0, 0.05, step=0.001)
        PageValues = left.number_input("PageValues", 0.0, 10.0)

        SpecialDay = right.number_input("SpecialDay (0–1 proximity)", 0.0, 1.0, 0.0, step=0.01)
        Month = right.selectbox("Month", month_choices)
        OperatingSystems = right.number_input("OperatingSystems (1–8)", 1, 8, 2)
        Browser = right.number_input("Browser (1–13)", 1, 13, 2)
        Region = right.number_input("Region", 1, 9, 1)
        TrafficType = right.number_input("TrafficType", 1, 20, 2)
        VisitorType = right.selectbox("VisitorType", visitor_choices)
        Weekend = right.selectbox("Weekend", [False, True])

        submitted = st.form_submit_button("Predict")

    if submitted:
        # Build row
        sample = {
            "Administrative": Administrative,
            "Administrative_Duration": Administrative_Duration,
            "Informational": Informational,
            "Informational_Duration": Informational_Duration,
            "ProductRelated": ProductRelated,
            "ProductRelated_Duration": ProductRelated_Duration,
            "BounceRates": BounceRates,
            "ExitRates": ExitRates,
            "PageValues": PageValues,
            "SpecialDay": SpecialDay,
            "Month": Month,
            "OperatingSystems": OperatingSystems,
            "Browser": Browser,
            "Region": Region,
            "TrafficType": TrafficType,
            "VisitorType": VisitorType,
            "Weekend": Weekend,
        }
        row_df = pd.DataFrame([sample])

        # Encode with FULL encoders
        enc = st.session_state.enc_full
        if "Month" in enc:
            row_df["Month"] = enc["Month"].transform(row_df["Month"].astype(str))
        if "VisitorType" in enc:
            row_df["VisitorType"] = enc["VisitorType"].transform(row_df["VisitorType"].astype(str))
        row_df["Weekend"] = row_df["Weekend"].astype(int)

        # Reorder & scale with FULL scaler/cols
        cols = st.session_state.cols_full
        row_df = row_df[[c for c in cols]]
        sc = st.session_state.sc_full
        num_cols = row_df.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
        if sc is not None and num_cols:
            row_df[num_cols] = sc.transform(row_df[num_cols])

        X_row = row_df.values
        model = st.session_state.best_model

        raw = model.predict(X_row)
        pred = int(to_binary(raw)[0])

        if best_model_name == "RandomForestManual":
            conf = float(rf_confidence(model, X_row)[0])
        elif best_model_name == "GradientBoostingManual":
            conf = float(gb_confidence(model, X_row)[0])
        else:
            conf = 1.0

        is_purchase = pred == 1
        color = "#16a34a" if is_purchase else "#dc2626"
        text = "Purchase Likely" if is_purchase else "No Purchase"

        st.markdown(
            f"<div style='padding:20px;border-radius:10px;background:{color};color:white;text-align:center;'>"
            f"<h3>Best Model: {best_model_name}</h3>"
            f"<h2>{text}</h2>"
            f"<p>Confidence: {conf:.2f}</p>"
            f"</div>",
            unsafe_allow_html=True
        )

        # -------- SHAP (best model) --------
        st.markdown("### SHAP Explanation (Best Model)")
        if not HAS_SHAP:
            st.warning("SHAP is not installed. Run: pip install shap")
        else:
            # Build background sample in model's encoded/scaled space
            df_full = st.session_state.df_full.copy()
            X_bg = df_full.drop("Revenue", axis=1).copy()

            # Encode using full encoders
            if "Month" in st.session_state.enc_full and "Month" in X_bg.columns:
                X_bg["Month"] = st.session_state.enc_full["Month"].transform(X_bg["Month"].astype(str))
            if "VisitorType" in st.session_state.enc_full and "VisitorType" in X_bg.columns:
                X_bg["VisitorType"] = st.session_state.enc_full["VisitorType"].transform(X_bg["VisitorType"].astype(str))
            if "Weekend" in X_bg.columns:
                X_bg["Weekend"] = X_bg["Weekend"].astype(int)

            # Reorder columns & scale
            X_bg = X_bg[[c for c in st.session_state.cols_full]]
            num_cols_bg = X_bg.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
            if st.session_state.sc_full is not None and num_cols_bg:
                X_bg[num_cols_bg] = st.session_state.sc_full.transform(X_bg[num_cols_bg])

            X_bg_np = X_bg.values
            # Take a small background for speed
            n_bg = min(200, len(X_bg_np))
            if n_bg < 2:
                st.info("Not enough data for SHAP background.")
            else:
                bg = shap.sample(X_bg_np, n_bg, random_state=42)

                # Define probability function for SHAP
                def prob_fn(Xin):
                    if best_model_name == "RandomForestManual":
                        return rf_confidence(model, np.array(Xin)).reshape(-1, 1)
                    elif best_model_name == "GradientBoostingManual":
                        return gb_confidence(model, np.array(Xin)).reshape(-1, 1)
                    else:
                        # DecisionTree: use 0/1 as prob
                        return to_binary(model.predict(np.array(Xin))).astype(float).reshape(-1, 1)

                explainer = shap.KernelExplainer(prob_fn, bg)
                shap_values = explainer.shap_values(X_row, nsamples=100)  # single-instance explanation

                # SHAP bar chart of absolute contributions
                sv = shap_values[0].flatten() if isinstance(shap_values, list) else np.array(shap_values).flatten()
                abs_imp = pd.DataFrame({
                    "feature": st.session_state.cols_full,
                    "abs_shap": np.abs(sv)
                }).sort_values("abs_shap", ascending=False).head(10)

                fig_shap, ax = plt.subplots(figsize=(5, 3.8))
                ax.barh(abs_imp["feature"][::-1], abs_imp["abs_shap"][::-1])
                ax.set_title("Top SHAP |impact| (Best Model, this input)")
                plt.tight_layout()
                st.pyplot(fig_shap)

        # -------- LIME (best model) --------
        st.markdown("### LIME Explanation (Best Model)")
        if not HAS_LIME:
            st.warning("LIME is not installed. Run: pip install lime")
        else:
            # LIME expects a predict_proba-like function (two-column). We'll build it from our prob.
            def lime_prob_fn(Xin):
                Xin = np.array(Xin)
                if best_model_name == "RandomForestManual":
                    p1 = rf_confidence(model, Xin)
                elif best_model_name == "GradientBoostingManual":
                    p1 = gb_confidence(model, Xin)
                else:
                    p1 = to_binary(model.predict(Xin)).astype(float)
                p1 = np.clip(p1, 0, 1)
                p0 = 1.0 - p1
                return np.vstack([p0, p1]).T

            # Background in the same space we trained the best model (encoded + scaled)
            df_full = st.session_state.df_full.copy()
            X_train_bg = df_full.drop("Revenue", axis=1).copy()
            if "Month" in st.session_state.enc_full and "Month" in X_train_bg.columns:
                X_train_bg["Month"] = st.session_state.enc_full["Month"].transform(X_train_bg["Month"].astype(str))
            if "VisitorType" in st.session_state.enc_full and "VisitorType" in X_train_bg.columns:
                X_train_bg["VisitorType"] = st.session_state.enc_full["VisitorType"].transform(X_train_bg["VisitorType"].astype(str))
            if "Weekend" in X_train_bg.columns:
                X_train_bg["Weekend"] = X_train_bg["Weekend"].astype(int)
            X_train_bg = X_train_bg[[c for c in st.session_state.cols_full]]
            num_cols_bg = X_train_bg.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
            if st.session_state.sc_full is not None and num_cols_bg:
                X_train_bg[num_cols_bg] = st.session_state.sc_full.transform(X_train_bg[num_cols_bg])
            X_train_bg_np = X_train_bg.values

            class_names = ["No Purchase (0)", "Purchase (1)"]
            explainer = LimeTabularExplainer(
                training_data=X_train_bg_np,
                feature_names=st.session_state.cols_full,
                class_names=class_names,
                mode="classification",
                discretize_continuous=True
            )

            exp = explainer.explain_instance(
                data_row=X_row.flatten(),
                predict_fn=lime_prob_fn,
                num_features=min(10, len(st.session_state.cols_full))
            )

            # Render LIME as table
            lime_list = exp.as_list()
            lime_df = pd.DataFrame(lime_list, columns=["Feature (range / category)", "Contribution"])
            st.dataframe(lime_df, use_container_width=True)

else:
    st.info("Upload the dataset, choose a training method, then click Train to begin.")

# ---- Sidebar notes ----
with st.sidebar:
    st.markdown("Notes")
    st.write("- This app uses manual implementations for Decision Tree, Random Forest, and Gradient Boosting.")
    st.write("- For SHAP & LIME explanations, install once:")
    st.code("pip install shap lime")
