"""
Debit Card Fraud Detection — Capabilities Dashboard (Streamlit, Hopsworks).

Showcases the deployed fraud model end to end:
  * Loads the BEST `fraud_isolation_forest` model from the Model Registry (by F1).
  * Generates a fresh batch of synthetic debit card transactions with realistic
    fraud schemes injected (velocity spikes, card testing, geo/channel anomalies, ...).
  * Scores them with the exact feature pipeline the model was trained on and
    compares predictions against injected ground-truth labels.
  * Visualizes separation, the precision/recall trade-off at an adjustable
    threshold, per-fraud-scheme detection rates, and the riskiest transactions.

Scoring is *version-robust*: the model input is reindexed to the model's own
`feature_names_in_`, so the app works whether the registered best model is the
IF+HGBT baseline or a later variant (e.g. with missingness flags / no IF features).
"""

# --- make sibling src/ dirs importable so `synth_utils` resolves whether the
#     app runs from the repo locally or from its HopsFS directory when served. ---
import os as _os, sys as _sys
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("utils", "batch-features", "streaming-features", "train", "inference"):
    _p = _os.path.join(_SRC, _d)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import os
import time

import hopsworks
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from synth_utils import (
    DERIVED_FEATURES,
    IMPUTE_FEATURES,
    TIME_CAP,
    TRANS_FEATURES,
    FraudScheme,
    generate_batch,
)

MODEL_NAME = "fraud_isolation_forest"

st.set_page_config(
    page_title="Debit Card Fraud Detection",
    page_icon="\U0001F6E1",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading best model from Hopsworks Model Registry...")
def load_model():
    """Download the best `fraud_isolation_forest` model by F1 score."""
    project = hopsworks.login()
    mr = project.get_model_registry()
    best = mr.get_best_model(MODEL_NAME, metric="f1", direction="max")
    if best is None:
        return None, None
    model_dir = best.download()
    pkl_path = os.path.join(model_dir, "isolation_forest_model.pkl")
    return joblib.load(pkl_path), best


# ---------------------------------------------------------------------------
# Feature building + scoring (self-contained, matches train.py exactly)
# ---------------------------------------------------------------------------

def build_features(derived_df, trans_df):
    """Reconstruct the model's training-time features from a generated batch.

    Mirrors train.py's get_train_test_data: select FV features, join the raw
    risk scores, cap the time sentinel, add missingness flags BEFORE imputing,
    then median-impute. Returns (X_pd, y_true).
    """
    feature_cols = [c for c in DERIVED_FEATURES if c in derived_df.columns]
    X = derived_df.select(["trans_id"] + feature_cols)

    raw_cols = ["trans_id"] + [c for c in TRANS_FEATURES if c in trans_df.columns]
    X = X.join(trans_df.select(raw_cols), on="trans_id", how="left")

    y_true = (
        derived_df.select("final_fraud_flag")
        .get_column("final_fraud_flag")
        .to_pandas()
        .astype(int)
    )

    X_pd = X.drop("trans_id").to_pandas()

    # EDA: cap the 99999 "first transaction" sentinel.
    if "time_since_last_txn_minutes" in X_pd.columns:
        X_pd["time_since_last_txn_minutes"] = X_pd["time_since_last_txn_minutes"].clip(upper=TIME_CAP)

    # Missingness flags must be computed BEFORE imputation (model feature).
    for col in IMPUTE_FEATURES:
        if col in X_pd.columns:
            X_pd[f"{col}_isnull"] = X_pd[col].isnull().astype(int)

    # Median imputation for the 3 nullable columns.
    for col in IMPUTE_FEATURES:
        if col in X_pd.columns:
            X_pd[col] = X_pd[col].fillna(X_pd[col].median())

    X_pd = X_pd.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X_pd, y_true


def score(model_dict, X_pd):
    """Score with the IF+HGBT model, robust to which features the model expects.

    Returns (fraud_proba, anomaly_scores). `anomaly_scores` is the IF decision
    function (higher = more normal) when an IF is present, else None.
    """
    if_model = model_dict.get("if_model")
    hgbt = model_dict.get("hgbt_model")

    anomaly_scores = None
    X_aug = X_pd.copy()
    if if_model is not None:
        if_cols = list(getattr(if_model, "feature_names_in_", X_pd.columns))
        X_if = X_pd.reindex(columns=if_cols, fill_value=0.0)
        anomaly_scores = if_model.decision_function(X_if)
        X_aug["if_anomaly_score"] = anomaly_scores
        X_aug["if_is_anomaly"] = (if_model.predict(X_if) == -1).astype(int)

    if hgbt is not None:
        hgbt_cols = list(hgbt.feature_names_in_)
        # Reindex to EXACTLY the columns the HGBT was trained on (drops extras,
        # fills any the model wants but the batch lacks). This is what makes the
        # app robust across model versions.
        X_h = X_aug.reindex(columns=hgbt_cols, fill_value=0.0).replace([np.inf, -np.inf], 0.0)
        fraud_proba = hgbt.predict_proba(X_h)[:, 1]
    else:
        # Fallback: pure isolation forest, higher = more anomalous.
        fraud_proba = -anomaly_scores

    return fraud_proba, anomaly_scores


def best_f1_threshold(y_true, fraud_proba):
    """Threshold on the PR curve that maximizes F1 (matches train.py eval)."""
    if y_true.sum() == 0:
        return 0.5
    prec, rec, thr = precision_recall_curve(y_true, fraud_proba)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-10)
    return float(thr[int(np.argmax(f1))])


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("\U0001F6E1 Fraud Detection")
st.sidebar.caption("Live demo of the registered model")
st.sidebar.markdown("---")

n_transactions = st.sidebar.slider(
    "Transactions to generate", 200, 20_000, 2_000, step=200,
    help="Synthetic debit card authorizations generated with the training-pipeline logic.",
)
fraud_pct = st.sidebar.slider(
    "Fraud card rate (%)", 0, 40, 8, step=1,
    help="Share of unique cards that get a fraud scheme injected.",
)
seed = st.sidebar.number_input("Random seed", 0, 999_999, 42)
generate_btn = st.sidebar.button("Generate & Score", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Registered model")
model_dict, model_meta = load_model()
if model_meta is not None:
    m = model_meta.training_metrics or {}
    st.sidebar.metric("Version", model_meta.version)
    c1, c2 = st.sidebar.columns(2)
    c1.metric("F1 (test)", f"{m.get('f1', 0):.3f}")
    c2.metric("ROC AUC", f"{m.get('roc_auc', 0):.3f}")
    c3, c4 = st.sidebar.columns(2)
    c3.metric("Precision", f"{m.get('precision', 0):.3f}")
    c4.metric("Recall", f"{m.get('recall', 0):.3f}")
    n_feats = len(getattr(model_dict.get("hgbt_model"), "feature_names_in_", []))
    st.sidebar.caption(f"IF + HistGradientBoosting · {n_feats} features")
else:
    st.sidebar.error("No model found — run train.py first.")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("Debit Card Fraud Detection — Capabilities Dashboard")
st.markdown(
    "This dashboard runs the **best registered fraud model** against freshly generated "
    "debit card transactions with known fraud injected, so you can see exactly how well "
    "it separates fraud from legitimate activity — and where it struggles."
)

if model_dict is None:
    st.error("No trained model found in the Model Registry. Run `python3 train.py` first.")
    st.stop()

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if generate_btn:
    with st.spinner(f"Generating {n_transactions:,} transactions ({fraud_pct}% fraud cards)..."):
        t0 = time.time()
        batch = generate_batch(n_transactions, fraud_pct, seed=int(seed))
        gen_time = time.time() - t0

    derived_df = batch["derived_df"]
    trans_df = batch["trans_df"]
    fraud_overlay = batch["fraud_overlay"]

    with st.spinner("Scoring with the IF + HGBT model..."):
        t0 = time.time()
        X_pd, y_true = build_features(derived_df, trans_df)
        fraud_proba, anomaly_scores = score(model_dict, X_pd)
        score_time = time.time() - t0

    y_true = y_true.values if hasattr(y_true, "values") else np.asarray(y_true)
    n_total = len(fraud_proba)
    n_actual_fraud = int(y_true.sum())

    st.caption(
        f"Generated {n_total:,} txns in {gen_time:.1f}s · scored in {score_time:.2f}s "
        f"({n_total / max(score_time, 1e-6):,.0f} txns/s)"
    )

    # --- Threshold control ---
    default_thr = best_f1_threshold(y_true, fraud_proba)
    st.markdown("#### Decision threshold")
    tcol1, tcol2 = st.columns([3, 1])
    threshold = tcol1.slider(
        "Flag a transaction as fraud when its probability ≥ threshold",
        0.0, 1.0, float(round(default_thr, 3)), step=0.005,
    )
    tcol2.metric("F1-optimal", f"{default_thr:.3f}")
    y_pred = (fraud_proba >= threshold).astype(int)

    # --- Headline metrics ---
    st.subheader("Performance at the selected threshold")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Transactions", f"{n_total:,}")
    k2.metric("Flagged fraud", f"{int(y_pred.sum()):,}", delta=f"{100*y_pred.mean():.2f}%")
    k3.metric("Actual fraud", f"{n_actual_fraud:,}", delta=f"{100*n_actual_fraud/n_total:.2f}%")
    if n_actual_fraud > 0:
        k4.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.3f}")
        k5.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.3f}")
    else:
        k4.metric("Precision", "N/A")
        k5.metric("Recall", "N/A")

    if n_actual_fraud > 0:
        r1, r2, r3 = st.columns(3)
        r1.metric("F1 score", f"{f1_score(y_true, y_pred, zero_division=0):.3f}")
        try:
            r2.metric("ROC AUC", f"{roc_auc_score(y_true, fraud_proba):.3f}")
            r3.metric("Avg precision", f"{average_precision_score(y_true, fraud_proba):.3f}")
        except ValueError:
            pass

    # --- Charts ---
    st.subheader("How well does the model separate fraud?")
    cc1, cc2 = st.columns(2)

    with cc1:
        fig, ax = plt.subplots(figsize=(7, 4))
        legit = fraud_proba[y_true == 0]
        fraud = fraud_proba[y_true == 1]
        if len(legit):
            ax.hist(legit, bins=50, alpha=0.7, label="Legitimate", color="steelblue", density=True)
        if len(fraud):
            ax.hist(fraud, bins=50, alpha=0.7, label="Fraud", color="salmon", density=True)
        ax.axvline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.3f})")
        ax.set_xlabel("Fraud probability")
        ax.set_ylabel("Density")
        ax.set_title("Score distribution by ground truth")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with cc2:
        if n_actual_fraud > 0:
            fig, ax = plt.subplots(figsize=(6, 4))
            cm = confusion_matrix(y_true, y_pred)
            im = ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                            fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["Legit", "Fraud"]); ax.set_yticklabels(["Legit", "Fraud"])
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            ax.set_title("Confusion matrix")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("No fraud injected — set the fraud rate above 0% to see detection metrics.")

    # --- ROC + PR curves ---
    if n_actual_fraud > 0:
        pc1, pc2 = st.columns(2)
        with pc1:
            fpr, tpr, _ = roc_curve(y_true, fraud_proba)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC={roc_auc_score(y_true, fraud_proba):.3f}")
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
            ax.set_title("ROC curve"); ax.legend()
            plt.tight_layout(); st.pyplot(fig); plt.close()
        with pc2:
            prec, rec, _ = precision_recall_curve(y_true, fraud_proba)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(rec, prec, color="darkorange", lw=2,
                    label=f"AP={average_precision_score(y_true, fraud_proba):.3f}")
            ax.axhline(n_actual_fraud / n_total, color="gray", linestyle="--", lw=1, label="Base rate")
            ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
            ax.set_title("Precision-Recall curve"); ax.legend()
            plt.tight_layout(); st.pyplot(fig); plt.close()

    # --- Per-scheme detection ---
    if fraud_overlay is not None and fraud_overlay["is_fraud"].sum() > 0:
        st.subheader("Detection rate by fraud scheme")
        scheme_arr = fraud_overlay["scheme"]
        rows = []
        for scheme in FraudScheme:
            mask = scheme_arr == scheme.value
            idx = np.where(mask)[0]
            idx = idx[idx < len(y_pred)]
            if len(idx) == 0:
                continue
            detected = int(y_pred[idx].sum())
            rows.append({
                "Fraud scheme": scheme.value.replace("_", " ").title(),
                "Fraud txns": len(idx),
                "Detected": detected,
                "Detection rate": detected / len(idx),
            })
        if rows:
            sdf = pd.DataFrame(rows).sort_values("Detection rate", ascending=False)
            st.dataframe(
                sdf, use_container_width=True, hide_index=True,
                column_config={
                    "Detection rate": st.column_config.ProgressColumn(
                        "Detection rate", format="%.0f%%", min_value=0, max_value=1,
                    ),
                },
            )

    # --- Riskiest transactions ---
    st.subheader("Transaction-level scores")
    table = pd.DataFrame({
        "trans_id": derived_df.get_column("trans_id").to_list()[:n_total],
        "crd_num": trans_df.get_column("crd_num").to_list()[:n_total],
        "amount": trans_df.get_column("trans_amt").to_list()[:n_total],
        "fraud_probability": fraud_proba,
        "predicted": np.where(y_pred == 1, "FRAUD", "Legit"),
        "actual": np.where(y_true == 1, "FRAUD", "Legit"),
    })
    table["outcome"] = np.select(
        [(table.predicted == "FRAUD") & (table.actual == "FRAUD"),
         (table.predicted == "FRAUD") & (table.actual == "Legit"),
         (table.predicted == "Legit") & (table.actual == "FRAUD")],
        ["true positive", "false positive", "missed (false negative)"],
        default="true negative",
    )

    fcol1, fcol2 = st.columns(2)
    view = fcol1.selectbox("Show", ["All", "Flagged fraud", "Actual fraud", "Misclassified"])
    n_show = fcol2.slider("Rows", 20, 500, 100, step=20)

    filtered = table
    if view == "Flagged fraud":
        filtered = table[table.predicted == "FRAUD"]
    elif view == "Actual fraud":
        filtered = table[table.actual == "FRAUD"]
    elif view == "Misclassified":
        filtered = table[table.predicted != table.actual]

    filtered = filtered.sort_values("fraud_probability", ascending=False).head(n_show)
    st.dataframe(
        filtered, use_container_width=True, hide_index=True,
        column_config={
            "fraud_probability": st.column_config.ProgressColumn(
                "Fraud prob", format="%.3f", min_value=0, max_value=1),
            "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
        },
    )

else:
    st.info("Set the batch parameters in the sidebar, then click **Generate & Score**.")
    st.markdown(
        """
        ### What this demonstrates
        1. **Generate** — synthetic debit card authorizations using the same logic as the
           training pipeline, with realistic fraud schemes injected (velocity spikes, card
           testing, geo/channel inconsistency, amount/time anomalies, high decline ratios).
        2. **Engineer** — the exact feature set the model was trained on (risk-score
           interactions, rolling-window velocity, missingness flags for sparse aggregates, ...).
        3. **Score** — the IF + HistGradientBoosting model produces a fraud probability per
           transaction; an adjustable threshold turns it into a flag.
        4. **Evaluate** — predictions are compared to the injected ground truth to show
           precision, recall, F1, ROC/PR curves, and per-scheme detection rates.
        """
    )
