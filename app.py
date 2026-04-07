"""
Fraud Scoring Dashboard — Streamlit app for Hopsworks.

Generates synthetic debit card transactions, scores them with the best
trained Isolation Forest + HGBT model, and visualizes results.
"""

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
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from synth_utils import (
    FraudScheme,
    generate_batch,
    prepare_model_input,
    score_batch,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Fraud Scoring Dashboard",
    page_icon="\U0001F6E1",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Cached model loading
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model from Hopsworks...")
def load_model():
    """Download the best fraud_isolation_forest model by F1 score."""
    project = hopsworks.login()
    mr = project.get_model_registry()
    best = mr.get_best_model("fraud_isolation_forest", metric="f1", direction="max")
    if best is None:
        return None, None
    model_dir = best.download()
    pkl_path = os.path.join(model_dir, "isolation_forest_model.pkl")
    model_dict = joblib.load(pkl_path)
    return model_dict, best


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("Fraud Scoring Dashboard")
st.sidebar.markdown("---")

n_transactions = st.sidebar.slider(
    "Number of Transactions",
    min_value=100,
    max_value=10_000,
    value=1_000,
    step=100,
    help="How many synthetic debit card transactions to generate.",
)

fraud_pct = st.sidebar.slider(
    "Fraud Card Rate (%)",
    min_value=0,
    max_value=50,
    value=5,
    step=1,
    help="Percentage of unique cards that will have fraud patterns injected. "
         "The actual fraud transaction rate will depend on how many transactions "
         "each fraud card has.",
)

seed = st.sidebar.number_input(
    "Random Seed",
    min_value=0,
    max_value=999999,
    value=42,
    help="Set for reproducible results. Change for a different random batch.",
)

generate_btn = st.sidebar.button(
    "Generate & Score",
    type="primary",
    use_container_width=True,
)

# Model info in sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("Model Info")

model_dict, model_meta = load_model()

if model_meta is not None:
    metrics = model_meta.training_metrics or {}
    st.sidebar.metric("Model Version", model_meta.version)
    st.sidebar.metric("F1 Score", f"{metrics.get('f1', 0):.4f}")
    col_a, col_b = st.sidebar.columns(2)
    col_a.metric("Precision", f"{metrics.get('precision', 0):.4f}")
    col_b.metric("Recall", f"{metrics.get('recall', 0):.4f}")
    if "roc_auc" in metrics:
        st.sidebar.metric("ROC AUC", f"{metrics.get('roc_auc', 0):.4f}")
else:
    st.sidebar.error("No model found. Train a model first (run train.py).")

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.title("Debit Card Fraud Scoring Dashboard")
st.markdown(
    "Generate batches of synthetic debit card transactions, score them with "
    "the trained Isolation Forest + HGBT model, and compare predictions against "
    "injected ground truth fraud labels."
)

if model_dict is None:
    st.error(
        "No trained model found in the Hopsworks Model Registry. "
        "Please run `python3 train.py` first."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Generate & Score
# ---------------------------------------------------------------------------

if generate_btn:
    # --- Step 1: Generate ---
    with st.spinner(f"Generating {n_transactions:,} transactions ({fraud_pct}% fraud cards)..."):
        t0 = time.time()
        batch = generate_batch(n_transactions, fraud_pct, seed=int(seed))
        gen_time = time.time() - t0

    derived_df = batch["derived_df"]
    trans_df = batch["trans_df"]
    fraud_overlay = batch["fraud_overlay"]

    # --- Step 2: Prepare & Score ---
    with st.spinner("Scoring with IF+HGBT model..."):
        t0 = time.time()
        X_pd, ground_truth = prepare_model_input(derived_df, trans_df)
        scoring = score_batch(model_dict, X_pd, ground_truth)
        score_time = time.time() - t0

    results_df = scoring["results_df"]
    y_pred = scoring["y_pred"]
    y_true = scoring["y_true"]

    # =====================================================================
    # Display Results
    # =====================================================================

    # --- Timing ---
    st.caption(
        f"Generated in {gen_time:.1f}s | Scored in {score_time:.1f}s | "
        f"Threshold: {scoring['threshold']:.4f}"
    )

    # --- Summary Metrics ---
    st.subheader("Summary")
    n_total = len(results_df)
    n_pred_fraud = int(y_pred.sum())
    n_actual_fraud = int(y_true.sum())
    n_correct = int((y_pred == y_true).sum())

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Total Transactions", f"{n_total:,}")
    mc2.metric("Predicted Fraud", f"{n_pred_fraud:,}", delta=f"{100*n_pred_fraud/n_total:.1f}%")
    mc3.metric("Actual Fraud", f"{n_actual_fraud:,}", delta=f"{100*n_actual_fraud/n_total:.1f}%")
    if n_actual_fraud > 0:
        mc4.metric("F1 Score", f"{f1_score(y_true, y_pred, zero_division=0):.4f}")
        mc5.metric("Accuracy", f"{100*n_correct/n_total:.1f}%")
    else:
        mc4.metric("F1 Score", "N/A (no fraud)")
        mc5.metric("Accuracy", f"{100*n_correct/n_total:.1f}%")

    # --- Precision / Recall / AUC ---
    if n_actual_fraud > 0:
        det1, det2, det3 = st.columns(3)
        det1.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.4f}")
        det2.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.4f}")
        try:
            auc_val = roc_auc_score(y_true, scoring["fraud_proba"])
            det3.metric("ROC AUC", f"{auc_val:.4f}")
        except ValueError:
            det3.metric("ROC AUC", "N/A")

    # --- Charts row ---
    st.subheader("Score Distribution")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        normal_scores = results_df.loc[results_df["actual_fraud"] == 0, "fraud_probability"]
        fraud_scores = results_df.loc[results_df["actual_fraud"] == 1, "fraud_probability"]
        if len(normal_scores) > 0:
            ax.hist(normal_scores, bins=50, alpha=0.7, label="Legit", color="steelblue", density=True)
        if len(fraud_scores) > 0:
            ax.hist(fraud_scores, bins=50, alpha=0.7, label="Fraud", color="salmon", density=True)
        ax.axvline(scoring["threshold"], color="red", linestyle="--", linewidth=1.5,
                    label=f"Threshold ({scoring['threshold']:.3f})")
        ax.set_xlabel("Fraud Probability Score")
        ax.set_ylabel("Density")
        ax.set_title("Score Distribution by Ground Truth")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with chart_col2:
        if n_actual_fraud > 0:
            fig, ax = plt.subplots(figsize=(6, 4))
            cm = confusion_matrix(y_true, y_pred)
            im = ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                            fontsize=14, color="white" if cm[i, j] > cm.max()/2 else "black")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Normal", "Fraud"])
            ax.set_yticklabels(["Normal", "Fraud"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title("Confusion Matrix")
            plt.colorbar(im, ax=ax)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("No fraud injected — confusion matrix not applicable.")

    # --- Fraud scheme breakdown ---
    if fraud_overlay is not None and fraud_overlay["is_fraud"].sum() > 0:
        st.subheader("Fraud Scheme Breakdown")
        scheme_arr = fraud_overlay["scheme"]
        is_fraud_arr = fraud_overlay["is_fraud"]

        # Build scheme-level stats: how many of each scheme, and detection rate
        scheme_data = []
        for scheme in FraudScheme:
            mask = scheme_arr == scheme.value
            n_scheme = int(mask.sum())
            if n_scheme == 0:
                continue
            # Map overlay indices to results_df rows (they're aligned by position)
            # The derived_df may have fewer rows due to dedup, but overlay is same length as n_transactions
            scheme_indices = np.where(mask)[0]
            # Only count indices within bounds of results
            valid_idx = scheme_indices[scheme_indices < len(y_pred)]
            n_detected = int(y_pred[valid_idx].sum()) if len(valid_idx) > 0 else 0
            detection_rate = n_detected / len(valid_idx) if len(valid_idx) > 0 else 0.0
            scheme_data.append({
                "Scheme": scheme.value.replace("_", " ").title(),
                "Fraud Txns": n_scheme,
                "Detected": n_detected,
                "Detection Rate": f"{detection_rate:.0%}",
            })

        if scheme_data:
            st.dataframe(
                pd.DataFrame(scheme_data),
                use_container_width=True,
                hide_index=True,
            )

    # --- Transaction detail table ---
    st.subheader("Transaction Details")

    # Build display table
    display_df = results_df.copy()
    display_df.insert(0, "trans_id", derived_df.get_column("trans_id").to_list()[:len(display_df)])
    display_df.insert(1, "trans_amt", trans_df.get_column("trans_amt").to_list()[:len(display_df)])
    display_df.insert(2, "crd_num", trans_df.get_column("crd_num").to_list()[:len(display_df)])
    display_df["predicted_fraud"] = display_df["predicted_fraud"].map({0: "Normal", 1: "FRAUD"})
    display_df["actual_fraud"] = display_df["actual_fraud"].map({0: "Normal", 1: "FRAUD"})
    display_df["correct"] = display_df["predicted_fraud"] == display_df["actual_fraud"]

    # Filters
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        show_filter = st.selectbox(
            "Show", ["All", "Predicted Fraud Only", "Actual Fraud Only", "Misclassified Only"]
        )
    with filter_col2:
        sort_by = st.selectbox("Sort by", ["fraud_probability", "anomaly_score", "trans_amt", "trans_id"])

    filtered = display_df.copy()
    if show_filter == "Predicted Fraud Only":
        filtered = filtered[filtered["predicted_fraud"] == "FRAUD"]
    elif show_filter == "Actual Fraud Only":
        filtered = filtered[filtered["actual_fraud"] == "FRAUD"]
    elif show_filter == "Misclassified Only":
        filtered = filtered[~filtered["correct"]]

    ascending = sort_by in ["anomaly_score"]  # lower anomaly score = more anomalous
    filtered = filtered.sort_values(sort_by, ascending=ascending)

    st.dataframe(
        filtered.drop(columns=["correct"]).head(500),
        use_container_width=True,
        hide_index=True,
        column_config={
            "fraud_probability": st.column_config.ProgressColumn(
                "Fraud Prob", format="%.3f", min_value=0, max_value=1,
            ),
            "trans_amt": st.column_config.NumberColumn("Amount ($)", format="$%.2f"),
        },
    )

    if len(filtered) > 500:
        st.caption(f"Showing first 500 of {len(filtered):,} rows.")

else:
    # Welcome state
    st.info(
        "Configure the batch parameters in the sidebar, then click "
        "**Generate & Score** to create and evaluate synthetic transactions."
    )

    st.markdown("### How it works")
    st.markdown("""
1. **Generate** — Creates synthetic debit card transactions using the same generation
   logic as the training pipeline, with realistic fraud schemes (velocity spikes,
   card testing, geographic anomalies, etc.)

2. **Compute Features** — Derives 37 engineered features (rolling windows, risk scores,
   channel flags, cross-table ratios) matching the training feature view.

3. **Score** — Runs the IF+HGBT hybrid model to produce fraud probability scores,
   then applies an optimized threshold to classify each transaction.

4. **Evaluate** — Compares model predictions against the injected ground truth
   fraud labels to measure precision, recall, and F1.
""")
