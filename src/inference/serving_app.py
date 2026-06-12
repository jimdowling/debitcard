"""
Debit Card Fraud Detection — Online Serving Demo (Streamlit, Hopsworks).

Unlike app.py (which downloads the model and scores in-process), this app calls
the **deployed KServe endpoint** (`fraudifserving`) via `deployment.predict(...)`
and instruments the **round-trip prediction latency in milliseconds**.

Three ways to drive the served model:
  1. Single transaction — tune the key risk features and score one authorization;
     see the fraud probability and the per-call latency.
  2. Latency benchmark — fire the same request N times and chart the latency
     distribution (min / median / p95 / mean, in ms).
  3. Batch — generate synthetic transactions with injected fraud, score the whole
     batch through the endpoint, and report total + per-transaction latency
     alongside accuracy vs the injected ground truth.

The deployment takes *passed* feature vectors (the source feature groups are
offline-only), and its predictor reindexes each row to the model's own feature
set — so partial rows are valid and omitted features default to 0.
"""

# --- make sibling src/ dirs importable so `synth_utils` resolves whether the
#     app runs from the repo locally or from its HopsFS directory when served. ---
import os as _os, sys as _sys
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("utils", "batch-features", "streaming-features", "train", "inference"):
    _p = _os.path.join(_SRC, _d)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import math
import time

import hopsworks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_score, recall_score, f1_score

from synth_utils import (
    DERIVED_FEATURES,
    IMPUTE_FEATURES,
    TIME_CAP,
    TRANS_FEATURES,
    FraudScheme,
    generate_batch,
)

DEPLOYMENT_NAME = "fraudifserving"


# ---------------------------------------------------------------------------
# Serving helpers (no Streamlit — importable/testable on their own)
# ---------------------------------------------------------------------------

def connect_deployment(name=DEPLOYMENT_NAME):
    """Return (deployment, model_metadata) for the served fraud model."""
    project = hopsworks.login()
    ms = project.get_model_serving()
    dep = ms.get_deployment(name)
    return dep


def call_endpoint(dep, rows):
    """POST `rows` to the endpoint and time the round trip.

    Returns (payload, latency_ms) where payload is the predictor's response dict
    (unwrapped from KServe's {"predictions": ...} envelope)."""
    t0 = time.perf_counter()
    resp = dep.predict(inputs=rows)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    payload = resp.get("predictions", resp) if isinstance(resp, dict) else resp
    return payload, latency_ms


def benchmark(dep, rows, repeats=20):
    """Call the endpoint `repeats` times; return a list of per-call latencies (ms)."""
    latencies = []
    for _ in range(repeats):
        _, ms = call_endpoint(dep, rows)
        latencies.append(ms)
    return latencies


def build_single_row(amount, vaa, falcon, txn1h, txn6h, spend_ratio, max_amt_ratio,
                      cash_vel_ratio, regions, cvv_mismatch, queued, night, ecom,
                      new_merch, chan_switch):
    """Build one feature dict from the user-facing controls. Engineered features
    (log amount, risk-score product, high-risk flag) are derived here so the row
    is consistent with how the training pipeline computed them; every other
    model feature defaults to 0 via the predictor's reindex."""
    return {
        "trans_amt_log": math.log1p(max(amount, 0.0)),
        "vaa_adv_auth_risk_scr": float(vaa),
        "trans_curr_frd_falcon_scr": float(falcon),
        "risk_score_product": vaa * falcon / 1_000_000.0,
        "high_risk_score_flag": int(vaa > 500 or falcon > 500),
        "txn_count_1hr": int(txn1h),
        "txn_count_6hr": int(txn6h),
        "curr_spend_ratio": float(spend_ratio),
        "max_amt_ratio_24hr": float(max_amt_ratio),
        "amt_to_cash_vel_ratio": float(cash_vel_ratio),
        "distinct_auth_regions_7d": int(regions),
        "cvv_mismatch": int(cvv_mismatch),
        "is_queued": int(queued),
        "is_night_txn": int(night),
        "is_ecommerce": int(ecom),
        "new_merchant_flag": int(new_merch),
        "channel_switch_flag": int(chan_switch),
    }


def build_features(derived_df, trans_df):
    """Reconstruct the model's training-time features from a generated batch
    (mirrors train.py / app.py). Returns (rows, y_true) where rows is a list of
    feature dicts ready to POST and y_true is the injected fraud label array."""
    feature_cols = [c for c in DERIVED_FEATURES if c in derived_df.columns]
    X = derived_df.select(["trans_id"] + feature_cols)
    raw_cols = ["trans_id"] + [c for c in TRANS_FEATURES if c in trans_df.columns]
    X = X.join(trans_df.select(raw_cols), on="trans_id", how="left")

    y_true = (
        derived_df.select("final_fraud_flag")
        .get_column("final_fraud_flag")
        .to_pandas()
        .astype(int)
        .values
    )

    X_pd = X.drop("trans_id").to_pandas()
    if "time_since_last_txn_minutes" in X_pd.columns:
        X_pd["time_since_last_txn_minutes"] = X_pd["time_since_last_txn_minutes"].clip(upper=TIME_CAP)
    for col in IMPUTE_FEATURES:
        if col in X_pd.columns:
            X_pd[f"{col}_isnull"] = X_pd[col].isnull().astype(int)
    for col in IMPUTE_FEATURES:
        if col in X_pd.columns:
            X_pd[col] = X_pd[col].fillna(X_pd[col].median())
    X_pd = X_pd.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X_pd.to_dict(orient="records"), y_true


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Fraud — Online Serving Demo", page_icon="⚡", layout="wide")

    @st.cache_resource(show_spinner="Connecting to the fraud model deployment...")
    def _deployment():
        return connect_deployment()

    st.sidebar.title("⚡ Online Serving")
    st.sidebar.caption(f"Calling deployment `{DEPLOYMENT_NAME}` via KServe")

    try:
        dep = _deployment()
    except Exception as exc:
        st.error(f"Could not connect to the deployment: {exc}")
        st.stop()

    if dep is None:
        st.error(f"Deployment `{DEPLOYMENT_NAME}` not found. Run `deploy_model.py` first.")
        st.stop()

    # Deployment status in the sidebar
    try:
        running = dep.is_running()
        st.sidebar.metric("Status", "Running" if running else "Not running")
        st.sidebar.caption(f"Inference URL:\n{dep.get_inference_url()}")
    except Exception:
        running = True
    if not running:
        st.sidebar.warning("Deployment is not running — start it to score.")

    st.title("Debit Card Fraud Detection — Online Serving Demo")
    st.markdown(
        "Score debit card authorizations against the **deployed model endpoint** and "
        "watch the **prediction latency in milliseconds**. Every prediction here is a "
        "real HTTP round trip to the KServe deployment."
    )

    mode = st.sidebar.radio("Mode", ["Single transaction", "Latency benchmark", "Batch"])

    # -------------------------------------------------------------------
    # Mode 1: Single transaction
    # -------------------------------------------------------------------
    if mode == "Single transaction":
        st.subheader("Score a single transaction")
        c1, c2, c3 = st.columns(3)
        with c1:
            amount = st.number_input("Transaction amount ($)", 0.0, 50_000.0, 120.0, step=10.0)
            vaa = st.slider("VAA auth risk score", 0, 999, 50)
            falcon = st.slider("Falcon fraud score", 0, 999, 60)
            regions = st.slider("Distinct auth regions (7d)", 0, 10, 1)
        with c2:
            txn1h = st.slider("Txns in last 1h", 0, 50, 1)
            txn6h = st.slider("Txns in last 6h", 0, 80, 2)
            spend_ratio = st.slider("Current spend ratio", 0.0, 20.0, 1.0, step=0.5)
            max_amt_ratio = st.slider("Max amount ratio (24h)", 0.0, 20.0, 1.0, step=0.5)
            cash_vel_ratio = st.slider("Amount / cash velocity", 0.0, 20.0, 0.5, step=0.5)
        with c3:
            cvv_mismatch = st.checkbox("CVV mismatch")
            queued = st.checkbox("Queued for review")
            night = st.checkbox("Night transaction (midnight-6am)")
            ecom = st.checkbox("E-commerce")
            new_merch = st.checkbox("New merchant for card")
            chan_switch = st.checkbox("Channel switch vs last txn")

        if st.button("Score transaction", type="primary", use_container_width=True):
            row = build_single_row(amount, vaa, falcon, txn1h, txn6h, spend_ratio,
                                    max_amt_ratio, cash_vel_ratio, regions, cvv_mismatch,
                                    queued, night, ecom, new_merch, chan_switch)
            payload, latency_ms = call_endpoint(dep, [row])
            proba = payload.get("fraud_probability", [None])[0]
            pred = payload.get("predicted_fraud", [None])[0]
            anomaly = payload.get("anomaly_score", [None])[0]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Prediction latency", f"{latency_ms:.1f} ms")
            m2.metric("Fraud probability", f"{proba:.4f}" if proba is not None else "—")
            m3.metric("Decision", "FRAUD" if pred == 1 else "Legit")
            m4.metric("IF anomaly score", f"{anomaly:.3f}" if anomaly is not None else "—")

            if proba is not None:
                st.progress(min(max(float(proba), 0.0), 1.0), text=f"Fraud probability {proba:.1%}")
            st.caption("Latency is the full client→endpoint→client round trip, including network.")

    # -------------------------------------------------------------------
    # Mode 2: Latency benchmark
    # -------------------------------------------------------------------
    elif mode == "Latency benchmark":
        st.subheader("Prediction latency benchmark")
        st.markdown("Fire the same request repeatedly and measure the per-call latency.")
        bc1, bc2 = st.columns(2)
        repeats = bc1.slider("Number of calls", 5, 200, 50, step=5)
        batch_size = bc2.slider("Rows per call", 1, 500, 1, step=1,
                                help="Transactions sent in each request (tests batch latency).")

        if st.button("Run benchmark", type="primary", use_container_width=True):
            # A representative high-signal row, replicated to the requested batch size.
            row = build_single_row(900.0, 850, 900, 18, 30, 12.0, 9.0, 8.0, 5,
                                    True, True, True, True, True, True)
            rows = [row] * batch_size

            with st.spinner(f"Sending {repeats} requests of {batch_size} row(s)..."):
                # one warm-up call (excluded) to avoid first-call cost skew
                call_endpoint(dep, rows)
                latencies = benchmark(dep, rows, repeats=repeats)

            arr = np.array(latencies)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Min", f"{arr.min():.1f} ms")
            k2.metric("Median (p50)", f"{np.percentile(arr, 50):.1f} ms")
            k3.metric("p95", f"{np.percentile(arr, 95):.1f} ms")
            k4.metric("Mean", f"{arr.mean():.1f} ms")

            if batch_size > 1:
                st.caption(f"Per-transaction at the median: "
                           f"{np.percentile(arr, 50) / batch_size:.2f} ms/txn "
                           f"({batch_size / (np.percentile(arr, 50) / 1000):,.0f} txns/s).")

            fig, ax = plt.subplots(figsize=(9, 3.5))
            ax.hist(arr, bins=min(30, repeats), color="mediumseagreen", alpha=0.85)
            ax.axvline(np.percentile(arr, 50), color="black", linestyle="--", lw=1.5, label="p50")
            ax.axvline(np.percentile(arr, 95), color="red", linestyle="--", lw=1.5, label="p95")
            ax.set_xlabel("Latency (ms)"); ax.set_ylabel("Calls"); ax.legend()
            ax.set_title(f"Latency distribution over {repeats} calls")
            plt.tight_layout(); st.pyplot(fig); plt.close()

            st.line_chart(pd.DataFrame({"latency_ms": latencies}))

    # -------------------------------------------------------------------
    # Mode 3: Batch
    # -------------------------------------------------------------------
    else:
        st.subheader("Score a synthetic batch through the endpoint")
        gc1, gc2, gc3 = st.columns(3)
        n = gc1.slider("Transactions", 200, 5_000, 1_000, step=200)
        fraud_pct = gc2.slider("Fraud card rate (%)", 0, 40, 10, step=1)
        seed = gc3.number_input("Random seed", 0, 999_999, 42)

        if st.button("Generate & score batch", type="primary", use_container_width=True):
            with st.spinner(f"Generating {n:,} transactions..."):
                batch = generate_batch(int(n), int(fraud_pct), seed=int(seed))
                rows, y_true = build_features(batch["derived_df"], batch["trans_df"])

            with st.spinner("Scoring batch through the endpoint..."):
                payload, latency_ms = call_endpoint(dep, rows)

            proba = np.array(payload.get("fraud_probability", []))
            pred = np.array(payload.get("predicted_fraud", []))
            n_scored = len(proba)

            l1, l2, l3, l4 = st.columns(4)
            l1.metric("Total latency", f"{latency_ms:.0f} ms")
            l2.metric("Per transaction", f"{latency_ms / max(n_scored, 1):.3f} ms")
            l3.metric("Throughput", f"{n_scored / (latency_ms / 1000):,.0f} txns/s")
            l4.metric("Transactions scored", f"{n_scored:,}")

            n_fraud = int(y_true.sum())
            if n_fraud > 0 and len(pred) == len(y_true):
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Actual fraud", f"{n_fraud:,}")
                p2.metric("Precision", f"{precision_score(y_true, pred, zero_division=0):.3f}")
                p3.metric("Recall", f"{recall_score(y_true, pred, zero_division=0):.3f}")
                p4.metric("F1", f"{f1_score(y_true, pred, zero_division=0):.3f}")

            table = pd.DataFrame({
                "amount": batch["trans_df"].get_column("trans_amt").to_list()[:n_scored],
                "fraud_probability": proba,
                "predicted": np.where(pred == 1, "FRAUD", "Legit") if len(pred) else [],
                "actual": np.where(y_true[:n_scored] == 1, "FRAUD", "Legit"),
            }).sort_values("fraud_probability", ascending=False).head(200)
            st.dataframe(
                table, use_container_width=True, hide_index=True,
                column_config={
                    "fraud_probability": st.column_config.ProgressColumn(
                        "Fraud prob", format="%.3f", min_value=0, max_value=1),
                    "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
                },
            )


if __name__ == "__main__":
    main()
