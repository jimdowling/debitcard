"""Live Streamlit dashboard for the debit-card streaming fraud example."""

from pathlib import Path
import sys
import time


SRC = Path(__file__).resolve().parents[1]
streaming_source = str(SRC / "streaming-features")
if streaming_source not in sys.path:
    sys.path.insert(0, streaming_source)

import hopsworks
import joblib
import streamlit as st

from streaming_model import (
    MODEL_FILENAME,
    MODEL_NAME,
    default_risk_threshold,
    score_streaming_model,
)


FEATURE_GROUP_NAME = "card_realtime_aggr_online"

st.set_page_config(
    page_title="Streaming Debit Card Fraud",
    page_icon="\U0001F6E1",
    layout="wide",
)


@st.cache_resource(show_spinner="Connecting to the online feature store...")
def load_resources():
    project = hopsworks.login()
    feature_store = project.get_feature_store()
    feature_group = feature_store.get_feature_group(FEATURE_GROUP_NAME, version=1)
    models = project.get_model_registry().get_models(MODEL_NAME)
    if not models:
        return feature_group, None, None

    latest = max(models, key=lambda model: int(model.version))
    model_directory = Path(latest.download())
    artifact = joblib.load(model_directory / MODEL_FILENAME)
    return feature_group, artifact, latest


feature_group, model_artifact, model_metadata = load_resources()

if feature_group is None:
    st.title("Streaming Debit Card Fraud Detection")
    st.error(
        f"Feature group '{FEATURE_GROUP_NAME}' does not exist. Start the producer "
        "and PySpark streaming aggregation jobs first."
    )
    st.stop()

st.sidebar.title("Streaming fraud")
st.sidebar.caption("Online per-card anomaly detection")
auto_refresh = st.sidebar.checkbox("Auto-refresh", value=True)
refresh_seconds = st.sidebar.slider("Refresh interval (seconds)", 2, 60, 5)

if model_artifact is None:
    st.title("Streaming Debit Card Fraud Detection")
    st.error(
        f"No '{MODEL_NAME}' model is registered. Run "
        "`python3 src/streaming-features/train_streaming_model.py` first."
    )
    st.stop()

model_threshold = default_risk_threshold(model_artifact)
risk_threshold = st.sidebar.slider(
    "Risk threshold",
    min_value=0.0,
    max_value=1.0,
    value=round(model_threshold, 2),
    step=0.01,
)
st.sidebar.metric("Model version", model_metadata.version)
st.sidebar.caption(
    f"Trained on {model_artifact['training_rows']:,} online aggregate rows"
)

st.title("Streaming Debit Card Fraud Detection")
st.markdown(
    "This dashboard reads the latest per-card features produced by the PySpark "
    "Structured Streaming job and scores them with a streaming-specific Isolation "
    "Forest. The original batch fraud application and model are independent."
)


@st.fragment(run_every=f"{refresh_seconds}s" if auto_refresh else None)
def render_live_snapshot():
    st.button("Refresh now", type="primary")

    read_started = time.perf_counter()
    snapshot = feature_group.read(online=True)
    read_seconds = time.perf_counter() - read_started
    if snapshot.empty:
        st.warning(
            f"'{FEATURE_GROUP_NAME}' is empty. Start the producer and streaming "
            "aggregation jobs, then refresh."
        )
        return

    predict_started = time.perf_counter()
    risk_scores, model_flags, anomaly_scores = score_streaming_model(
        model_artifact, snapshot
    )
    prediction_seconds = time.perf_counter() - predict_started
    end_to_end_seconds = read_seconds + prediction_seconds

    scored = snapshot.copy()
    scored["risk_score"] = risk_scores
    scored["model_anomaly"] = model_flags
    scored["anomaly_score"] = anomaly_scores
    scored["flagged"] = scored["risk_score"] >= risk_threshold
    scored = scored.sort_values("risk_score", ascending=False)

    metric_columns = st.columns(6)
    metric_columns[0].metric("Cards scored", f"{len(scored):,}")
    metric_columns[1].metric("Flagged", f"{int(scored['flagged'].sum()):,}")
    metric_columns[2].metric("Online read", f"{read_seconds * 1_000:.1f} ms")
    metric_columns[3].metric(
        "Prediction latency", f"{prediction_seconds * 1_000:.1f} ms"
    )
    metric_columns[4].metric(
        "Per-card latency",
        f"{prediction_seconds * 1_000_000 / len(scored):.1f} \u03bcs",
    )
    metric_columns[5].metric(
        "Read + predict", f"{end_to_end_seconds * 1_000:.1f} ms"
    )

    st.caption(
        f"Prediction throughput: {len(scored) / max(prediction_seconds, 1e-9):,.0f} "
        f"cards/s · model threshold: {model_threshold:.2f} · "
        f"display threshold: {risk_threshold:.2f}"
    )

    flagged = scored[scored["flagged"]]
    st.subheader("Highest-risk cards")
    if flagged.empty:
        st.info("No cards exceed the selected risk threshold.")
        display = scored.head(25)
    else:
        display = flagged.head(100)

    display_columns = [
        "crd_num",
        "window_end",
        "risk_score",
        "txn_cnt",
        "decline_ratio",
        "queued_cnt",
        "high_risk_cnt",
        "max_falcon",
        "max_vaa",
        "max_travel_dist",
    ]
    display = display.reindex(columns=display_columns).copy()
    display["risk_score"] = display["risk_score"].map(lambda value: f"{value:.3f}")
    display["decline_ratio"] = display["decline_ratio"].map(
        lambda value: f"{value:.1%}"
    )
    st.html(display.to_html(index=False, escape=True))

    st.caption(
        "Online-read latency measures the Hopsworks online feature-store query. "
        "Prediction latency measures only model inference over the returned snapshot."
    )


render_live_snapshot()
