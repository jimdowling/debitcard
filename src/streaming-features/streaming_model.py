"""Training and inference helpers for the streaming fraud example."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


MODEL_NAME = "debitcard_streaming_isolation_forest"
MODEL_FILENAME = "streaming_model.pkl"
FEATURE_COLUMNS = (
    "txn_cnt",
    "approved_cnt",
    "declined_cnt",
    "decline_ratio",
    "queued_cnt",
    "amt_sum",
    "amt_avg",
    "amt_stddev",
    "amt_max",
    "amt_min",
    "declined_amt",
    "cash_vel_sum",
    "distinct_merchants",
    "distinct_regions",
    "distinct_entry_modes",
    "max_travel_dist",
    "high_risk_cnt",
    "avg_falcon",
    "max_falcon",
    "avg_vaa",
    "max_vaa",
)


def prepare_features(frame: pd.DataFrame, medians: dict[str, float] | None = None):
    features = frame.reindex(columns=FEATURE_COLUMNS).apply(
        pd.to_numeric, errors="coerce"
    )
    features = features.replace([np.inf, -np.inf], np.nan)

    if medians is None:
        median_series = features.median().fillna(0.0)
        medians = {name: float(median_series[name]) for name in FEATURE_COLUMNS}
    else:
        medians = {name: float(medians.get(name, 0.0)) for name in FEATURE_COLUMNS}

    features = features.fillna(pd.Series(medians)).fillna(0.0).astype(float)
    return features, medians


def train_streaming_model(
    frame: pd.DataFrame,
    contamination: float = 0.02,
    random_state: int = 42,
):
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5")
    if len(frame) < 50:
        raise ValueError("at least 50 aggregate rows are required to train the model")

    features, medians = prepare_features(frame)
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    ).fit(features)
    anomaly_scores = -model.decision_function(features)
    calibration_low = float(np.quantile(anomaly_scores, 0.05))
    calibration_high = float(np.quantile(anomaly_scores, 0.99))
    if calibration_high <= calibration_low:
        calibration_high = calibration_low + 1.0

    return {
        "model": model,
        "feature_names": list(FEATURE_COLUMNS),
        "medians": medians,
        "calibration_low": calibration_low,
        "calibration_high": calibration_high,
        "contamination": contamination,
        "training_rows": len(features),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }


def score_streaming_model(artifact: dict, frame: pd.DataFrame):
    required = {
        "model",
        "feature_names",
        "medians",
        "calibration_low",
        "calibration_high",
    }
    missing = required.difference(artifact)
    if missing:
        raise ValueError(f"streaming model artifact is missing: {sorted(missing)}")
    if artifact["feature_names"] != list(FEATURE_COLUMNS):
        raise ValueError("streaming model feature schema does not match this application")

    features, _ = prepare_features(frame, artifact["medians"])
    model = artifact["model"]
    anomaly_scores = -model.decision_function(features)
    scale = artifact["calibration_high"] - artifact["calibration_low"]
    risk_scores = np.clip(
        (anomaly_scores - artifact["calibration_low"]) / scale,
        0.0,
        1.0,
    )
    model_flags = model.predict(features) == -1
    return risk_scores, model_flags, anomaly_scores


def default_risk_threshold(artifact: dict) -> float:
    scale = artifact["calibration_high"] - artifact["calibration_low"]
    return float(np.clip(-artifact["calibration_low"] / scale, 0.0, 1.0))
