import numpy as np
import pandas as pd
import pytest

from streaming_model import (
    FEATURE_COLUMNS,
    default_risk_threshold,
    score_streaming_model,
    train_streaming_model,
)


def aggregate_frame(rows=200, seed=42):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        rng.gamma(shape=2.0, scale=10.0, size=(rows, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    frame["decline_ratio"] = rng.uniform(0.0, 1.0, rows)
    return frame


def test_streaming_model_trains_and_scores_online_aggregate_shape():
    frame = aggregate_frame()
    artifact = train_streaming_model(frame, contamination=0.05)
    risk_scores, flags, anomaly_scores = score_streaming_model(artifact, frame)

    assert len(risk_scores) == len(flags) == len(anomaly_scores) == len(frame)
    assert np.isfinite(risk_scores).all()
    assert ((risk_scores >= 0.0) & (risk_scores <= 1.0)).all()
    assert 0.0 <= default_risk_threshold(artifact) <= 1.0
    assert flags.sum() > 0


def test_streaming_model_imputes_missing_and_non_finite_values():
    training_frame = aggregate_frame()
    artifact = train_streaming_model(training_frame)
    inference_frame = training_frame.head(3).drop(columns=["max_vaa"]).copy()
    inference_frame.loc[0, "amt_sum"] = np.inf
    inference_frame.loc[1, "amt_avg"] = np.nan

    risk_scores, _, _ = score_streaming_model(artifact, inference_frame)

    assert len(risk_scores) == 3
    assert np.isfinite(risk_scores).all()


@pytest.mark.parametrize("contamination", [0.0, -0.1, 0.51])
def test_streaming_model_rejects_invalid_contamination(contamination):
    with pytest.raises(ValueError, match="contamination"):
        train_streaming_model(aggregate_frame(), contamination=contamination)
