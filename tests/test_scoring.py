import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src" / "utils", ROOT / "src" / "inference"):
    sys.path.insert(0, str(directory))

from scoring import best_f1_threshold, build_features, score
from synth_utils import generate_batch


def test_generated_batch_can_be_scored_with_trained_models():
    from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest

    batch = generate_batch(300, fraud_pct=10, seed=7)
    features, labels = build_features(batch["derived_df"], batch["trans_df"])

    if_model = IsolationForest(n_estimators=10, random_state=7).fit(features)
    hgbt = HistGradientBoostingClassifier(max_iter=5, random_state=7).fit(
        features, labels
    )
    probabilities, anomaly_scores = score(
        {"if_model": if_model, "hgbt_model": hgbt}, features
    )

    assert len(probabilities) == len(labels) == 300
    assert len(anomaly_scores) == 300
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_best_f1_threshold_handles_no_positive_labels():
    labels = np.zeros(3, dtype=int)
    assert best_f1_threshold(labels, np.array([0.1, 0.2, 0.3])) == 0.5
