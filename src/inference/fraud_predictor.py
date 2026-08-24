"""
KServe predictor for the fraud_isolation_forest model.

Loads the {"if_model", "hgbt_model"} artifact train.py registers and scores
incoming feature rows. When the supervised HGBT stacker is present it wins;
otherwise the Isolation Forest decision function alone drives the decision.
"""

import json
import os

import joblib
import numpy as np


class Predict(object):
    def __init__(self):
        model_dir = os.environ["MODEL_FILES_PATH"]
        artifact = joblib.load(os.path.join(model_dir, "isolation_forest_model.pkl"))
        self.if_model = artifact["if_model"]
        self.hgbt_model = artifact.get("hgbt_model")
        with open(os.path.join(model_dir, "feature_list.json")) as f:
            self.features = json.load(f)["features"]
        print(
            f"fraud predictor ready: {len(self.features)} features, "
            f"stacker={'hgbt' if self.hgbt_model is not None else 'none'}"
        )

    def predict(self, inputs):
        rows = np.asarray(inputs, dtype=float)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        anomaly_scores = self.if_model.decision_function(rows)
        if self.hgbt_model is not None:
            fraud_probability = self.hgbt_model.predict_proba(rows)[:, 1]
            flags = (fraud_probability >= 0.5).astype(int)
        else:
            fraud_probability = -anomaly_scores
            flags = (self.if_model.predict(rows) == -1).astype(int)
        return [
            {
                "fraud": int(flag),
                "fraud_probability": float(probability),
                "anomaly_score": float(score),
            }
            for flag, probability, score in zip(flags, fraud_probability, anomaly_scores)
        ]
