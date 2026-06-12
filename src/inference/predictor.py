"""
KServe predictor for the debit card fraud Isolation Forest + HGBT model.

The registered `fraud_isolation_forest` model is a joblib dict
``{"if_model": IsolationForest, "hgbt_model": HistGradientBoostingClassifier}``.
The source feature groups are offline-only, so there is NO online feature
lookup here — the caller passes the engineered feature vector(s) directly in the
request (the same feature set train.py / the Streamlit app build), and this
predictor scores them.

Request shapes accepted (KServe v1 / Hopsworks):
  * named features  : inputs=[{"trans_amt_log": 5.1, "risk_score_product": 0.8, ...}, ...]
  * positional rows : inputs=[[v1, v2, ...], ...]  (columns assumed in model order)

Response:
  {
    "fraud_probability": [...],   # HGBT P(fraud), primary score
    "predicted_fraud":   [...],   # 1 if fraud_probability >= 0.5 else 0
    "anomaly_score":     [...],   # IF decision_function (higher = more normal)
    "if_is_anomaly":     [...],   # 1 if the IF flags the row as an outlier
  }

Robustness: inputs are reindexed to the model's own ``feature_names_in_`` so the
deployment API is stable across model variants (missing columns are filled with
0.0, extras dropped), and non-finite/NaN values are coerced to 0.0 — matching the
training/serving safety net so a partial request never 500s.
"""

import glob
import os

import joblib
import numpy as np
import pandas as pd


def load_model_file(name):
    """Resolve a file saved alongside the model. Model files mount under
    MODEL_FILES_PATH at serving time (ARTIFACT_FILES_PATH holds only this
    script); fall back to the standard mount roots."""
    for root in (os.environ.get("MODEL_FILES_PATH"),
                 os.environ.get("ARTIFACT_FILES_PATH"),
                 "/mnt/models", "/mnt/artifacts"):
        if root:
            hits = glob.glob(f"{root}/**/{name}", recursive=True)
            if hits:
                return hits[0]
    raise FileNotFoundError(f"{name} not found under the model/artifact mounts")


class Predict:
    def __init__(self):
        bundle = joblib.load(load_model_file("isolation_forest_model.pkl"))
        self.if_model = bundle.get("if_model")
        self.hgbt = bundle.get("hgbt_model")

        # Column order the model was fit on — recovered from the estimator
        # itself, so this predictor needs no hardcoded feature list.
        source = self.hgbt if self.hgbt is not None else self.if_model
        self.columns = list(getattr(source, "feature_names_in_", []))
        print(f"[predictor] loaded model — {len(self.columns)} features, "
              f"if={self.if_model is not None}, hgbt={self.hgbt is not None}")

    def _frame(self, inputs):
        """Build a model-aligned DataFrame from whatever the request carried."""
        if isinstance(inputs, dict):
            inputs = inputs.get("instances", inputs.get("inputs", inputs))
        if not isinstance(inputs, list):
            inputs = [inputs]

        if len(inputs) and isinstance(inputs[0], dict):
            X = pd.DataFrame(inputs)
        else:
            # Positional rows: name as many leading columns as were supplied.
            width = len(inputs[0]) if (len(inputs) and inputs[0] is not None) else len(self.columns)
            X = pd.DataFrame(inputs, columns=self.columns[:width])

        # Align to the model's exact feature set (fill missing, drop extras),
        # coerce to numeric, and neutralise non-finite values.
        X = X.reindex(columns=self.columns, fill_value=0.0)
        X = X.apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return X

    def predict(self, inputs):
        X = self._frame(inputs)
        result = {}

        if self.if_model is not None:
            anomaly = self.if_model.decision_function(X)
            result["anomaly_score"] = anomaly.tolist()
            result["if_is_anomaly"] = (self.if_model.predict(X) == -1).astype(int).tolist()

        if self.hgbt is not None:
            proba = self.hgbt.predict_proba(X)[:, 1]
            result["fraud_probability"] = proba.tolist()
            result["predicted_fraud"] = (proba >= 0.5).astype(int).tolist()
        else:
            # Pure isolation forest fallback: higher = more anomalous.
            result["fraud_probability"] = [-a for a in result.get("anomaly_score", [])]
            result["predicted_fraud"] = result.get("if_is_anomaly", [])

        return result
