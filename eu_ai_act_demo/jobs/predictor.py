"""Predictor for the credit-scoring deployment: score = probability of default."""

import glob
import os

import joblib


def _load_model_file(name):
    """Model files mount under MODEL_FILES_PATH at serving time;
    ARTIFACT_FILES_PATH holds only this script."""
    for root in (
        os.environ.get("MODEL_FILES_PATH"),
        os.environ.get("ARTIFACT_FILES_PATH"),
        "/mnt/models",
        "/mnt/artifacts",
    ):
        if root:
            hits = glob.glob(f"{root}/**/{name}", recursive=True)
            if hits:
                return hits[0]
    raise FileNotFoundError(f"{name} not found under the model/artifact mounts")


class Predict(object):
    def __init__(self):
        self.model = joblib.load(_load_model_file("model.pkl"))

    def predict(self, inputs):
        return self.model.predict_proba(inputs).tolist()
