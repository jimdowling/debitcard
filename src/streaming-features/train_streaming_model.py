"""Train and register the model used by the streaming fraud dashboard."""

import argparse
import os
import sys
import tempfile
from pathlib import Path


SRC = Path(__file__).resolve().parents[1]
for directory in ("streaming-features",):
    path = str(SRC / directory)
    if path not in sys.path:
        sys.path.insert(0, path)

import hopsworks
import joblib

from streaming_model import (
    FEATURE_COLUMNS,
    MODEL_FILENAME,
    MODEL_NAME,
    prepare_features,
    train_streaming_model,
)


FEATURE_GROUP_NAME = "card_realtime_aggr_online"


def main():
    parser = argparse.ArgumentParser(
        description="Train an Isolation Forest from the current streaming aggregates"
    )
    parser.add_argument("--contamination", type=float, default=0.02)
    parser.add_argument("--min-rows", type=int, default=100)
    args = parser.parse_args()

    project = hopsworks.login()
    feature_store = project.get_feature_store()
    feature_group = feature_store.get_feature_group(FEATURE_GROUP_NAME, version=1)
    if feature_group is None:
        raise RuntimeError(
            f"Feature group '{FEATURE_GROUP_NAME}' does not exist; run the "
            "streaming aggregation job first"
        )
    snapshot = feature_group.read(online=True)
    if len(snapshot) < args.min_rows:
        raise RuntimeError(
            f"'{FEATURE_GROUP_NAME}' has {len(snapshot)} rows; "
            f"at least {args.min_rows} are required"
        )

    artifact = train_streaming_model(snapshot, contamination=args.contamination)
    training_features, _ = prepare_features(snapshot, artifact["medians"])
    model_flags = artifact["model"].predict(training_features) == -1

    model_registry = project.get_model_registry()
    with tempfile.TemporaryDirectory(prefix="debitcard-streaming-model-") as directory:
        artifact_path = os.path.join(directory, MODEL_FILENAME)
        joblib.dump(artifact, artifact_path)
        model = model_registry.python.create_model(
            name=MODEL_NAME,
            metrics={
                "training_rows": float(len(training_features)),
                "flagged_fraction": float(model_flags.mean()),
            },
            description=(
                "Isolation Forest trained on the online per-card streaming aggregates "
                f"from {FEATURE_GROUP_NAME}. Uses {len(FEATURE_COLUMNS)} features."
            ),
            input_example=training_features.head(1),
        )
        model.save(directory)

    print(
        f"Registered {MODEL_NAME} version {model.version}: "
        f"rows={len(training_features)}, flagged={model_flags.mean():.2%}"
    )


if __name__ == "__main__":
    main()
