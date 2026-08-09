"""Feature construction and model scoring shared by the Streamlit app and tests."""

import numpy as np
from sklearn.metrics import precision_recall_curve

from synth_utils import DERIVED_FEATURES, IMPUTE_FEATURES, TIME_CAP, TRANS_FEATURES


def build_features(derived_df, trans_df):
    feature_cols = [c for c in DERIVED_FEATURES if c in derived_df.columns]
    features = derived_df.select(["trans_id"] + feature_cols)

    raw_cols = ["trans_id"] + [c for c in TRANS_FEATURES if c in trans_df.columns]
    features = features.join(trans_df.select(raw_cols), on="trans_id", how="left")
    labels = (
        derived_df.select("final_fraud_flag")
        .get_column("final_fraud_flag")
        .to_pandas()
        .astype(int)
    )

    frame = features.drop("trans_id").to_pandas()
    if "time_since_last_txn_minutes" in frame.columns:
        frame["time_since_last_txn_minutes"] = frame[
            "time_since_last_txn_minutes"
        ].clip(upper=TIME_CAP)

    for column in IMPUTE_FEATURES:
        if column in frame.columns:
            frame[f"{column}_isnull"] = frame[column].isnull().astype(int)
            frame[column] = frame[column].fillna(frame[column].median())

    return frame.replace([np.inf, -np.inf], np.nan).fillna(0.0), labels


def score(model_dict, features):
    if_model = model_dict.get("if_model")
    hgbt = model_dict.get("hgbt_model")

    anomaly_scores = None
    augmented = features.copy()
    if if_model is not None:
        if_columns = list(getattr(if_model, "feature_names_in_", features.columns))
        if_features = features.reindex(columns=if_columns, fill_value=0.0)
        anomaly_scores = if_model.decision_function(if_features)
        augmented["if_anomaly_score"] = anomaly_scores
        augmented["if_is_anomaly"] = (if_model.predict(if_features) == -1).astype(int)

    if hgbt is not None:
        hgbt_columns = list(hgbt.feature_names_in_)
        hgbt_features = augmented.reindex(columns=hgbt_columns, fill_value=0.0)
        hgbt_features = hgbt_features.replace([np.inf, -np.inf], 0.0)
        probabilities = hgbt.predict_proba(hgbt_features)[:, 1]
    elif anomaly_scores is not None:
        probabilities = -anomaly_scores
    else:
        raise ValueError("Model artifact contains neither an IF model nor an HGBT model")

    return probabilities, anomaly_scores


def best_f1_threshold(labels, probabilities):
    if labels.sum() == 0:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-10
    )
    return float(thresholds[int(np.argmax(f1))])
