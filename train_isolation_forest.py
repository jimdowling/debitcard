"""
Train an Isolation Forest anomaly detection model for debit card fraud.

Pipeline:
  1. Connect to Hopsworks
  2. Create a feature view joining fraud_derived_features + trans_crd_authrztn
     on trans_id, with built-in transformations (robust_scaler, label_encoder,
     impute_median). Uses final_fraud_flag as label.
  3. Get 80/20 train/test split from the feature view
  4. Train IsolationForest on the training data (unsupervised)
  5. Evaluate against final_fraud_flag ground truth labels
  6. Save evaluation plots as PNGs
  7. Register the model in the Hopsworks Model Registry with metrics

Usage:
    python3 train_isolation_forest.py
"""

import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
)
import joblib

import hopsworks
from hsfs.builtin_transformations import (
    robust_scaler,
    label_encoder,
    impute_median,
)

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FEATURE_VIEW_NAME = "fraud_isolation_forest_fv"
FEATURE_VIEW_VERSION = 1
MODEL_NAME = "fraud_isolation_forest"
TEST_SIZE = 0.2
CONTAMINATION = 0.008  # ~0.8% fraud rate observed in EDA
RANDOM_STATE = 42
N_ESTIMATORS = 200

# Features from fraud_derived_features (includes cross-table features now non-null)
DERIVED_FEATURES = [
    # Amount transforms
    "trans_amt_log",
    "amt_to_24hr_mrch_ratio",
    "amt_to_cash_vel_ratio",
    # Risk scores
    "high_risk_score_flag",
    "risk_score_product",
    # Verification
    "cvv_mismatch",
    # Channel
    "is_ecommerce",
    "is_contactless_or_token",
    # Age/distance buckets
    "acct_age_bucket",
    "plastic_age_bucket",
    "travel_distance_bucket",
    # Flags
    "is_queued",
    "is_domestic",
    # Time
    "hour_of_day",
    "day_of_week",
    "is_night_txn",
    # Velocity/burst
    "txn_count_1hr",
    "txn_count_6hr",
    "amt_stddev_24hr",
    "unique_merchants_24hr",
    "max_amt_ratio_24hr",
    # Amount deviation
    "amt_zscore_vs_card",
    "amt_pctile_vs_mcc",
    # Geographic/channel anomaly
    "distinct_auth_regions_7d",
    "channel_switch_flag",
    "new_merchant_flag",
    # Time-based anomaly
    "time_since_last_txn_minutes",
    "txn_hour_deviation",
    # Cross-account interactions
    "acct_age_x_amt",
    "plastic_age_x_travel",
    "risk_velocity_interaction",
    # Network/device
    "declined_then_approved_flag",
    # Cross-table features (now non-null after join key fix)
    "curr_spend_ratio",
    "wkly_sig_trans_amt",
    "wkly_sig_trans_spnd_ratio",
    "dispute_per_device",
    "queued_to_total_ratio",
    "devices_per_card_ratio",
]

# Label column from fraud_derived_features
LABEL_FEATURE = "final_fraud_flag"

# Additional features from trans_crd_authrztn
TRANS_FEATURES = [
    "vaa_adv_auth_risk_scr",
    "trans_curr_frd_falcon_scr",
    "trans_auth_ntwrk_id",
    "mrch_ind_clsfcn_code",
    "v24_hr_trans_cnt",
]

# Continuous features to scale with robust_scaler
CONTINUOUS_FEATURES = [
    "trans_amt_log",
    "amt_to_24hr_mrch_ratio",
    "amt_to_cash_vel_ratio",
    "risk_score_product",
    "amt_stddev_24hr",
    "max_amt_ratio_24hr",
    "amt_pctile_vs_mcc",
    "time_since_last_txn_minutes",
    "txn_hour_deviation",
    "acct_age_x_amt",
    "vaa_adv_auth_risk_scr",
    "trans_curr_frd_falcon_scr",
    "txn_count_1hr",
    "txn_count_6hr",
    "curr_spend_ratio",
    "wkly_sig_trans_amt",
    "wkly_sig_trans_spnd_ratio",
    "dispute_per_device",
    "queued_to_total_ratio",
    "devices_per_card_ratio",
]

# Categorical features to label-encode
CATEGORICAL_FEATURES = [
    "trans_auth_ntwrk_id",
    "mrch_ind_clsfcn_code",
]

# Features with missing values to impute
IMPUTE_FEATURES = [
    "amt_zscore_vs_card",
    "wkly_sig_trans_amt",
    "wkly_sig_trans_spnd_ratio",
]


# ---------------------------------------------------------------------------
# Step 1: Connect to Hopsworks
# ---------------------------------------------------------------------------

def connect_hopsworks():
    print("=" * 60)
    print("Isolation Forest Fraud Detection Pipeline")
    print("=" * 60)
    print("\nStep 1: Connecting to Hopsworks...")
    project = hopsworks.login()
    fs = project.get_feature_store()
    mr = project.get_model_registry()
    print(f"  Project: {project.name}")
    return project, fs, mr


# ---------------------------------------------------------------------------
# Step 2: Create Feature View
# ---------------------------------------------------------------------------

def create_feature_view(fs):
    print("\nStep 2: Creating feature view...")

    fg_derived = fs.get_feature_group("fraud_derived_features", version=1)
    fg_trans = fs.get_feature_group("trans_crd_authrztn", version=1)

    # Build the query: join on trans_id (PK of both feature groups)
    # Include label column (final_fraud_flag) in the derived features selection
    query = fg_derived.select(DERIVED_FEATURES + [LABEL_FEATURE]).join(
        fg_trans.select(TRANS_FEATURES),
        on=["trans_id"],
    )

    # Build transformation functions
    transformation_functions = []

    # Impute missing values first
    for feat in IMPUTE_FEATURES:
        transformation_functions.append(impute_median(feat))

    # Scale continuous features
    for feat in CONTINUOUS_FEATURES:
        transformation_functions.append(robust_scaler(feat))

    # Encode categorical features
    for feat in CATEGORICAL_FEATURES:
        transformation_functions.append(label_encoder(feat))

    total_features = len(DERIVED_FEATURES) + len(TRANS_FEATURES)
    print(f"  Features from fraud_derived_features: {len(DERIVED_FEATURES)}")
    print(f"  Features from trans_crd_authrztn: {len(TRANS_FEATURES)}")
    print(f"  Label: {LABEL_FEATURE}")
    print(f"  Total model features: {total_features}")
    print(f"  Transformations: {len(transformation_functions)}")
    print(f"    - impute_median: {len(IMPUTE_FEATURES)} features")
    print(f"    - robust_scaler: {len(CONTINUOUS_FEATURES)} features")
    print(f"    - label_encoder: {len(CATEGORICAL_FEATURES)} features")

    fv = fs.get_or_create_feature_view(
        name=FEATURE_VIEW_NAME,
        version=FEATURE_VIEW_VERSION,
        query=query,
        labels=[LABEL_FEATURE],
        transformation_functions=transformation_functions,
        description=(
            "Isolation forest FV: 38 engineered + 5 raw features, "
            "label=final_fraud_flag, joined on trans_id"
        ),
    )

    print(f"  Feature view '{FEATURE_VIEW_NAME}' v{FEATURE_VIEW_VERSION} ready.")
    return fv


# ---------------------------------------------------------------------------
# Step 3: Get Train/Test Split
# ---------------------------------------------------------------------------

def get_train_test_data(fv):
    print("\nStep 3: Getting 80/20 train/test split from feature view...")
    start = time.time()
    X_train, X_test, y_train, y_test = fv.train_test_split(
        test_size=TEST_SIZE,
        description="80/20 random split for isolation forest anomaly detection",
    )
    elapsed = time.time() - start
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Test:  X={X_test.shape}, y={y_test.shape}")
    print(f"  Split completed in {elapsed:.1f}s")

    # Extract labels as numpy arrays
    y_train_arr = y_train.values.ravel().astype(int)
    y_test_arr = y_test.values.ravel().astype(int)
    print(f"  Train fraud rate: {y_train_arr.mean():.4%} ({y_train_arr.sum()} cases)")
    print(f"  Test fraud rate:  {y_test_arr.mean():.4%} ({y_test_arr.sum()} cases)")

    # Fill any remaining NaN values (safety net after transformations)
    nan_train = X_train.isnull().sum().sum()
    nan_test = X_test.isnull().sum().sum()
    if nan_train > 0 or nan_test > 0:
        print(f"  Filling {nan_train} train NaNs and {nan_test} test NaNs with 0")
        X_train = X_train.fillna(0)
        X_test = X_test.fillna(0)

    return X_train, X_test, y_test_arr


# ---------------------------------------------------------------------------
# Step 4: Train Isolation Forest
# ---------------------------------------------------------------------------

def train_model(X_train):
    print("\nStep 4: Training Isolation Forest...")
    print(f"  n_estimators={N_ESTIMATORS}, contamination={CONTAMINATION}")
    start = time.time()

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    model.fit(X_train)

    elapsed = time.time() - start
    print(f"  Training completed in {elapsed:.1f}s")

    # Score on training data
    train_scores = model.decision_function(X_train)
    train_preds = model.predict(X_train)
    n_anomalies_train = (train_preds == -1).sum()
    print(f"  Training anomalies detected: {n_anomalies_train} ({n_anomalies_train / len(X_train):.4%})")

    return model


# ---------------------------------------------------------------------------
# Step 6: Evaluate Model
# ---------------------------------------------------------------------------

def evaluate_model(model, X_test, y_true, images_dir):
    print("\nStep 5: Evaluating model...")
    os.makedirs(images_dir, exist_ok=True)

    # Get predictions and scores
    anomaly_scores = model.decision_function(X_test)
    predictions = model.predict(X_test)
    # Convert isolation forest output: -1 (anomaly) -> 1 (fraud), 1 (normal) -> 0
    y_pred = (predictions == -1).astype(int)

    # --- Metrics ---
    metrics = {}

    # Basic counts
    n_anomalies = y_pred.sum()
    metrics["n_test_samples"] = int(len(X_test))
    metrics["n_anomalies_detected"] = int(n_anomalies)
    metrics["anomaly_rate"] = float(n_anomalies / len(X_test))

    # Score statistics
    metrics["mean_anomaly_score"] = float(anomaly_scores.mean())
    metrics["std_anomaly_score"] = float(anomaly_scores.std())
    metrics["mean_score_anomalies"] = float(anomaly_scores[y_pred == 1].mean()) if n_anomalies > 0 else 0.0
    metrics["mean_score_normal"] = float(anomaly_scores[y_pred == 0].mean())

    print(f"  Anomalies detected: {n_anomalies} ({metrics['anomaly_rate']:.4%})")
    print(f"  Mean anomaly score: {metrics['mean_anomaly_score']:.4f}")

    # Classification metrics against ground truth
    if y_true is not None and len(y_true) == len(y_pred):
        metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
        metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

        # Use -anomaly_scores for ROC/PR (lower score = more anomalous in IF)
        neg_scores = -anomaly_scores
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, neg_scores))
        except ValueError:
            metrics["roc_auc"] = 0.0
        try:
            metrics["average_precision"] = float(average_precision_score(y_true, neg_scores))
        except ValueError:
            metrics["average_precision"] = 0.0

        print(f"\n  Classification Report (vs ground truth labels):")
        print(classification_report(y_true, y_pred, target_names=["Normal", "Fraud"], zero_division=0))
        print(f"  ROC AUC:           {metrics['roc_auc']:.4f}")
        print(f"  Average Precision: {metrics['average_precision']:.4f}")

    # --- Plot 1: Anomaly Score Distribution ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(anomaly_scores[y_pred == 0], bins=80, alpha=0.7, label="Normal", color="steelblue", density=True)
    ax.hist(anomaly_scores[y_pred == 1], bins=80, alpha=0.7, label="Anomaly", color="salmon", density=True)
    ax.axvline(model.offset_, color="red", linestyle="--", linewidth=1.5, label=f"Threshold ({model.offset_:.3f})")
    ax.set_title("Isolation Forest Anomaly Score Distribution")
    ax.set_xlabel("Anomaly Score (higher = more normal)")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "anomaly_score_distribution.png"), dpi=150)
    plt.close()
    print("  Saved anomaly_score_distribution.png")

    # --- Plot 2: Confusion Matrix ---
    if y_true is not None and len(y_true) == len(y_pred):
        fig, ax = plt.subplots(figsize=(7, 6))
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        plt.tight_layout()
        plt.savefig(os.path.join(images_dir, "confusion_matrix.png"), dpi=150)
        plt.close()
        print("  Saved confusion_matrix.png")

    # --- Plot 3: ROC Curve ---
    if y_true is not None and len(y_true) == len(y_pred) and metrics.get("roc_auc", 0) > 0:
        neg_scores = -anomaly_scores
        fpr, tpr, _ = roc_curve(y_true, neg_scores)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color="steelblue", linewidth=2, label=f"ROC (AUC={metrics['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
        ax.set_title("ROC Curve")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(images_dir, "roc_curve.png"), dpi=150)
        plt.close()
        print("  Saved roc_curve.png")

    # --- Plot 4: Precision-Recall Curve ---
    if y_true is not None and len(y_true) == len(y_pred) and metrics.get("average_precision", 0) > 0:
        neg_scores = -anomaly_scores
        prec, rec, _ = precision_recall_curve(y_true, neg_scores)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(rec, prec, color="steelblue", linewidth=2,
                label=f"PR (AP={metrics['average_precision']:.3f})")
        ax.axhline(y=y_true.mean(), color="red", linestyle="--", linewidth=1,
                    label=f"Baseline ({y_true.mean():.4f})")
        ax.set_title("Precision-Recall Curve")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(images_dir, "precision_recall_curve.png"), dpi=150)
        plt.close()
        print("  Saved precision_recall_curve.png")

    # --- Plot 5: Feature Importance (mean score difference) ---
    feature_names = X_test.columns.tolist()
    importances = []
    for col in feature_names:
        # Mean absolute value of anomalous vs normal for each feature
        anom_mean = abs(X_test[col][y_pred == 1].mean()) if n_anomalies > 0 else 0
        norm_mean = abs(X_test[col][y_pred == 0].mean())
        importances.append(abs(anom_mean - norm_mean))

    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=True).tail(20)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(imp_df)), imp_df["importance"].values, color="steelblue")
    ax.set_yticks(range(len(imp_df)))
    ax.set_yticklabels(imp_df["feature"].values, fontsize=9)
    ax.set_title("Top 20 Features: Mean Absolute Difference (Anomaly vs Normal)")
    ax.set_xlabel("Mean Absolute Difference")
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "feature_importance.png"), dpi=150)
    plt.close()
    print("  Saved feature_importance.png")

    return metrics


# ---------------------------------------------------------------------------
# Step 7: Save and Register Model
# ---------------------------------------------------------------------------

def save_and_register_model(model, mr, fv, metrics, X_train):
    print("\nStep 6: Saving and registering model...")

    model_dir = os.path.join(os.getcwd(), "fraud_isolation_forest_model")
    images_dir = os.path.join(model_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    # Move images from evaluation to model dir
    eval_images_dir = os.path.join(os.getcwd(), "fraud_isolation_forest_model", "images")
    # Images were already saved to model_dir/images during evaluation

    # Save model with joblib
    model_path = os.path.join(model_dir, "isolation_forest_model.pkl")
    joblib.dump(model, model_path)
    print(f"  Model saved to {model_path}")

    # Save feature list
    feature_list_path = os.path.join(model_dir, "feature_list.json")
    import json
    with open(feature_list_path, "w") as f:
        json.dump({"features": DERIVED_FEATURES + TRANS_FEATURES}, f, indent=2)
    print(f"  Feature list saved to {feature_list_path}")

    # Register in Hopsworks Model Registry
    print("  Registering model in Hopsworks Model Registry...")
    hw_model = mr.python.create_model(
        name=MODEL_NAME,
        metrics=metrics,
        description=(
            "Isolation Forest for debit card fraud. "
            f"43 features, n_estimators={N_ESTIMATORS}, "
            f"contamination={CONTAMINATION}"
        ),
        input_example=X_train.head(1),
        feature_view=fv,
        training_dataset_version=1,
    )

    hw_model.save(model_dir)
    print(f"  Model registered as '{MODEL_NAME}' in Hopsworks Model Registry")
    print(f"  Metrics: {metrics}")

    return hw_model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    project, fs, mr = connect_hopsworks()

    # Create feature view with joins, transformations, and label
    fv = create_feature_view(fs)

    # Get train/test split (labels come from feature view)
    X_train, X_test, y_test = get_train_test_data(fv)

    # Train isolation forest (unsupervised — labels used only for evaluation)
    model = train_model(X_train)

    # Evaluate against ground truth labels (save images inside model directory)
    model_dir = os.path.join(os.getcwd(), "fraud_isolation_forest_model")
    images_dir = os.path.join(model_dir, "images")
    metrics = evaluate_model(model, X_test, y_test, images_dir)

    # Save and register
    save_and_register_model(model, mr, fv, metrics, X_train)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
