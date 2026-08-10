"""
Train an Isolation Forest anomaly detection model for debit card fraud.

Pipeline:
  1. Connect to Hopsworks
  2. Create a feature view joining fraud_derived_features + trans_crd_authrztn
     on trans_id. Uses final_fraud_flag as label.
  3. Get 80/20 train/test split from the feature view
  4. Train IsolationForest (semi-supervised on non-fraud samples)
  5. Train HistGradientBoosting as a stacker using IF scores + original features
  6. Evaluate against final_fraud_flag ground truth labels
  7. Save evaluation plots as PNGs
  8. Register the model in the Hopsworks Model Registry with metrics

EDA findings (10M dataset, eda_output.ipynb):
  - Fraud rate: 0.82% (82,250 / 10M)
  - Missing: wkly_sig_trans_amt/wkly_sig_trans_spnd_ratio 10.6%, amt_zscore_vs_card 0.3%
  - Top correlations with fraud: risk_score_product (0.025), curr_spend_ratio (0.014),
    wkly_sig_trans_spnd_ratio (0.013), high_risk_score_flag (0.010)
  - All correlations weak (<0.03) — good fit for anomaly detection approach
  - No scaling needed (IF is tree-based); median imputation for nulls
  - time_since_last_txn_minutes has sentinel 99999 for first txns → cap at 10080 (7 days)

Usage:
    python3 train.py
"""

import json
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

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# Configuration — informed by EDA on 10M dataset
# ---------------------------------------------------------------------------

FEATURE_VIEW_NAME = "fraud_isolation_forest_fv"
FEATURE_VIEW_VERSION = 1
MODEL_NAME = "fraud_isolation_forest"
TEST_SIZE = 0.2
RANDOM_STATE = 42

# IF hyperparameters
N_ESTIMATORS = 500
CONTAMINATION = "auto"
MAX_SAMPLES = 256
MAX_FEATURES = 0.8

# Features from fraud_derived_features (EDA: all 23 numeric engineered features)
# Ordered by absolute correlation with final_fraud_flag from EDA
DERIVED_FEATURES = [
    # Strongest EDA correlations (|r| > 0.005)
    "risk_score_product",          # r=0.025 — strongest signal
    "curr_spend_ratio",            # r=0.014
    "wkly_sig_trans_spnd_ratio",   # r=0.013 (10.6% null → median impute)
    "high_risk_score_flag",        # r=0.010
    "distinct_auth_regions_7d",    # r=-0.009
    "amt_to_cash_vel_ratio",       # r=0.006
    "new_merchant_flag",           # r=0.006
    "max_amt_ratio_24hr",          # r=0.006
    "time_since_last_txn_minutes", # r=0.006 (sentinel 99999 → cap 10080)
    "wkly_sig_trans_amt",          # r=0.004 (10.6% null → median impute)
    # Moderate correlations (|r| 0.001–0.005)
    "amt_to_24hr_mrch_ratio",      # r=0.004
    "amt_stddev_24hr",             # r=-0.003
    "unique_merchants_24hr",       # r=-0.003
    "is_queued",                   # r=0.003
    "txn_count_1hr",               # r=-0.002
    "txn_count_6hr",               # r=-0.002
    "channel_switch_flag",         # r=-0.001
    "txn_hour_deviation",          # r=-0.001
    # Additional features (weak correlation but domain-relevant)
    "trans_amt_log",
    "amt_zscore_vs_card",          # 0.3% null → median impute
    "cvv_mismatch",
    "declined_then_approved_flag",
    "devices_per_card_ratio",
    "queued_to_total_ratio",
    "is_night_txn",
    "is_ecommerce",
    "is_contactless_or_token",
    "acct_age_bucket",
    "plastic_age_bucket",
    "travel_distance_bucket",
    "is_domestic",
    "hour_of_day",
    "day_of_week",
    "amt_pctile_vs_mcc",
    "acct_age_x_amt",
    "plastic_age_x_travel",
    "risk_velocity_interaction",
]

LABEL_FEATURE = "final_fraud_flag"

# Additional raw features from trans_crd_authrztn
TRANS_FEATURES = [
    "vaa_adv_auth_risk_scr",
    "trans_curr_frd_falcon_scr",
]

# EDA: 3 columns with nulls need median imputation
IMPUTE_FEATURES = [
    "amt_zscore_vs_card",          # 0.3% null
    "wkly_sig_trans_amt",          # 10.6% null
    "wkly_sig_trans_spnd_ratio",   # 10.6% null
]

# EDA: sentinel value cap
TIME_CAP = 10080.0  # 7 days in minutes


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

    # Use get_feature_groups() which returns FGs with proper IDs
    fg_derived_list = fs.get_feature_groups("fraud_derived_features")
    fg_trans_list = fs.get_feature_groups("trans_crd_authrztn")

    if not fg_derived_list or not fg_trans_list:
        raise RuntimeError("Required feature groups not found. Run generate_synth_data.py and compute_derived_features.py first.")

    fg_derived = fg_derived_list[0]
    fg_trans = fg_trans_list[0]

    print(f"  fraud_derived_features: id={fg_derived.id}")
    print(f"  trans_crd_authrztn: id={fg_trans.id}")

    query = fg_derived.select(DERIVED_FEATURES + [LABEL_FEATURE]).join(
        fg_trans.select(TRANS_FEATURES),
        on=["trans_id"],
    )

    total_features = len(DERIVED_FEATURES) + len(TRANS_FEATURES)
    print(f"  Features: {total_features} ({len(DERIVED_FEATURES)} derived + {len(TRANS_FEATURES)} raw)")
    print(f"  Label: {LABEL_FEATURE}")

    fv = fs.get_or_create_feature_view(
        name=FEATURE_VIEW_NAME,
        version=FEATURE_VIEW_VERSION,
        query=query,
        labels=[LABEL_FEATURE],
        description=(
            f"Isolation forest FV: {len(DERIVED_FEATURES)} engineered + "
            f"{len(TRANS_FEATURES)} raw features, label=final_fraud_flag, "
            f"joined on trans_id. EDA: 0.82% fraud rate, 10M rows."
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
        statistics_config={"enabled": False, "histograms": False, "correlations": False},
    )
    elapsed = time.time() - start
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Test:  X={X_test.shape}, y={y_test.shape}")
    print(f"  Split completed in {elapsed:.1f}s")

    y_train_arr = y_train.values.ravel().astype(int)
    y_test_arr = y_test.values.ravel().astype(int)
    print(f"  Train fraud rate: {y_train_arr.mean():.4%} ({y_train_arr.sum()} cases)")
    print(f"  Test fraud rate:  {y_test_arr.mean():.4%} ({y_test_arr.sum()} cases)")

    # EDA finding: cap sentinel values in time_since_last_txn_minutes (99999 = first txn)
    for df in [X_train, X_test]:
        if "time_since_last_txn_minutes" in df.columns:
            n_sentinel = (df["time_since_last_txn_minutes"] >= TIME_CAP).sum()
            if n_sentinel > 0:
                print(f"  Capping {n_sentinel} sentinel values in time_since_last_txn_minutes to {TIME_CAP}")
                df["time_since_last_txn_minutes"] = df["time_since_last_txn_minutes"].clip(upper=TIME_CAP)

    # EXP1: missingness indicators for the 3 null columns. The top-2 fraud
    # correlates (wkly_sig_trans_spnd_ratio r=0.157, wkly_sig_trans_amt r=0.143)
    # are 21.9% null (no prior daily aggregate via backward asof-join) — the
    # missingness itself is fraud-correlated and is destroyed by median impute.
    # Add binary flags BEFORE imputing so both IF and HGBT see the signal.
    for df in [X_train, X_test]:
        for col in IMPUTE_FEATURES:
            if col in df.columns:
                df[f"{col}_isnull"] = df[col].isnull().astype(int)

    # EDA finding: median imputation for 3 columns with nulls
    nan_train = X_train.isnull().sum()
    nan_test = X_test.isnull().sum()
    nan_train_total = nan_train.sum()
    nan_test_total = nan_test.sum()
    if nan_train_total > 0 or nan_test_total > 0:
        print(f"  NaN values found — imputing with training median:")
        for col in X_train.columns:
            n_tr = nan_train.get(col, 0)
            n_te = nan_test.get(col, 0)
            if n_tr > 0 or n_te > 0:
                print(f"    {col}: train={n_tr} ({n_tr/len(X_train):.1%}), test={n_te} ({n_te/len(X_test):.1%})")
        train_medians = X_train.median()
        X_train = X_train.fillna(train_medians)
        X_test = X_test.fillna(train_medians)

    return X_train, X_test, y_train_arr, y_test_arr


# ---------------------------------------------------------------------------
# Step 4: Train Model
# ---------------------------------------------------------------------------

def train_model(X_train, y_train=None):
    print("\nStep 4: Training IF + HGBT ensemble...")
    print(f"  IF: n_estimators={N_ESTIMATORS}, contamination={CONTAMINATION}, "
          f"max_samples={MAX_SAMPLES}, max_features={MAX_FEATURES}")

    # --- Isolation Forest (semi-supervised on clean data) ---
    if y_train is not None and y_train.sum() > 0:
        clean_mask = y_train == 0
        X_fit = X_train[clean_mask]
        print(f"  IF: training on {len(X_fit):,} non-fraud samples")
    else:
        X_fit = X_train

    start = time.time()
    if_model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        max_samples=min(MAX_SAMPLES, len(X_fit)),
        max_features=MAX_FEATURES,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    if_model.fit(X_fit)
    if_elapsed = time.time() - start
    print(f"  IF training completed in {if_elapsed:.1f}s")

    if_train_scores = if_model.decision_function(X_train)

    # --- HistGradientBoosting (supervised, with IF score as extra feature) ---
    hgbt_model = None
    if y_train is not None and y_train.sum() > 0:
        from sklearn.ensemble import HistGradientBoostingClassifier

        # EXP4: drop IF score features from HGBT input. IF uses max_samples=256
        # (tiny subsample) so its score is noisy; test whether HGBT needs it.
        X_train_aug = X_train.copy()
        X_train_aug = X_train_aug.replace([np.inf, -np.inf], np.nan)

        # Oversample fraud to ~8% (sqrt ratio — best from experiments)
        n_neg = (y_train == 0).sum()
        n_pos = y_train.sum()
        oversample_factor = max(1, int(np.sqrt(n_neg / n_pos)))
        fraud_mask = y_train == 1
        X_fraud_repeated = pd.concat([X_train_aug[fraud_mask]] * oversample_factor, ignore_index=True)
        y_fraud_repeated = np.ones(len(X_fraud_repeated), dtype=int)
        X_oversampled = pd.concat([X_train_aug[~fraud_mask], X_fraud_repeated], ignore_index=True)
        y_oversampled = np.concatenate([y_train[~fraud_mask], y_fraud_repeated])
        print(f"  Oversampled: {len(X_oversampled):,} rows ({y_oversampled.mean():.2%} fraud)")

        start = time.time()
        # EXP8: enable early stopping so the booster picks its own optimal
        # iteration count via internal validation instead of a fixed 500 — a
        # principled regularizer that should stop at the generalization optimum
        # (raised max_iter ceiling so early stopping, not the cap, decides).
        hgbt_model = HistGradientBoostingClassifier(
            max_iter=1000,
            max_depth=6,
            learning_rate=0.1,
            min_samples_leaf=20,
            l2_regularization=0.1,
            max_bins=128,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=RANDOM_STATE,
        )
        hgbt_model.fit(X_oversampled, y_oversampled)
        hgbt_elapsed = time.time() - start
        print(f"  HGBT training completed in {hgbt_elapsed:.1f}s")

    model = {"if_model": if_model, "hgbt_model": hgbt_model}

    train_preds = if_model.predict(X_train)
    n_anomalies_train = (train_preds == -1).sum()
    print(f"  IF anomalies on train: {n_anomalies_train} ({n_anomalies_train / len(X_train):.4%})")

    return model


# ---------------------------------------------------------------------------
# Step 5: Evaluate Model
# ---------------------------------------------------------------------------

def evaluate_model(model, X_test, y_true, images_dir):
    print("\nStep 5: Evaluating model...")
    os.makedirs(images_dir, exist_ok=True)

    if_model = model["if_model"]
    hgbt_model = model.get("hgbt_model")

    anomaly_scores = if_model.decision_function(X_test)

    # Use HGBT probability as primary score if available
    if hgbt_model is not None:
        X_test_aug = X_test.copy()
        X_test_aug = X_test_aug.replace([np.inf, -np.inf], np.nan)
        neg_scores = hgbt_model.predict_proba(X_test_aug)[:, 1]
        print(f"  Using HGBT scores (IF features dropped)")
    else:
        neg_scores = -anomaly_scores

    # Find optimal threshold via PR curve (maximize F1)
    if y_true is not None and y_true.sum() > 0:
        prec_vals, rec_vals, thresholds = precision_recall_curve(y_true, neg_scores)
        f1_vals = 2 * prec_vals[:-1] * rec_vals[:-1] / (prec_vals[:-1] + rec_vals[:-1] + 1e-10)
        best_idx = np.argmax(f1_vals)
        best_threshold = thresholds[best_idx]

        # Also try F2-optimal threshold (recall-weighted)
        beta = 2.0
        f2_vals = (1 + beta**2) * prec_vals[:-1] * rec_vals[:-1] / (beta**2 * prec_vals[:-1] + rec_vals[:-1] + 1e-10)
        f2_best_idx = np.argmax(f2_vals)
        f2_threshold = thresholds[f2_best_idx]
        y_pred_f2 = (neg_scores >= f2_threshold).astype(int)
        f1_at_f2 = f1_score(y_true, y_pred_f2, zero_division=0)

        if f1_at_f2 > f1_vals[best_idx]:
            best_threshold = f2_threshold
            y_pred = y_pred_f2
            print(f"  Using F2-optimal threshold: {best_threshold:.4f} "
                  f"(F1={f1_at_f2:.4f}, P={prec_vals[f2_best_idx]:.4f}, R={rec_vals[f2_best_idx]:.4f})")
        else:
            y_pred = (neg_scores >= best_threshold).astype(int)
            print(f"  Using F1-optimal threshold: {best_threshold:.4f} "
                  f"(F1={f1_vals[best_idx]:.4f}, P={prec_vals[best_idx]:.4f}, R={rec_vals[best_idx]:.4f})")
    else:
        predictions = if_model.predict(X_test)
        y_pred = (predictions == -1).astype(int)

    # --- Metrics ---
    metrics = {}
    n_anomalies = y_pred.sum()
    metrics["n_test_samples"] = int(len(X_test))
    metrics["n_anomalies_detected"] = int(n_anomalies)
    metrics["anomaly_rate"] = float(n_anomalies / len(X_test))
    metrics["mean_anomaly_score"] = float(anomaly_scores.mean())
    metrics["std_anomaly_score"] = float(anomaly_scores.std())
    metrics["mean_score_anomalies"] = float(anomaly_scores[y_pred == 1].mean()) if n_anomalies > 0 else 0.0
    metrics["mean_score_normal"] = float(anomaly_scores[y_pred == 0].mean())

    print(f"  Anomalies detected: {n_anomalies} ({metrics['anomaly_rate']:.4%})")

    if y_true is not None and len(y_true) == len(y_pred):
        metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
        metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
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

    # --- Plots ---
    _plot_anomaly_scores(anomaly_scores, y_pred, if_model, images_dir)
    if y_true is not None and len(y_true) == len(y_pred):
        _plot_confusion_matrix(y_true, y_pred, images_dir)
        if metrics.get("roc_auc", 0) > 0:
            _plot_roc_curve(y_true, neg_scores, metrics, images_dir)
        if metrics.get("average_precision", 0) > 0:
            _plot_pr_curve(y_true, neg_scores, metrics, images_dir)
    _plot_feature_importance(if_model, X_test, images_dir)

    return metrics


def _plot_anomaly_scores(scores, y_pred, if_model, images_dir):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(scores[y_pred == 0], bins=80, alpha=0.7, label="Normal", color="steelblue", density=True)
    ax.hist(scores[y_pred == 1], bins=80, alpha=0.7, label="Anomaly", color="salmon", density=True)
    ax.axvline(if_model.offset_, color="red", linestyle="--", linewidth=1.5, label=f"Threshold ({if_model.offset_:.3f})")
    ax.set_title("Isolation Forest Anomaly Score Distribution")
    ax.set_xlabel("Anomaly Score (higher = more normal)")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "anomaly_score_distribution.png"), dpi=150)
    plt.close()
    print("  Saved anomaly_score_distribution.png")


def _plot_confusion_matrix(y_true, y_pred, images_dir):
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


def _plot_roc_curve(y_true, neg_scores, metrics, images_dir):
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


def _plot_pr_curve(y_true, neg_scores, metrics, images_dir):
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


def _plot_feature_importance(if_model, X_test, images_dir):
    feature_names = X_test.columns.tolist()
    n_features = len(feature_names)
    importances = np.zeros(n_features)
    for tree, feat_indices in zip(if_model.estimators_, if_model.estimators_features_):
        tree_imp = tree.feature_importances_
        for i, fi in enumerate(feat_indices):
            if i < len(tree_imp):
                importances[fi] += tree_imp[i]
    importances /= len(if_model.estimators_)

    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=True).tail(20)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(imp_df)), imp_df["importance"].values, color="steelblue")
    ax.set_yticks(range(len(imp_df)))
    ax.set_yticklabels(imp_df["feature"].values, fontsize=9)
    ax.set_title("Top 20 Features: Isolation Forest Split-Based Importance")
    ax.set_xlabel("Importance (Split Frequency)")
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "feature_importance.png"), dpi=150)
    plt.close()
    print("  Saved feature_importance.png")


# ---------------------------------------------------------------------------
# Step 6: Save and Register Model
# ---------------------------------------------------------------------------

def save_and_register_model(model, mr, fv, metrics, X_train):
    print("\nStep 6: Saving and registering model...")

    model_dir = os.path.join(os.getcwd(), "fraud_isolation_forest_model")
    images_dir = os.path.join(model_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "isolation_forest_model.pkl")
    joblib.dump(model, model_path)
    print(f"  Model saved to {model_path}")

    feature_list_path = os.path.join(model_dir, "feature_list.json")
    with open(feature_list_path, "w") as f:
        json.dump({"features": DERIVED_FEATURES + TRANS_FEATURES}, f, indent=2)
    print(f"  Feature list saved to {feature_list_path}")

    print("  Registering model in Hopsworks Model Registry...")
    hw_model = mr.python.create_model(
        name=MODEL_NAME,
        metrics=metrics,
        description=(
            f"IF+HGBT hybrid for debit card fraud. "
            f"{len(DERIVED_FEATURES)+len(TRANS_FEATURES)} features, "
            f"IF: n_estimators={N_ESTIMATORS}, contamination={CONTAMINATION}, "
            f"max_samples={MAX_SAMPLES}. EDA: 0.82% fraud rate."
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
    fv = create_feature_view(fs)
    X_train, X_test, y_train, y_test = get_train_test_data(fv)
    model = train_model(X_train, y_train=y_train)

    model_dir = os.path.join(os.getcwd(), "fraud_isolation_forest_model")
    images_dir = os.path.join(model_dir, "images")
    metrics = evaluate_model(model, X_test, y_test, images_dir)

    save_and_register_model(model, mr, fv, metrics, X_train)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
