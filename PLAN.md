# Plan: Real-Time Debit Card Fraud Detection AI System

## Context

REQUIREMENTS.md asks for a plan to build a real-time AI system for debit card fraud prediction. The system complements an existing rule-based system that handles common patterns (velocity, geographic fraud), so the AI model must excel at detecting **novel fraud schemes**. The plan covers: data quality analysis, additional data source recommendations, model architectures, data processing frameworks, and a complete feature/training/inference pipeline design.

A significant portion of the system already exists (synthetic data generation, feature engineering, IF+HGBT training, Streamlit dashboard). The major gaps are: (1) data regeneration with stronger fraud signals, (2) the online/batch inference pipeline, (3) monitoring, and (4) additional model architectures.

---

## 1. Data Quality Assessment

### Source Feature Groups (5 tables)

| Feature Group | Rows | Cols | PK | Quality Issues |
|---|---|---|---|---|
| `trans_crd_authrztn` | 10M | 45 | trans_id | Risk scores, amounts, velocity, verification, channel, merchant. **No issues after shared-key fix.** |
| `trans_card_authrzn_sig_tran_aggr` | ~10M | 15 | crd_num+trans_dt | Queued counts, spend ratios, disputes, fraud flags, device counts. Minor row loss from dedup (~0.1%). |
| `dbt_crd_trans_dly_aggr_crd` | ~1M | 4 | crd_num+aggr_dt | Weekly spend only. **Thin table** (only 2 value columns). Causes 10.6% NULL via asof join. |
| `acct_ttl_tax_cert` | ~500K | 3 | acct_id | Account close dates. **NOT USED** -- no crd_num-to-acct_id mapping exists. Zero model contribution. |
| `debit` | ~5M | 7 | event_id | Non-monetary events (phone/address/PIN changes, lost cards). **Feeds `account_risk_profile` which is computed but NOT joined into model features.** |

### Derived Feature Groups (2 tables)

| Feature Group | Rows | Cols | Status |
|---|---|---|---|
| `account_risk_profile` | ~500K | 12 | Per-account risk aggregates. **Computed but unused** -- not joined to transactions. |
| `fraud_derived_features` | ~10M | 43 | Per-transaction engineered features. **Primary model input.** 3 cols with NULLs (median-imputed). |

### Critical Data Quality Blocker

**Fraud signals are too weak.** All feature-to-fraud correlations are below 0.03 (max: `risk_score_product` at 0.025). The fix is documented in CLAUDE.md (tightened legit baselines + universal fraud signature) and coded in `synth_utils.py`, but the feature store has **NOT been regenerated**. Expected post-fix correlations: 0.10-0.30+. Current best F1: 0.092. This blocks meaningful model improvement.

### Verdict

- **Regenerate data** with stronger fraud signals -- single biggest unlock
- **Integrate `account_risk_profile`** into model features (+10 unused features)
- **Enable `online_enabled=True`** on feature groups (currently all False) for real-time serving
- **10.6% NULLs** in weekly aggregates are handled by median imputation -- acceptable

---

## 2. Additional Data Source Recommendations

### High Impact

1. **Card-to-Account Mapping Table** -- Unlocks the already-computed `account_risk_profile` (lost card flags, phone/PIN changes, event velocity) and `acct_ttl_tax_cert` (account close dates). Without this mapping, 2 entire tables contribute zero signal.

2. **Historical Transaction Sequences (30-90 day lookback per card)** -- Enables true behavioral profiling via sequence models. Current rolling-window features approximate this but cannot capture spending pattern sequences or merchant visit chains.

3. **Merchant Risk Intelligence** -- External chargeback rates, merchant tenure, geographic risk scores by merchant location. Current data only has MCC codes and synthetic names.

4. **Device & Session Telemetry** -- Device fingerprints, IP geolocation, session behavior. Current data has token/device counts but no actual device identity. Critical for cross-entity fraud detection.

### Medium Impact

5. **Geolocation Enrichment** -- Merchant ZIP, cardholder home ZIP, precise coordinates for impossible-travel detection and fraud hotspot correlation.
6. **3-D Secure Authentication Detail** -- Challenge outcomes, step-up results, authentication failure history (current data has protocol version only).
7. **Cross-Channel Activity** -- ATM, bill pay, P2P, check deposits on the same account for coordinated fraud detection.

### Lower Impact

8. **Customer Demographics** -- Age, income bracket, tenure segment for population-stratified anomaly detection.
9. **External Fraud Intelligence** -- Compromised card lists (Visa CAMS, MC SAFE), dark web monitoring, known-bad IP/device blocklists.

---

## 3. Model Architecture Recommendations

### 3.1 Keep & Improve: Isolation Forest + HGBT Stacker (existing)

- **Current**: IF (500 trees, max_samples=256, contamination="auto") + HistGradientBoosting stacker with sqrt oversampling. F1=0.092.
- **Improvements**: (a) Increase `max_samples` to 4096+ (256 is far too small for 8M clean samples), (b) Set `contamination=0.008` to match 0.82% fraud rate, (c) Regenerate data with stronger signals, (d) Add Hopsworks built-in transformations.
- **Why keep**: Tree-based anomaly detection is ideal for tabular data, no labeled data needed for core scoring, computationally efficient, interpretable via feature importance.

### 3.2 Add: Autoencoder for Reconstruction Error

- **Architecture**: Feedforward 39->20->10->20->39 with ReLU + batch norm, trained on non-fraud only with MSE loss.
- **Why**: Reconstruction error provides a fundamentally different anomaly signal than IF's path-length scoring. Novel fraud reconstructs poorly because the AE only learned the legitimate manifold.
- **Integration**: `autoencoder_recon_error` as an additional feature in the HGBT stacker.
- **Framework**: PyTorch (small ~10K params, sub-millisecond inference).

### 3.3 Consider: Variational Autoencoder (VAE)

- **Same structure as AE** but with distributional latent space (mean + log-variance). ELBO = reconstruction + KL divergence.
- **Why**: KL divergence provides an additional anomaly signal; also enables synthetic fraud generation for data augmentation.
- **When**: Only if the simpler autoencoder shows >5% F1 improvement.

### 3.4 Future: Sequence Model (LSTM/Transformer)

- **Architecture**: Process last 20-50 transactions per card as a sequence of feature vectors. Bidirectional LSTM or small Transformer encoder producing per-card behavioral anomaly scores.
- **Why**: Captures behavioral patterns ("this card always buys groceries weekdays, gas Saturday") that point-in-time features miss.
- **Prerequisite**: Requires historical transaction sequence data (Recommendation #2).

### 3.5 Future: Graph Neural Network (GNN)

- **Architecture**: Heterogeneous graph (nodes: cards, accounts, merchants, devices, wallets; edges: transactions, shared attributes). GraphSAGE/GAT for node embeddings.
- **Why**: Natural fit for cross-entity fraud rings where shared wallets/tokens link multiple compromised cards.
- **Prerequisite**: Requires device/session telemetry and card-to-account mapping.

### Recommended Ensemble Architecture

```
Level 0 (Anomaly Scorers):
  - Isolation Forest anomaly score         [existing]
  - Autoencoder reconstruction error       [Phase 4]
  - [Future] VAE KL divergence
  - [Future] Sequence model behavioral score
  - [Future] GNN entity risk embedding

Level 1 (Calibrated Stacker):
  - HistGradientBoosting classifier
  - Input: Level 0 scores + 39 original features
  - Output: calibrated fraud probability [0,1]

Level 2 (Decision):
  - Threshold optimization (F1 or F2)
  - Rule-based system handles known patterns
  - Model handles novel patterns
  - Final decision = OR(rules, model)
```

---

## 4. Data Processing Framework Recommendations

| Component | Framework | Rationale |
|---|---|---|
| Feature engineering (batch) | **Polars** | Already used. Handles 10M rows in-memory with efficient columnar ops, rolling windows, joins. Faster than Pandas/PySpark at this scale. |
| Feature store | **Hopsworks (hsfs)** | Already used. Provides offline (Hive/Hudi) + online (key-value) storage, feature views, train/test splits, transformation functions, statistics. |
| Serving-time transforms | **hsfs.builtin_transformations** | `robust_scaler`, `label_encoder`, `impute_median` -- ensures training-serving consistency. **Currently not implemented** (manual imputation only). |
| Model training | **scikit-learn + PyTorch** | sklearn for IF/HGBT (existing), PyTorch for autoencoder/VAE (new). |
| Online serving | **Hopsworks KServe** | Predictor class with feature view `get_feature_vector()` for real-time inference. **Not yet built.** |
| Batch scoring | **Polars + Hopsworks jobs** | Spine group pattern for point-in-time joins on historical batches. **Not yet built.** |
| Scale-out (future) | **PySpark on Hopsworks** | Only if data exceeds single-node memory (100M+ daily transactions). Overkill at current 10M scale. |

---

## 5. Feature Pipeline

### Existing (`generate_synth_data.py`, `compute_derived_features.py`, `synth_utils.py`)

- 5 source FGs generated with 8 fraud schemes and shared join keys
- 43 engineered features in `fraud_derived_features` (rolling windows, z-scores, interaction terms, channel/time/velocity features)
- 12-column `account_risk_profile` from non-monetary debit events

### Changes Required

| Step | Change | File(s) |
|---|---|---|
| **F1** | Regenerate all data (delete FGs/FVs/models first, run `generate_synth_data.py --rows 10000000`, wait for materialization, run `compute_derived_features.py`) | Both scripts |
| **F2** | Set `online_enabled=True` on `trans_crd_authrztn`, `trans_card_authrzn_sig_tran_aggr`, `fraud_derived_features` | `generate_synth_data.py:190,211`, `compute_derived_features.py:155` |
| **F3** | Create card-to-account mapping and join `account_risk_profile` into `fraud_derived_features` | `synth_utils.py`, `compute_derived_features.py` |
| **F4** | Re-run EDA, confirm correlations 0.10-0.30+ | `eda.ipynb` |

---

## 6. Training Pipeline

### Existing (`train.py`)

- Feature view joining `fraud_derived_features` + `trans_crd_authrztn` on trans_id (39 features + label)
- 80/20 train/test split, manual median imputation + sentinel capping
- Semi-supervised IF on non-fraud + HGBT stacker with sqrt oversampling
- Evaluation: classification report, ROC AUC, AP, 5 PNG plots
- Model registration in Hopsworks Model Registry

### Changes Required

| Step | Change | File |
|---|---|---|
| **T1** | Add `transformation_functions` to feature view creation: `impute_median` (3 cols), `robust_scaler` (20 continuous cols), `label_encoder` (2 categorical cols) | `train.py:182-192` |
| **T2** | Fix IF hyperparams: `max_samples=4096`, `contamination=0.008`, consider `n_estimators=1000` | `train.py:68-71` |
| **T3** | Retrain on regenerated data, target F1 > 0.30 | `train.py` |
| **T4** | Add per-fraud-scheme evaluation (precision/recall/F1 per scheme) | `train.py` evaluation section |
| **T5** | Add 5-fold stratified cross-validation for metric confidence intervals | `train.py` |
| **T6** | Integrate autoencoder: train on non-fraud, add recon_error to HGBT stacker features | New: `train_autoencoder.py`, update `train.py` |

---

## 7. Inference Pipeline (Major Gap)

### 7.1 Online Inference (Real-Time)

**New file: `predictor.py`** -- KServe predictor for Hopsworks model serving.

```
Request (trans_id) -> Retrieve feature vector from online store
  -> Apply transformations -> IF scoring -> HGBT scoring -> Return probability
```

Key implementation details:
- `fv.init_serving(training_dataset_version=1)` at init time to load transformation statistics
- `fv.get_feature_vectors(entry=[{"trans_id": id}])` for online feature retrieval
- IF `decision_function()` + HGBT `predict_proba()` for two-stage scoring
- Deploy via `model.deploy(name="fraud_scorer", script_file="predictor.py")`

**Prerequisite**: Feature groups must have `online_enabled=True` (Step F2).

### 7.2 Batch Inference

**New file: `batch_inference.py`** -- Score historical transaction batches.

```
Date range -> fv.get_batch_data(start/end) -> Score all -> Write to fraud_predictions FG
```

Key implementation details:
- Use spine group pattern for point-in-time correct feature retrieval
- Create `fraud_predictions` output feature group (trans_id, fraud_probability, prediction, scored_at)
- Schedule as Hopsworks job (daily or hourly)

### 7.3 On-Demand Feature Computation

Some features can be computed at serving time from the raw transaction event rather than pre-stored:
- `trans_amt_log`, `hour_of_day`, `day_of_week`, `is_night_txn` (from current timestamp)
- `high_risk_score_flag`, `risk_score_product` (from current risk scores)
- `cvv_mismatch`, `is_ecommerce`, `is_contactless_or_token` (from current codes)

Implement as Hopsworks on-demand transformation functions (`@udf`) on the feature view.

---

## 8. Monitoring & Observability

| Component | Implementation | Files |
|---|---|---|
| **Feature drift** | Hopsworks statistics + PSI/KS monitoring on feature view. Key features to watch: `risk_score_product`, `curr_spend_ratio`, `is_ecommerce` channel mix | `train.py` (enable statistics), Hopsworks dashboards |
| **Data quality** | Great Expectations validation suite on `fraud_derived_features`: null checks, fraud rate bounds (0.5%-2%), value ranges | New: `validation.py` |
| **Model performance** | `fraud_model_monitoring` FG tracking: scored volume, predicted fraud rate, avg probability, confirmed fraud rate (when labels arrive) | `batch_inference.py` or `predictor.py` |
| **Alerting** | Materialization job failures, validation failures, drift PSI > 0.25, prediction volume anomalies, fraud rate > 2x baseline | Hopsworks alert config |

---

## 9. Implementation Roadmap

### Phase 0: Data Regeneration (Week 1) -- BLOCKS EVERYTHING

1. Delete all FGs, FVs, models from Hopsworks
2. Run `python3 generate_synth_data.py --rows 10000000`
3. Wait for materialization jobs
4. Run `python3 compute_derived_features.py`
5. Re-run EDA, verify correlations 0.10-0.30+

### Phase 1: Training Improvements (Week 2)

1. Add Hopsworks built-in transformations to feature view (`train.py`)
2. Fix IF hyperparams (max_samples=4096, contamination=0.008)
3. Retrain, verify F1 > 0.30
4. Add per-scheme evaluation and cross-validation

### Phase 2: Online Inference (Week 3)

1. Enable `online_enabled=True` on FGs (re-run generation or API update)
2. Create `predictor.py` with Predict class
3. Create `deploy_predictor.py`
4. Test end-to-end online scoring

### Phase 3: Batch Inference (Week 3-4)

1. Create `batch_inference.py` with spine group pattern
2. Create `fraud_predictions` output FG
3. Test batch scoring on 7-day window
4. Schedule as Hopsworks job

### Phase 4: Autoencoder Integration (Week 4-5)

1. Implement autoencoder (39->20->10->20->39, PyTorch)
2. Train on non-fraud, compute reconstruction error
3. Add `autoencoder_recon_error` to HGBT stacker
4. Evaluate ensemble improvement
5. Update predictor.py for online AE scoring

### Phase 5: Monitoring (Week 5-6)

1. Enable statistics on feature view
2. Create Great Expectations validation suite
3. Create monitoring FG for prediction tracking
4. Configure drift alerts
5. Extend Streamlit dashboard with monitoring panels

### Phase 6: Advanced Models (Week 7+, conditional on new data sources)

1. Card-to-account mapping + account_risk_profile integration
2. VAE (if AE shows >5% F1 lift)
3. Sequence model (requires historical transaction data)
4. GNN (requires device/entity data)

---

## Critical Files

| File | Role | Changes Needed |
|---|---|---|
| `generate_synth_data.py` | Synthetic data generation | `online_enabled=True` (lines 190, 211) |
| `synth_utils.py` | Shared utilities (generation, feature computation, scoring) | Account mapping integration |
| `compute_derived_features.py` | Derived feature pipeline | `online_enabled=True` (line 155), join account_risk_profile |
| `train.py` | Training pipeline | Transformations, IF hyperparams, per-scheme eval, CV |
| `app.py` | Streamlit dashboard | Monitoring panels (Phase 5) |
| `predictor.py` | **NEW** -- Online inference predictor | Full implementation (Phase 2) |
| `deploy_predictor.py` | **NEW** -- Predictor deployment | Full implementation (Phase 2) |
| `batch_inference.py` | **NEW** -- Batch scoring pipeline | Full implementation (Phase 3) |
| `train_autoencoder.py` | **NEW** -- Autoencoder training | Full implementation (Phase 4) |
| `validation.py` | **NEW** -- Data quality validation | Full implementation (Phase 5) |

## Verification

- **Phase 0**: EDA correlations 0.10-0.30+ (vs current <0.03)
- **Phase 1**: F1 > 0.30 (vs current 0.092); per-scheme precision/recall reported
- **Phase 2**: End-to-end online scoring returns fraud probability in <200ms
- **Phase 3**: Batch inference scores 7-day history and writes to `fraud_predictions` FG
- **Phase 4**: Ensemble F1 improves over IF-only baseline
- **Phase 5**: Drift alerts fire when feature distributions shift beyond PSI threshold
