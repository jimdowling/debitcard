# Isolation Forest Fraud Detection Pipeline - Skills & Hints

Step-by-step guide for building, training, and deploying the isolation forest
anomaly detection model for debit card transaction fraud.

---

## 1. EDA (Exploratory Data Analysis)

**Notebook**: `eda.ipynb` (executed output: `eda_output.ipynb`)

**Run with papermill**:
```bash
uv pip install --python /srv/hops/venv/bin/python3 papermill ipykernel seaborn polars
python3 -m ipykernel install --user --name python3
python3 -m papermill eda.ipynb eda_output.ipynb --no-progress-bar
```

**Key steps**:
- Connect to Hopsworks and load all 7 feature groups as Pandas DataFrames
- Inspect shapes, dtypes, and head of each feature group
- Analyze label distribution (`final_fraud_flag` in `fraud_derived_features`)
- Identify missing data per column per feature group
- Plot distributions of continuous, discrete, and categorical features
- Compute correlations with fraud label
- Compare feature distributions for fraud vs legitimate transactions

**Key EDA findings** (written to Excel "EDA" tab):
- `final_fraud_flag` has 0.8% fraud rate (8,031 fraud / 991,969 legit)
- `wkly_sig_trans_amt` / `wkly_sig_trans_spnd_ratio` have 11.6% NULL (asof join edge cases)
- `amt_zscore_vs_card` has 0.6% NULL
- All other features are 0% NULL after join key fix
- 38 numeric features available from `fraud_derived_features`

**Write findings to Excel**:
```python
import openpyxl
wb = openpyxl.load_workbook("1.1.2 FTI Pipeline Agent Demo (1).xlsx")
ws = wb.create_sheet("EDA")
ws["A1"], ws["B1"] = "Notebook Path", "EDA Key Findings"
ws["A2"] = "/hopsfs/Users/meb10000/pnc/eda_output.ipynb"
ws["B2"] = findings_text
wb.save("1.1.2 FTI Pipeline Agent Demo (1).xlsx")
```

---

## 2. Fixing Synthetic Data Join Keys

**Problem**: `generate_feature_data.py` generated each table independently with
different RNG states, producing non-overlapping `(crd_num, trans_dt)` pairs.
Cross-table joins in `compute_derived_features.py` produced NULLs.

**Fix** (3 changes to `generate_feature_data.py`):

1. **Pre-generate shared keys in `main()`**:
```python
shared_card_indices = power_law_indices(rng, len(card_pool), trans_rows)
shared_crd_nums = card_pool[shared_card_indices]
shared_trans_dts = random_timestamps(rng, trans_rows)
```

2. **Pass shared keys to both generators** via batch offset trackers:
```python
trans_offset = [0]
def _trans_generator(n):
    s = trans_offset[0]
    trans_offset[0] += n
    return generate_trans_crd_authrztn(n, ...,
        shared_crd_nums=shared_crd_nums[s:s+n],
        shared_trans_dts=shared_trans_dts[s:s+n])
```

3. **Fix `dbt_crd_trans_dly_aggr_crd`**: accept `transaction_cards` param (unique
   cards from shared keys), extend date range from 90 to 365 days.

4. **Fix nullable string columns**: use Python lists instead of `np.where(..., None, ...)`
   to ensure proper Polars type inference across batches.

**After regenerating**: Delete all FGs, feature views, and models first. Wait for
materialization jobs before running `compute_derived_features.py`.

---

## 3. Feature View Creation

**Script**: `train_isolation_forest.py` (Step 2)

**Hopsworks API pattern**:
```python
fg_derived = fs.get_feature_group("fraud_derived_features", version=1)
fg_trans = fs.get_feature_group("trans_crd_authrztn", version=1)

query = fg_derived.select(DERIVED_FEATURES + [LABEL_FEATURE]).join(
    fg_trans.select(TRANS_FEATURES),
    on=["trans_id"],  # common join key (PK of both FGs)
)

fv = fs.get_or_create_feature_view(
    name="fraud_isolation_forest_fv",
    version=1,
    query=query,
    labels=["final_fraud_flag"],
    transformation_functions=[...],
    description="...",
)
```

**Features selected** (43 total):
- 38 from `fraud_derived_features`: engineered amount/risk/velocity/time/channel
  features + cross-table features (curr_spend_ratio, dispute_per_device, etc.)
- 5 from `trans_crd_authrztn`: raw risk scores, categorical (network, MCC), velocity
- Label: `final_fraud_flag` (0.8% fraud rate)

---

## 4. Feature Transformations

**Built-in transformations from `hsfs.builtin_transformations`**:

| Transformation | Features | Why |
|---|---|---|
| `impute_median` | `amt_zscore_vs_card`, `wkly_sig_trans_amt`, `wkly_sig_trans_spnd_ratio` | 0.6-11.6% missing values |
| `robust_scaler` | 20 continuous features | IQR-based scaling handles outliers in amount, distance, time, ratio features |
| `label_encoder` | `trans_auth_ntwrk_id`, `mrch_ind_clsfcn_code` | Convert categorical strings to integers |

**Hints**:
- Import: `from hsfs.builtin_transformations import robust_scaler, label_encoder, impute_median`
- Each function takes a feature name: `robust_scaler("trans_amt_log")`
- Statistics are computed from training data and applied at serving time
- After transformations, fill remaining NaNs with `fillna(0)` as safety net

---

## 5. Train/Test Split

**Hopsworks API pattern**:
```python
X_train, X_test, y_train, y_test = fv.train_test_split(
    test_size=0.2,
    description="80/20 random split for isolation forest",
)
```

**Hints**:
- Returns `(X_train, X_test, y_train, y_test)` with labels from `final_fraud_flag`
- Transformations automatically applied to returned DataFrames
- Extract labels: `y_test_arr = y_test.values.ravel().astype(int)`

---

## 6. Train Isolation Forest

```python
from sklearn.ensemble import IsolationForest

model = IsolationForest(
    n_estimators=200,
    contamination=0.008,  # matches 0.8% fraud rate
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train)  # unsupervised — labels NOT used for training
```

**Hints**:
- `decision_function()` returns anomaly scores (lower = more anomalous)
- `predict()` returns -1 for anomalies, 1 for normal
- Convert: `y_pred = (model.predict(X_test) == -1).astype(int)`
- `model.offset_` is the decision threshold

---

## 7. Evaluation

**Ground truth**: `final_fraud_flag` from the feature view's train/test split.

**Metrics**:
- Precision, recall, F1 against ground truth
- ROC AUC, Average Precision (using `-anomaly_scores` for ranking)
- Feature importance (mean absolute difference anomaly vs normal)

**Evaluation plots (PNG)**:
- `anomaly_score_distribution.png`
- `confusion_matrix.png`
- `roc_curve.png`
- `precision_recall_curve.png`
- `feature_importance.png`

---

## 8. Model Registration

```python
import joblib
joblib.dump(model, "fraud_isolation_forest_model/isolation_forest_model.pkl")

mr = project.get_model_registry()
hw_model = mr.python.create_model(
    name="fraud_isolation_forest",
    metrics=metrics,
    description="...",
    input_example=X_train.head(1),
    feature_view=fv,
    training_dataset_version=1,
)
hw_model.save("fraud_isolation_forest_model")
```

**Hints**:
- `model.save()` moves files to registry by default
- Use `keep_original_files=True` to keep local copies
- Download later: `model.download(local_path="./model")`

---

## 9. Project File Layout

```
pnc/
  generate_feature_data.py         # Synthetic data generation (5 source FGs)
  compute_derived_features.py      # Feature engineering (2 derived FGs)
  eda.ipynb                        # EDA notebook (source)
  eda_output.ipynb                 # EDA notebook (executed)
  train_isolation_forest.py        # Training pipeline (FV + model + registry)
  requirements.txt                 # Data generation dependencies
  training-requirements.txt        # Training pipeline dependencies
  SKILLS.md                        # This file
  1.1.2 FTI Pipeline Agent Demo (1).xlsx  # Spec with EDA tab
  fraud_isolation_forest_model/    # Model artifacts (uploaded to registry)
    isolation_forest_model.pkl
    feature_list.json
    images/
      anomaly_score_distribution.png
      confusion_matrix.png
      roc_curve.png
      precision_recall_curve.png
      feature_importance.png
```

---

## 10. Feature Groups Reference

| Feature Group | PK | Rows | Key Features |
|---|---|---|---|
| `trans_crd_authrztn` | trans_id | 1M | Raw authorization: amounts, risk scores, MCC, network, CVV |
| `trans_card_authrzn_sig_tran_aggr` | crd_num, trans_dt | 1M | Aggregations: queued counts, disputes, fraud indicators |
| `dbt_crd_trans_dly_aggr_crd` | crd_num, aggr_dt | ~99K | Daily: weekly spend amounts and ratios |
| `acct_ttl_tax_cert` | acct_id | 50K | Account reference: close dates |
| `debit` | event_id | ~500K | Non-monetary events: phone/address changes, lost cards |
| `fraud_derived_features` | trans_id | 1M | 43 engineered features for isolation forest |
| `account_risk_profile` | acct_id | ~20K | Per-account risk: event velocity, change flags |

**Join key alignment**: `trans_crd_authrztn` and `trans_card_authrzn_sig_tran_aggr`
share identical `(crd_num, trans_dt)` pairs (pre-generated in `main()`).
`dbt_crd_trans_dly_aggr_crd` uses the same card pool with 365-day coverage.
