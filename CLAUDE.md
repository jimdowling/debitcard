
# Isolation Forest Fraud Detection Pipeline 

Step-by-step guide for building, training, and deploying the isolation forest
anomaly detection model for debit card transaction fraud.
It consists of: 
 * a synthetic data generation program and a eature pipeline
 * a training pipeline
 * an inference pipeline

---

# Feature Pipelines

## 0. Synthetic Data Generation
Write a polars program to create Tables/DataFrames for the source table names and columns in the file data/synthetic_source_data.csv. A version of the program may already exist in generate_syth_data.py. 

You should first analyze the column/table names to identify what they mean - this is the domain of debit card transactions and fraud. You should write a configurable number of rows, but default to 10m rows for the trans_crd_authrztn feature group. Pick a reasonable relative number of rows for the other DataFrames. Column values should be realistic - drawn from reasonable distributions for the target domain. 

In general, you should use Polars 'withColumn' operations to efficiently create synthetic data - do not use for loops unless you absolutely have to. You can use the Faker library, but prefer a more efficient solution using withColumn if available.

Write the DataFrames to Feature Groups in Hopsworks.  Add descriptions to both feature groups and columns. See $HOME/hopsworks-api for the Hopsworks api. Load the hops_fg skill. Use the python API to write to offline feature groups in the Polars program (wait until finished inserting before going to next feature group). 

 CRITICAL: Tables that will be joined together downstream MUST share consistent join keys. Specifically:
 - trans_crd_authrztn and trans_card_authrzn_sig_tran_aggr represent the same transactions (1:1 relationship). They MUST use identical (crd_num, trans_dt)
  pairs. Pre-generate these shared keys in main() before creating any generators, then pass them to both table generators.
 - dbt_crd_trans_dly_aggr_crd aggregates daily card activity. Its crd_num values MUST be drawn from the same cards used in the transaction tables (use the
  unique cards from the shared keys). Its date range MUST cover the full transaction date range (365 days, not just 90).
 - Use batch offset trackers so that multi-batch insertion correctly slices from the pre-generated shared arrays.
 - Nullable string columns (falcon_wallet_id, trans_tkn_rqstr_id) should be built as Python lists (not np.where(..., None, ...)) to ensure proper string/null
  type inference in Polars.

When you mark a card transaction as fraudulent, it should be from one of the following fraud schemes. You will need to generate a sequence of transactions to simulate such a fraud scheme: Velocity spikes, Card testing behavior, Geographic or channel inconsistency, Merchant or category anomalies, Amount anomalies, Unusual time-of-day behavior, High decline-to-approval ratio, Cross-entity linking.

## 1. Compute Derived Features from Synthetic Data

Write another Polars program, compute_derived_features.py, that computes the values in the feature column as features in one or more new feature groups. You should use the feature groups just created as data sources for the new feature group(s).  Also, present a plan for any new features that you think might be useful for the prediction problem of fraud for debit card transactions. We will train an isolation forest anomaly detection model with all of the original columns and these new features. If you create a feature group with data from another feature group, be sure to add it as a parameter in the 'parents' of the derived feature group at creation time.


**Problem**: `generate_synth_data.py` generated each table independently with different RNG states, producing non-overlapping `(crd_num, trans_dt)` pairs.  Cross-table joins in `compute_derived_features.py` produced NULLs.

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

### Fraud Signal Strength (2026-04-05 update)

**Problem**: Synthetic fraud patterns had max correlation of 0.025 with the fraud label.
The IF couldn't detect fraud because fraud transactions didn't look like outliers — legit
baselines were too spread out (e.g., risk scores beta(2,8)*999 reaching 500+), and fraud
overlays only touched 2-3 features per scheme.

**Fix** (two-pronged approach in `generate_synth_data.py`):

1. **Tightened legit baselines** — all distributions narrowed so the "normal" population
   is concentrated:
   - Risk scores: `beta(1.2, 20)` → 95%+ below 150 (was `beta(2,8)` reaching 500+)
   - CVV match: 92-93% "M" (was 70-75%)
   - Queue flag: 1% "Y" (was 5%)
   - Velocity: Poisson(2) 24hr count (was Poisson(5))
   - Decision: 95% "A" (was 85%)
   - Travel distance: exponential(10), capped at 200mi (was exp(30), cap 5000)
   - E-commerce: 80% blank/in-person (was 90% e-commerce)
   - Amounts: lognormal(3.5, 0.8) capped at $2000 (was sigma=1.2, cap $10000)
   - Account/card age: skewed toward mature (min 180d account, min 30d plastic)
   - Fraud indicators: zero baseline (was random 0.5-0.8% positive)

2. **Universal fraud signature** (`_apply_universal_fraud_signature`): After all
   per-scheme overlays, every fraud transaction gets defaults (if not already set
   by the scheme) for:
   - Risk scores: 500-950 (both VAA and Falcon)
   - CVV mismatch: 70% chance of "N"
   - Queue flag: 80% chance of "Y"
   - E-commerce code: 60% chance set
   - Entry mode: 50% "09" (e-com), 25% "80"/"81" (token)
   - Travel distance: 200-3000 miles
   - Cash velocity: $500-$5000
   - Transaction amount: lognormal(6.0, 1.0) (~$400 median)
   - 24hr velocity: 8-25 transactions
   - Sig queued counts: 3-12 (6hr), 5-20 (24hr)
   - Spend ratio: 4.0-15.0x
   - Token/device counts: 4-15 per card, 8-30 total
   - Declined amounts: lognormal(5, 1)

3. **Stronger per-scheme overlays**: scheme-specific values pushed further into
   outlier territory (e.g., velocity spike: 20-50 txns instead of 10-20; falcon
   scores 800-999 instead of 400-800; spend ratios 6-20x instead of 3-8x).

**Expected impact**: Fraud transactions now differ from legit by 5-50x on multiple
features simultaneously, creating strong multi-dimensional outliers for IF detection.
Expected correlations: 0.10-0.30+ (was max 0.025).

---


# Training Pipeline

## 1.  EDA (Exploratory Data Analysis)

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
- **NOTE**: EDA findings above are from the pre-signal-strength-fix data.
  After regenerating with the updated `generate_synth_data.py`, correlations
  should be 0.10-0.30+ and distributions will show clear fraud/legit separation.
  Re-run EDA after regeneration.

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


## 2. Feature View Creation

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

## 3. Feature Transformations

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

## 4. Train/Test Split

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

## 5. Train Isolation Forest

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

## 6. Evaluation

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

## 7. Model Registration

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

---


# Inference Pipeline


# 1. 

