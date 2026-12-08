# Debit Card Fraud Detection — FTI Pipelines on Hopsworks

Hello

An end-to-end fraud-detection ML system on the Hopsworks Feature Store, organized
around the **Feature / Training / Inference (FTI)** pattern. It generates
synthetic debit-card authorizations with realistic injected fraud schemes,
engineers features (batch + streaming), trains an Isolation Forest anomaly
detector, and serves it three ways: a Streamlit scoring dashboard, a KServe
model deployment, and a long-running fraud-triage agent deployment.

## Repository layout

```
.
├── src/
│   ├── notebooks/            # Exploratory data analysis
│   │   ├── eda.ipynb               # EDA notebook (source)
│   │   └── eda_output.ipynb        # Executed output (papermill)
│   ├── utils/                # Shared, importable library code
│   │   ├── synth_utils.py          # Entity pools, samplers, fraud overlays,
│   │   │                           #   feature computations, batch scoring
│   │   └── superset_auth_dashboard.py  # Superset auth-FG dashboard builder
│   ├── batch-features/       # Batch feature pipelines
│   │   ├── generate_synth_data.py  # Synthetic source data -> 5 source FGs
│   │   ├── compute_derived_features.py  # Source FGs -> derived feature FGs (+ GE rule)
│   │   └── compute_batch_features.py    # Slow-moving baselines for online lookup
│   ├── dbt-fraud/            # dbt/Trino batch fraud pipeline + dashboard
│   │   ├── fraud_batch_dbt/         # dbt project, SQL model, and tests
│   │   ├── run_dbt_batch_features.py # SQL model -> Hopsworks feature group
│   │   ├── dbt_run_graph.py         # dbt artifacts -> run_graph.json + execution_graph.html
│   │   ├── vendor/                  # cytoscape.js + dagre, inlined into the graph page
│   │   └── build_superset_dashboard.py # Superset fraud analytics
│   ├── streaming-features/   # Real-time feature pipelines + job deployment
│   │   ├── stream_producer.py      # 24x7 producer -> trans_crd_authrztn_online
│   │   ├── streaming_aggregations.py   # PySpark structured streaming aggregates
│   │   ├── streaming_model.py       # Streaming model features, training, and scoring
│   │   ├── train_streaming_model.py # Train from the online aggregate snapshot
│   │   └── deploy_jobs.py          # Create the 7 Hopsworks jobs
│   ├── train/                # Training pipeline
│   │   └── train.py                # Feature view, split, train IF, register model
│   ├── inference/            # Inference / serving
│   │   ├── app.py                  # Streamlit scoring dashboard
│   │   ├── deploy_app.py           # Deploy app.py as a Hopsworks app
│   │   ├── streaming-app.py        # Live dashboard over streaming features
│   │   ├── deploy_streaming_app.py # Deploy the independent streaming app
│   │   ├── deploy_model.py         # Deploy the model as a KServe deployment
│   │   └── fraud_predictor.py      # KServe predictor script for the model
│   ├── agents/               # Agent deployments
│   │   ├── fraud_triage_agent.py   # Heartbeat + HTTP triage API on port 8080
│   │   └── deploy_agent.py         # Deploy it as a Hopsworks agent deployment
│   └── governance/           # Artifact governance metadata
│       └── apply_eu_ai_act_tags.py # EU AI Act schema and realistic tag values
├── cc_authrztn_dashboard/    # Standalone dashboards for trans_crd_authrztn
│   ├── app.py                      # Streamlit exploratory dashboard
│   ├── deploy.py                   # Deploy app.py as a Hopsworks app
│   ├── build_meta_fgs.py           # Materialise feature-store metadata as FGs
│   ├── superset_dashboard.py       # Superset dashboard (mirrors the Streamlit app)
│   ├── superset_meta_dashboard.py  # Superset dashboard over the metadata FGs
│   └── superset_meta_mysql.py      # Superset dashboard sourced from MySQL metadata
├── okr_dashboards/           # Executive OKR dashboards from platform metadata
│   ├── tag_feature_groups.py       # 1. Tag FGs (lifecycle_status, team_owner)
│   ├── build_okr_meta_fgs.py       # 2. MySQL metadata -> okr_* meta FGs
│   ├── build_okr_dashboards.py     # 3. Superset OKR charts + tabbed dashboard
│   ├── create-okr-dashboards.sh    # Runs steps 1-3 in order
│   ├── okrs.md                     # OKR specification
│   └── README.md                   # OKR dashboards guide
├── eu_ai_act_demo/           # Standalone EU AI Act tagging demo: a credit-scoring
│                             #   pipeline run as Hopsworks jobs, every artifact
│                             #   tagged at creation (see its README.md)
├── tests/                    # Unit tests (pytest)
├── data/                     # Synthetic source-data spec (CSV)
├── AUTO_RESEARCH.md          # Spec for an LLM-driven training-experiment loop
├── run_exp.sh                # Experiment helper: run train.py, print key metrics
├── results.tsv               # Experiment results log
├── conftest.py               # Puts src/ dirs on sys.path for pytest
├── requirements.txt          # Data-generation / feature deps
├── training-requirements.txt # Training + EDA deps
├── app-requirements.txt      # Streamlit app deps
├── streaming-app-requirements.txt # Streaming Streamlit app deps
└── test-requirements.txt     # Test deps
```

### A note on imports

The pipeline modules import each other by **flat, top-level name**
(`from synth_utils import ...`, `from generate_synth_data import ...`). This is
deliberate: Hopsworks jobs co-locate their dependency files flat in the runtime
working directory (via the job `files` field), so flat imports are what works at
runtime. To make the same imports resolve when running locally from the
reorganized `src/` tree, each entry-point script prepends its sibling `src/`
directories to `sys.path` at startup, and `conftest.py` does the same for tests.
You can also just set `PYTHONPATH` (see below).

## Setup

The Hopsworks Python environment lives at `/srv/hops/venv`. Install deps into it:

```bash
PY=/srv/hops/venv/bin/python3
uv pip install --python $PY -r requirements.txt
uv pip install --python $PY -r training-requirements.txt   # for EDA + training
```

When running scripts locally (outside a Hopsworks job), put the source dirs on the path:

```bash
export PYTHONPATH="src/utils:src/batch-features:src/streaming-features:src/dbt-fraud:src/train:src/inference:src/agents:src/governance"
```

(The scripts also self-bootstrap this, so plain `python3 src/.../script.py` works too.)

## Running the pipelines

All scripts authenticate with `hopsworks.login()` and assume they run inside the
Hopsworks project (or with a configured API key).

### 1. Feature pipeline — generate source data

```bash
python3 src/batch-features/generate_synth_data.py                 # 5M txns (default)
python3 src/batch-features/generate_synth_data.py --rows 100000   # smaller run
python3 src/batch-features/generate_synth_data.py --tables trans_crd_authrztn,debit
```

Writes 5 source feature groups: `trans_crd_authrztn`,
`trans_card_authrzn_sig_tran_aggr`, `dbt_crd_trans_dly_aggr_crd`,
`acct_ttl_tax_cert`, `debit`.

### 2. Feature pipeline — compute derived features

```bash
python3 src/batch-features/compute_derived_features.py            # full run
python3 src/batch-features/compute_derived_features.py --dry-run  # compute + print, no writes
```

Reads the 5 source FGs and writes `account_risk_profile` and
`fraud_derived_features` (per-transaction, 43 engineered columns, label
`final_fraud_flag`).

**Data validation (Great Expectations).** `fraud_derived_features` is 1:1 with
`trans_crd_authrztn` (shared key `trans_id`), so a correct run produces exactly
one derived row per source transaction. The pipeline enforces this two ways:

1. A **deterministic completeness guard** compares the derived row count against
   the `trans_crd_authrztn` source count and **aborts the run** on any mismatch
   (no Great Expectations install required).
2. A **Great Expectations `ExpectationSuite`** is attached to the
   `fraud_derived_features` feature group as a stored data-quality contract:
   - `expect_table_row_count_to_equal(<source row count>)` — no source rows
     dropped/duplicated by the joins;
   - `expect_column_values_to_not_be_null("trans_id")` — every derived row keeps
     its source key.
   When Great Expectations is installed in the runtime, the suite is validated
   against the full frame after insertion and the report is saved to Hopsworks.

### 3. Batch baselines (for the real-time system)

```bash
python3 src/batch-features/compute_batch_features.py              # write online baseline FGs
python3 src/batch-features/compute_batch_features.py --dry-run
```

### 4. dbt/Trino batch fraud features

Runs in the stock `dbt-pipeline` environment, which already ships `dbt-core` and
`dbt-trino`. No environment needs to be built. The pipeline expects this
repository at `<project home>/debitcard`.

Build the SQL model in Trino and ingest its output as the offline
`dbt_batch_fraud_features` feature group:

```bash
python3 src/dbt-fraud/run_dbt_batch_features.py
```

The model produces one row per card and active day. It includes daily risk,
velocity, amount, decline and diversity features, trailing 7/30-active-day
features, and a nullable next-active-day fraud label. Trino credentials and the
cluster CA are obtained from the logged-in Hopsworks project at runtime and are
not stored in the repository.

The run is `dbt compile` (model SQL), `dbt build` (data tests), then the Trino
to feature-group ingestion. Each invocation writes its dbt artifacts into its
own target directory so a later run never overwrites `run_results.json`:
`Resources/dbt_runs/<job name>/<execution id>/` inside a Hopsworks job,
`src/dbt-fraud/artifacts/run-<timestamp>/` elsewhere, or the path given with
`--target-dir`. Besides the standard dbt artifacts (`manifest.json`,
`run_results.json`, `compiled/`, `logs/dbt.log`) the directory gets:

- `run_graph.json`: manifest and run results joined on `unique_id` into one
  stable document (DAG, per-node status, timing, failing-row counts, compiled
  SQL, plus the ingestion step as an external node).
- `execution_graph.html`: a self-contained cytoscape.js page over
  `run_graph.json` (dagre layout, nodes colored by status, tests attached to
  their model, side panel with compiled SQL, timing and errors). The vendored
  cytoscape/dagre libraries in `src/dbt-fraud/vendor/` are inlined, so the page
  opens anywhere, including the Hopsworks dataset browser and the
  `Execution graph` dialog on the job's executions page.

Create or refresh the Superset dashboard after the feature group is materialized:

```bash
python3 src/dbt-fraud/build_superset_dashboard.py
```

### 5. Streaming features (deployed Hopsworks jobs)

```bash
python3 src/streaming-features/deploy_jobs.py     # create the 7 jobs (not started)
```

Creates `debitcard_stream_producer` (PYTHON, 24x7 at 5 rows per second), `debitcard_streaming_aggr`
(PYSPARK, 24x7), `debitcard_batch_features` (PYTHON, scheduled),
`debitcard_streaming_model_train` (PYTHON, on demand),
`debitcard_dbt_batch_fraud` (PYTHON, scheduled),
`debitcard_superset_dashboard` (PYTHON, on demand), and
`debitcard_governance_tags` (PYTHON, on demand). The producer and aggregator
must run as deployed jobs because Kafka and Structured Streaming are not
supported in the terminal Spark session. Start the producer before the
aggregator. Schedule the dbt job after source feature ingestion.

Train the streaming-specific Isolation Forest after the aggregate feature group
contains at least 100 cards:

```bash
python3 src/inference/deploy_streaming_app.py --prepare-only
```

Then run `debitcard_streaming_model_train` from the Hopsworks Jobs UI. This
registers `debitcard_streaming_isolation_forest`. It does not modify or use the
batch feature view or the `fraud_isolation_forest` model. The preparation step
creates `debit-streaming-train` from the feature-pipeline image for the training
job and `debit-streaming` from the app-pipeline image for Streamlit.

### 6. EU AI Act governance tags

Register the global `eu_ai_act` tag schema and attach a realistic assessment to
the example's feature groups and registered fraud models:

```bash
python3 src/governance/apply_eu_ai_act_tags.py
```

Creating the global schema requires the Hopsworks platform-administrator role.
The example classifies the system as minimal or no risk because Annex III point
5(b) excludes financial-fraud detection from its high-risk creditworthiness use
case. The tag records human oversight and requires reassessment if the output is
later used for creditworthiness or independent denial of an essential service.

A separate, self-contained variant of this demo lives in
[`eu_ai_act_demo/`](./eu_ai_act_demo/README.md): a credit-scoring pipeline run
as Hopsworks jobs where every artifact (dataset, jobs, feature groups, feature
view, training data, model, deployment) is tagged at creation time.

### 7. EDA

```bash
PY=/srv/hops/venv/bin/python3
uv pip install --python $PY papermill ipykernel seaborn polars
$PY -m ipykernel install --user --name python3
cd src/notebooks
$PY -m papermill eda.ipynb eda_output.ipynb --no-progress-bar
```

### 8. Training pipeline

```bash
python3 src/train/train.py
```

Builds the feature view, takes an 80/20 split, trains the Isolation Forest
(+ HistGradientBoosting stacker), evaluates, saves plots, and registers the
`fraud_isolation_forest` model in the Model Registry.

### 9. Inference — scoring dashboard

```bash
python3 src/inference/deploy_app.py            # deploy + start the Streamlit app
python3 src/inference/deploy_app.py --stop     # stop
python3 src/inference/deploy_app.py --delete   # delete
```

### 10. Streaming inference dashboard

```bash
python3 src/inference/deploy_streaming_app.py            # deploy + start
python3 src/inference/deploy_streaming_app.py --stop     # stop
python3 src/inference/deploy_streaming_app.py --delete   # delete
```

The streaming dashboard is a separate Hopsworks app named
`fraud_streaming_dashboard`. It polls `card_realtime_aggr_online`, scores the
current per-card snapshot, and reports online-read, model-prediction,
per-card, and combined latency. The original `app.py`, its feature pipelines,
and its training pipeline remain independent.

### 11. Inference — KServe model deployment

```bash
python3 src/inference/deploy_model.py            # deploy + start
python3 src/inference/deploy_model.py --stop     # stop
python3 src/inference/deploy_model.py --delete   # delete
```

Deploys the registered `fraud_isolation_forest` model as a KServe deployment
named `frauddetector`, serving through `src/inference/fraud_predictor.py`. The
predictor loads the `{"if_model", "hgbt_model"}` artifact registered by
`train.py`; when the supervised HGBT stacker is present its probability drives
the fraud decision, otherwise the Isolation Forest decision function alone does.

### 12. Fraud triage agent deployment

```bash
python3 src/agents/deploy_agent.py            # deploy + start
python3 src/agents/deploy_agent.py --stop     # stop
python3 src/agents/deploy_agent.py --delete   # delete
```

Deploys `fraud_triage_agent.py` as a long-running Hopsworks agent deployment
named `fraudtriage` (in the stock `python-agent-pipeline` environment). It
serves a small HTTP API on port 8080 (`GET /` for status, `POST /triage` with
`{"amount": <float>}` for a verdict) and logs a heartbeat once per second, so
the deployment produces a steady live-log stream and a log archive on every
stop, restart, or scale-to-zero.

## Dashboards

Two self-contained dashboard suites live at the top level (independent of the FTI
pipelines above):

- **`cc_authrztn_dashboard/`** — Streamlit and Superset dashboards over the
  `trans_crd_authrztn` feature group, plus helpers that materialise feature-store
  metadata as small feature groups so Superset can chart it via Trino. Deploy the
  Streamlit app with `python3 cc_authrztn_dashboard/deploy.py`.
- **`okr_dashboards/`** — turns Hopsworks feature-store **metadata** into an
  executive **OKR dashboard** in Superset. Run the three steps in order with
  `okr_dashboards/create-okr-dashboards.sh` (tag feature groups → build `okr_*`
  meta feature groups → build the Superset charts and tabbed dashboard). See
  [`okr_dashboards/README.md`](./okr_dashboards/README.md) for details.

## Running the tests

```bash
PY=/srv/hops/venv/bin/python3
uv pip install --python $PY -r test-requirements.txt
$PY -m pytest tests/ -v
```

`conftest.py` adds the `src/` program directories to `sys.path`, so no
`PYTHONPATH` is needed for tests.

The suite covers:
- `tests/test_compute_derived_features.py` — the derived-feature computations
  (account risk profile + per-transaction engineered features).
- `tests/test_synth_utils.py` — the entity-pool/sampling helpers (shape, format,
  value ranges, power-law skew, determinism under a fixed seed).
- `tests/test_expectations.py` — the Great Expectations completeness contract for
  `fraud_derived_features`.
- `tests/test_dbt_batch_features.py` — the dbt/Trino batch-feature ingestion.
- `tests/test_dbt_run_graph.py` — the dbt run-graph JSON and execution-graph
  HTML rendering.
- `tests/test_superset_dashboard.py` — the Superset fraud dashboard builder.
- `tests/test_eu_ai_act_tags.py` — the EU AI Act tag schema and tag values.
- `tests/test_streaming_model.py` — the streaming model's feature prep, training,
  and scoring.

Run a single file or test:

```bash
$PY -m pytest tests/test_expectations.py -v
$PY -m pytest tests/test_synth_utils.py::test_power_law_indices_in_range_and_skewed -v
```
