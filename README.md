# Debit Card Fraud Detection — FTI Pipelines on Hopsworks

Hello

An end-to-end fraud-detection ML system on the Hopsworks Feature Store, organized
around the **Feature / Training / Inference (FTI)** pattern. It generates
synthetic debit-card authorizations with realistic injected fraud schemes,
engineers features (batch + streaming), trains an Isolation Forest anomaly
detector, and serves it three ways: a Streamlit scoring dashboard, a KServe
model deployment, and a long-running fraud-triage agent deployment.

## Run it from your laptop with GitHub Copilot CLI

This section runs the synthetic data, batch feature, streaming feature and
training pipelines against a Hopsworks cluster from a laptop, with GitHub
Copilot CLI as the agent that runs and changes them. Every step shows the
plain command and a Copilot prompt that does the same. To run the pipelines
inside a Hopsworks terminal instead, see [Setup](#setup) and
[Running the pipelines](#running-the-pipelines).

### Prerequisites

- A Hopsworks project and an API key for it (Hopsworks UI: Account settings,
  API keys, with all scopes).
- [uv](https://docs.astral.sh/uv/) and Python 3.12.
- GitHub Copilot CLI, signed in:

  ```bash
  npm install -g @github/copilot
  copilot login
  ```

### 1. Environment and skills

```bash
git clone git@github.com:jimdowling/debitcard.git
cd debitcard

uv venv --python 3.12
source .venv/bin/activate

uv pip install "hopsworks[python]"
uv pip install -r requirements.txt -r training-requirements.txt "scikit-learn==1.8.0"

hops skills install --agent copilot
```

`hops skills install --agent copilot` copies the Hopsworks skills (feature
groups, feature views, jobs, training, synthetic data, ...) into
`.agents/skills/`, where Copilot discovers them:

```
$ hops skills install --agent copilot
✓ copilot: 183 added in .agents/skills/
$ copilot skill list | grep -c '^  hops-'
36
```

It writes into the current directory, so run it from the repository root.
`.agents/` is not in `.gitignore`; add it to `.git/info/exclude` if you do not
want to commit the skills.

`scikit-learn==1.8.0` matches the version in the cluster's training and model
serving images, so a model pickled on the laptop loads in a Hopsworks
deployment.

Install the client release that matches your cluster's minor version
(`uv pip install "hopsworks[python]==5.3.*"` for a 5.3 cluster) when PyPI has
it. Until then the newest client works, with a compatibility warning at every
login: the steps in this section ran with client 5.2.5 against a 5.3 cluster.

Check the install with the unit tests (no cluster needed):

```bash
python -m pytest tests -q
# 95 passed, 42 warnings
```

### 2. Connect to Hopsworks

The pipeline scripts call `hopsworks.login()`, which reads its connection from
environment variables; the `hops` CLI reads the same variables. Put them in
`.env` (already in `.gitignore`) and export them in the shell you start Copilot
from:

```bash
cat > .env <<'EOF'
HOPSWORKS_HOST=<hopsworks host name or IP, no https://>
HOPSWORKS_PROJECT=<project name>
HOPSWORKS_API_KEY=<api key>
HOPSWORKS_HOSTNAME_VERIFICATION=true
EOF

set -a; source .env; set +a
hops project info
```

Set `HOPSWORKS_HOSTNAME_VERIFICATION=false` only for a cluster reached by IP
or with a self-signed certificate. `hops setup` and `hops login` save a key to
`~/.hops.toml` for the CLI only; the Python scripts still need the environment
variables.

Copilot sees whatever its shell commands print, so use an API key scoped to a
demo project.

The laptop needs more than the REST host. Writes to offline feature groups go
straight to HopsFS (the NameNode on port 8020 and the DataNodes), writes to
online feature groups go to Kafka, feature group reads go to the Arrow Flight
server and `deployment.predict()` goes to the model serving ingress, each at
the address the cluster hands the client. All of them must be reachable from
the laptop.

Run one Hopsworks program at a time on the laptop. Every client logged in as
you to the same project shares the certificate folder `/tmp/<host>/<project>/<user>` and
deletes it when it exits, so a `hops` command in a second terminal makes a
running pipeline fail with `Connection to HopsFS failed after 3 attempts`. To
work in a second terminal, give it its own folder:

```bash
export HOPSWORKS_CERT_FOLDER=$HOME/.hopsworks-certs-2
```

### 3. Start Copilot

```bash
copilot                                          # interactive; trust the folder when asked
copilot -p "<prompt>" --allow-all-tools          # one prompt, then exit
```

Copilot inherits the activated `.venv` and the exported `HOPSWORKS_*`
variables, so `python` and `hops` in its shell commands talk to your project.
Copilot loads `CLAUDE.md` as the repository instructions. Every Hopsworks
skill is also a slash command, for example `/hops-fg` or `/hops-train`;
`/skills` lists them.

Each step prompt in section 4 used between 7 and 28 Copilot AI credits with
Copilot's default model, and the step's own run time plus a minute or two.

### 4. Run the pipelines

Run the steps in order. Each step names the feature groups, jobs or models it
creates.

#### 4.1 Synthetic data (5 offline feature groups)

```bash
python src/batch-features/generate_synth_data.py --rows 100000 --generate-only   # preview, no writes
python src/batch-features/generate_synth_data.py --rows 100000
```

Creates five version 1 feature groups. With `--rows 100000`:

| Feature group | Rows |
|---|---|
| `trans_crd_authrztn` | 100,000 |
| `trans_card_authrzn_sig_tran_aggr` | 100,000 |
| `dbt_crd_trans_dly_aggr_crd` | 1,998 |
| `acct_ttl_tax_cert` | 1,000 |
| `debit` | 10,000 |

Without `--rows` it generates 5,000,000 transactions. `--fraud-rate` sets the
share of cards marked as fraud (default 0.025), `--seed` the random seed, and
`--tables` limits a run to some of the tables, for example to retry one that
failed. Only fraud cards with at least 3 transactions get a fraud scheme, so a
small run has few: 14 of 57 fraud cards at 100,000 rows.

> Run the synthetic data generator with 100,000 transactions. When it finishes,
> list the feature groups it created with their row counts and show the fraud
> scheme distribution it printed.

#### 4.2 Batch features: derived features

```bash
python src/batch-features/compute_derived_features.py --dry-run
python src/batch-features/compute_derived_features.py
```

Reads the 5 source feature groups and writes `account_risk_profile` and
`fraud_derived_features` (43 engineered columns and the label
`final_fraud_flag`, one row per transaction), with the source feature groups
recorded as parents and a Great Expectations row-count suite attached. With
`--rows 100000` in step 4.1 it writes 1,590 rows to `account_risk_profile` and
100,000 to `fraud_derived_features`.

> Run compute_derived_features.py, first with --dry-run, and if the
> completeness check says OK, for real. Then show me the lineage of
> fraud_derived_features.

#### 4.3 Batch features: online baselines

```bash
python src/batch-features/compute_batch_features.py
```

Writes the online feature groups `card_baseline_profile`,
`mcc_amount_baseline` and `account_risk_profile_online`, which the streaming
pipeline and online inference look up. With `--rows 100000` in step 4.1 that
is 2,312, 23 and 1,590 rows, and the run takes about 8 minutes.

> Run src/batch-features/compute_batch_features.py. When it finishes, list the
> online feature groups it wrote with their row counts, and read one row for
> one card from card_baseline_profile through the online store.

#### 4.4 Training pipeline

```bash
python src/train/train.py
```

Creates the feature view `fraud_isolation_forest_fv`, takes an 80/20 split,
trains an Isolation Forest with a HistGradientBoosting stacker and registers
the model `fraud_isolation_forest` with its metrics and evaluation plots,
keeping a copy in `fraud_isolation_forest_model/`. It takes under a minute at
100,000 rows, but the 20,000-row test set then holds only 9 fraud rows, so
precision and recall move by about 11 points per transaction. Generate more
rows in step 4.1 for metrics you can compare between runs. In one of three
test runs the script did not exit after the model reached the registry; the
model was complete, and stopping the script with Ctrl-C was enough.

> Train the fraud model with src/train/train.py and give me precision, recall,
> F1 and PR-AUC from the run, and the model version it registered.

#### 4.5 Copy the repository to HopsFS

The streaming jobs, the streaming model job and the deployments run inside the
cluster and load the programs from `<your HopsFS home>/debitcard`. Upload the
programs and requirements files once, and again after you change them:

```bash
python - <<'EOF'
import hopsworks

project = hopsworks.login()
datasets = project.get_dataset_api()
home = project.home_path.split(f"/Projects/{project.name}/", 1)[1]
repo = f"{home}/debitcard"
if not datasets.exists(repo):
    datasets.mkdir(repo)
datasets.upload("src", repo, overwrite=True)
for name in ["requirements.txt", "training-requirements.txt",
             "app-requirements.txt", "streaming-app-requirements.txt"]:
    datasets.upload(name, repo, overwrite=True)
print("Uploaded to", repo)
EOF
```

> Upload src/, requirements.txt, training-requirements.txt,
> app-requirements.txt and streaming-app-requirements.txt to debitcard/ in my
> HopsFS home directory, replacing what is there.

#### 4.6 Streaming feature pipeline

First build the two Python environments the streaming jobs and the streaming
dashboard run in, then create the jobs:

```bash
python src/inference/deploy_streaming_app.py --prepare-only --repo-dir <home>/debitcard
python src/streaming-features/deploy_jobs.py          # creates 7 jobs, starts none
```

`<home>/debitcard` is the path step 4.5 prints, for example
`Users/<user>/debitcard`.
`--prepare-only` creates the environments `debit-streaming-train` and
`debit-streaming` (about 2 minutes); `deploy_jobs.py` stops at the fourth job,
`debitcard_streaming_model_train`, if `debit-streaming-train` does not exist
yet. Both scripts can be run again: they keep existing environments and update
existing jobs.

Start the producer, then the aggregation job:

```bash
hops job run debitcard_stream_producer                # PYTHON, writes ~5 tx/s to trans_crd_authrztn_online
hops job run debitcard_streaming_aggr                 # PYSPARK, 60-minute windows into card_realtime_aggr_online
```

Start the producer first: it creates `trans_crd_authrztn_online`, whose Kafka
topic the aggregation job reads. Both run until stopped
(`hops job stop <name>`). To try the producer without a job, run it locally
for two minutes:

```bash
python src/streaming-features/stream_producer.py --rate 5 --duration-secs 120
```

`card_realtime_aggr_online` passes 100 cards within about 8 minutes of starting
the aggregation job. Then train the streaming model:

```bash
hops job run debitcard_streaming_model_train --wait
```

This registers `debitcard_streaming_isolation_forest`, an unsupervised model
whose registry metrics are the number of training rows (one per card) and the
share of cards it flags.

> Prepare the streaming environments and deploy the streaming jobs, start the
> producer, wait until its first rows are in trans_crd_authrztn_online, then
> start the aggregation job. Check every minute until card_realtime_aggr_online
> has 100 cards, then train the streaming model and tell me its metrics.

#### 4.7 Optional: serve the models

```bash
python src/inference/deploy_model.py                                      # KServe deployment "frauddetector"
python src/inference/deploy_app.py                                        # Streamlit app "fraud_scoring_dashboard"
python src/inference/deploy_streaming_app.py --repo-dir <home>/debitcard  # Streamlit app "fraud_streaming_dashboard"
```

`deploy_model.py` deploys version 1 of `fraud_isolation_forest` with the
predictor `src/inference/fraud_predictor.py` from step 4.5 and waits until it
runs; when the deployment exists it only starts it, so a retrained model needs
a new deployment. A request is a list of rows, each with the model's input
columns in the order of `fraud_isolation_forest_model/feature_list.json`:

```bash
python - <<'EOF'
import json
import hopsworks

features = json.load(open("fraud_isolation_forest_model/feature_list.json"))["features"]
deployment = hopsworks.login().get_model_serving().get_deployment("frauddetector")
print(deployment.predict(inputs=[[0.0] * len(features)]))
EOF
# {'predictions': [{'fraud': 0, 'fraud_probability': ..., 'anomaly_score': ...}]}
```

`deploy_app.py` creates the environment `debit` from `app-requirements.txt`
(a few minutes the first time) and `deploy_streaming_app.py` reuses the
environments from step 4.6. Both print the app URL; open it in a browser where
you are logged in to Hopsworks.

Each script takes `--stop` and `--delete`. Stop the 24x7 jobs and the
deployments when you are done; they keep using cluster resources, and the
producer keeps adding rows to `trans_crd_authrztn_online`:

```bash
hops job stop debitcard_stream_producer
hops job stop debitcard_streaming_aggr
python src/inference/deploy_model.py --stop
python src/inference/deploy_app.py --stop
python src/inference/deploy_streaming_app.py --stop
```

### 5. Changing the example with prompts

Each prompt below names the files it touches and what to run after the
change, so Copilot edits, tests and reruns in one go. Writing changed data to a
new feature group version keeps version 1 and the model trained on it intact.

#### Synthetic data

> Add a new fraud scheme `account_takeover` to src/utils/synth_utils.py: the
> card's account gets a PIN change and a phone change in the `debit` table,
> then within 24 hours the card makes 3 to 6 e-commerce transactions over $800
> from a new device. Register it in generate_fraud_plan next to the other
> schemes, add a unit test in tests/test_synth_utils.py, run the tests, then
> run the generator with --rows 100000 --generate-only and show me the scheme
> distribution.

> Make the fraud harder to detect. In _apply_universal_fraud_signature, lower
> the fraud risk scores to 300-700 and the travel distance to 100-1000 miles,
> and double the number of hard negatives. Add a --fg-version option to
> generate_synth_data.py (default 1) and write this data as version 2 of all
> five feature groups with 200,000 rows.

> Add a `mrch_cntry_code` column to trans_crd_authrztn: 92% domestic, the rest
> drawn from 15 countries weighted by travel volume, and make the
> geo_inconsistency scheme use foreign countries. Describe the column in the
> feature group schema. Then add an `is_foreign_merchant` feature to
> compute_fraud_derived_features with a unit test.

> Add seasonality to the transactions: 30% more volume on Fridays and
> Saturdays, twice the volume in the two weeks before December 25, and a dip
> between 02:00 and 05:00. Show me a histogram by weekday and by hour from a
> --generate-only run before writing anything to Hopsworks.

> Add a new source table `merchant_profile` (merchant name, MCC, country,
> onboarding date, 90-day chargeback rate) whose merchants are the ones used in
> trans_crd_authrztn, with a higher chargeback rate for the merchants the
> merchant_anomaly scheme uses. Create it as a feature group, read the
> /hops-synthetic-data skill first.

> Generate 10 million transactions as a Hopsworks job instead of on my laptop:
> use the python-feature-pipeline environment with 16 GB of memory, upload the
> files the job needs, and follow the job until it finishes.

#### Batch feature pipelines

> Add 30-day per-card features to compute_fraud_derived_features: distinct
> MCC count, share of night transactions and the ratio of today's amount to the
> 30-day median. Unit-test them, write version 2 of fraud_derived_features with
> the same parents, and keep version 1.

> Add a Great Expectations rule to fraud_derived_features that fails the
> insert if more than 1% of trans_amt values are negative or above 10,000, and
> show me the validation report of the next run.

> Schedule compute_derived_features.py and compute_batch_features.py as
> nightly Hopsworks jobs at 02:00 and 03:00 UTC in python-feature-pipeline.

#### Streaming feature pipelines

> Change the streaming aggregation to 15-minute windows and add the number of
> distinct merchants and the maximum amount per window. Write to version 2 of
> card_realtime_aggr_online, upload the changed file, and restart
> debitcard_streaming_aggr.

> Add an --attack option to stream_producer.py that injects a card-testing
> attack on N cards (many small authorizations within a minute, mostly
> declined). Run it locally for 2 minutes with --attack card_testing --cards 3
> and show me those cards in card_realtime_aggr_online.

> Run the producer at 50 transactions per second with a 5% fraud rate for 10
> minutes and tell me the end-to-end lag between trans_dt in the source rows
> and the aggregate update for the 5 most active cards.

#### Training pipelines

> Replace the random split in src/train/train.py with a time-based split from
> the feature view: train on the first 9 months, test on the last 3. Compare
> F1 and PR-AUC with the current model version in a table and register the new
> model only if PR-AUC improves.

> Add a supervised XGBoost model next to the Isolation Forest (add xgboost to
> training-requirements.txt), train both on the same feature view split,
> register the better one as fraud_xgboost, and save a feature importance plot
> with the model.

> Follow AUTO_RESEARCH.md, but the training file is src/train/train.py. Run
> 3 experiments that change only the model and its hyperparameters, log each to
> results.tsv, and tell me which one to keep.

> Run train.py as a Hopsworks job in the pandas-training-pipeline environment
> instead of on my laptop and follow its logs until it finishes.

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
python3 src/inference/deploy_streaming_app.py --prepare-only   # environments for the streaming model job and dashboard
python3 src/streaming-features/deploy_jobs.py     # create the 7 jobs (not started)
```

`--prepare-only` creates `debit-streaming-train` from the feature-pipeline image
for the streaming model job and `debit-streaming` from the app-pipeline image
for Streamlit. `deploy_jobs.py` stops at `debitcard_streaming_model_train` if
`debit-streaming-train` does not exist yet.

`deploy_jobs.py` creates `debitcard_stream_producer` (PYTHON, 24x7 at 5 rows per second), `debitcard_streaming_aggr`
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
hops job run debitcard_streaming_model_train --wait
```

This registers `debitcard_streaming_isolation_forest`. It does not modify or use
the batch feature view or the `fraud_isolation_forest` model.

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
