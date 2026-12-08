# Running the debitcard pipelines with GitHub Copilot CLI

This guide runs the synthetic data, batch feature, streaming feature and
training pipelines of this repository against a Hopsworks cluster from a
laptop, with GitHub Copilot CLI as the agent that runs and changes them.
Every step shows the plain command and a Copilot prompt that does the same.

## Prerequisites

- A Hopsworks project and an API key for it (Hopsworks UI: Account settings,
  API keys, with all scopes).
- [uv](https://docs.astral.sh/uv/) and Python 3.12.
- GitHub Copilot CLI, signed in:

  ```bash
  npm install -g @github/copilot
  copilot login
  ```

## 1. Environment and skills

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
login: the steps in this guide ran with client 5.2.5 against a 5.3 cluster.

Check the install with the unit tests (no cluster needed):

```bash
python -m pytest tests -q
# 95 passed, 42 warnings
```

## 2. Connect to Hopsworks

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

## 3. Start Copilot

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

## 4. Run the pipelines

Run the steps in order. Each step names the feature groups, jobs or models it
creates.

### 4.1 Synthetic data (5 offline feature groups)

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

### 4.2 Batch features: derived features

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

### 4.3 Batch features: online baselines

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

### 4.4 Training pipeline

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

### 4.5 Copy the repository to HopsFS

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

### 4.6 Streaming feature pipeline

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

### 4.7 Optional: serve the models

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

## 5. Changing the example with prompts

Each prompt below names the files it touches and what to run after the
change, so Copilot edits, tests and reruns in one go. Writing changed data to a
new feature group version keeps version 1 and the model trained on it intact.

### Synthetic data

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

### Batch feature pipelines

> Add 30-day per-card features to compute_fraud_derived_features: distinct
> MCC count, share of night transactions and the ratio of today's amount to the
> 30-day median. Unit-test them, write version 2 of fraud_derived_features with
> the same parents, and keep version 1.

> Add a Great Expectations rule to fraud_derived_features that fails the
> insert if more than 1% of trans_amt values are negative or above 10,000, and
> show me the validation report of the next run.

> Schedule compute_derived_features.py and compute_batch_features.py as
> nightly Hopsworks jobs at 02:00 and 03:00 UTC in python-feature-pipeline.

### Streaming feature pipelines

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

### Training pipelines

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
