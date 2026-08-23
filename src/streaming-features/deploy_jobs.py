"""
Create (but do not run) the Hopsworks jobs for the fraud system.

  * debitcard_stream_producer   (PYTHON)  -- 24x7 producer, ~5 tx/s -> trans_crd_authrztn_online
  * debitcard_streaming_aggr    (PYSPARK) -- 24x7 Structured Streaming windowed aggregations
  * debitcard_batch_features    (PYTHON)  -- scheduled baseline/reference features
  * debitcard_streaming_model_train (PYTHON) -- train the streaming-only model
  * debitcard_dbt_batch_fraud   (PYTHON)  -- dbt/Trino daily fraud features
  * debitcard_superset_dashboard (PYTHON) -- Superset fraud analytics dashboard
  * debitcard_governance_tags   (PYTHON)  -- EU AI Act governance tags

The script files already live on HopsFS at the FUSE-mounted working directory, so
no upload is needed -- we just reference their hdfs:/// paths. Local-module
dependencies (synth_utils, generate_synth_data, compute_derived_features) are passed
via the job `files` field so the backend co-locates them with the app for import.

Run:  python3 deploy_jobs.py
"""

import argparse

import hopsworks

# HDFS project directory holding this repo. Derived from the live project name at
# runtime (set in main()) so the script is not pinned to one project.
HDFS_DIR = None

# Repo-relative locations of the program files after the src/ reorganization.
# The job `files` mechanism co-locates these flat next to the appPath at runtime,
# so the in-script imports (`from synth_utils import ...`) resolve regardless of
# which src/ subdir each file lives in.
STREAMING = "src/streaming-features"
BATCH = "src/batch-features"
UTILS = "src/utils"
DBT = "src/dbt-fraud"
GOVERNANCE = "src/governance"


def p(relpath):
    return f"{HDFS_DIR}/{relpath}"


def repo_hdfs_dir(home_path, override=None):
    if override:
        return override.rstrip("/")
    # home_path is /Projects/<project>/Users/<user>, where the repo is checked out.
    return f"hdfs://{home_path}/debitcard"


def main():
    global HDFS_DIR
    parser = argparse.ArgumentParser(description="Create the debit card streaming jobs")
    parser.add_argument(
        "--repo-dir",
        help="HDFS URI of the repository. Derived from the project home when omitted.",
    )
    args = parser.parse_args()

    project = hopsworks.login()
    HDFS_DIR = repo_hdfs_dir(project.home_path, args.repo_dir)
    print(f"Project: {project.name}  HDFS dir: {HDFS_DIR}")
    ja = project.get_job_api()

    # --- 1. Producer (PYTHON, 24x7) -------------------------------------------
    producer = ja.get_configuration("PYTHON")
    producer["appPath"] = p(f"{STREAMING}/stream_producer.py")
    producer["files"] = ",".join([p(f"{UTILS}/synth_utils.py"), p(f"{BATCH}/generate_synth_data.py")])
    producer["defaultArgs"] = "--rate 5 --fraud-rate 0.02"
    producer["environmentName"] = "python-feature-pipeline"
    producer["resourceConfig"]["memory"] = 2048
    ja.create_job("debitcard_stream_producer", producer)

    # --- 2. Streaming aggregations (PYSPARK, 24x7) ----------------------------
    streaming = ja.get_configuration("PYSPARK")
    streaming["appPath"] = p(f"{STREAMING}/streaming_aggregations.py")
    streaming["defaultArgs"] = "--window-minutes 60 --watermark-minutes 15"
    streaming["environmentName"] = "spark-feature-pipeline"
    # Fixed allocation for a long-running streaming query (no dynamic scaling).
    streaming["spark.dynamicAllocation.enabled"] = False
    streaming["spark.executor.instances"] = 1
    streaming["spark.executor.memory"] = 3072
    ja.create_job("debitcard_streaming_aggr", streaming)

    # --- 3. Batch baseline features (PYTHON, scheduled) -----------------------
    batch = ja.get_configuration("PYTHON")
    batch["appPath"] = p(f"{BATCH}/compute_batch_features.py")
    batch["files"] = ",".join([p(f"{UTILS}/synth_utils.py"), p(f"{BATCH}/compute_derived_features.py")])
    batch["environmentName"] = "python-feature-pipeline"
    batch["resourceConfig"]["memory"] = 8192  # reads ~5M rows of offline history
    ja.create_job("debitcard_batch_features", batch)

    # --- 4. Streaming model training (PYTHON, on demand) ----------------------
    training = ja.get_configuration("PYTHON")
    training["appPath"] = p(f"{STREAMING}/train_streaming_model.py")
    training["files"] = p(f"{STREAMING}/streaming_model.py")
    training["environmentName"] = "debit-streaming-train"
    training["resourceConfig"]["memory"] = 4096
    ja.create_job("debitcard_streaming_model_train", training)

    # --- 5. dbt/Trino batch fraud features (PYTHON, scheduled) ----------------
    dbt = ja.get_configuration("PYTHON")
    dbt["appPath"] = p(f"{DBT}/run_dbt_batch_features.py")
    # dbt_run_graph renders the execution graph; the vendored cytoscape/dagre
    # libraries are inlined into it, so they ride along as plain job files.
    dbt["files"] = ",".join(
        [
            p(f"{DBT}/dbt_run_graph.py"),
            p(f"{DBT}/vendor/cytoscape.min.js"),
            p(f"{DBT}/vendor/dagre.min.js"),
            p(f"{DBT}/vendor/cytoscape-dagre.min.js"),
        ]
    )
    dbt["environmentName"] = "dbt-pipeline"
    dbt["resourceConfig"]["memory"] = 4096
    ja.create_job("debitcard_dbt_batch_fraud", dbt)

    # --- 6. Superset fraud dashboard (PYTHON, on demand) ----------------------
    dashboard = ja.get_configuration("PYTHON")
    dashboard["appPath"] = p(f"{DBT}/build_superset_dashboard.py")
    dashboard["environmentName"] = "python-feature-pipeline"
    dashboard["resourceConfig"]["memory"] = 2048
    ja.create_job("debitcard_superset_dashboard", dashboard)

    # --- 7. EU AI Act governance tags (PYTHON, on demand) ---------------------
    governance = ja.get_configuration("PYTHON")
    governance["appPath"] = p(f"{GOVERNANCE}/apply_eu_ai_act_tags.py")
    governance["environmentName"] = "python-feature-pipeline"
    governance["resourceConfig"]["memory"] = 2048
    ja.create_job("debitcard_governance_tags", governance)

    print("\nCreated 7 jobs (not started):")
    print("  - debitcard_stream_producer (PYTHON, 24x7)")
    print("  - debitcard_streaming_aggr  (PYSPARK, 24x7)")
    print("  - debitcard_batch_features  (PYTHON, schedule nightly)")
    print("  - debitcard_streaming_model_train (PYTHON, run on demand)")
    print("  - debitcard_dbt_batch_fraud (PYTHON, schedule after source ingestion)")
    print("  - debitcard_superset_dashboard (PYTHON, run after dbt batch job)")
    print("  - debitcard_governance_tags (PYTHON, run after creating artifacts)")


if __name__ == "__main__":
    main()
