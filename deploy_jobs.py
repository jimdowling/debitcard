"""
Create (but do not run) the three Hopsworks jobs for the real-time fraud system.

  * debitcard_stream_producer   (PYTHON)  -- 24x7 producer, ~10 tx/s -> trans_crd_authrztn_online
  * debitcard_streaming_aggr    (PYSPARK) -- 24x7 Structured Streaming windowed aggregations
  * debitcard_batch_features    (PYTHON)  -- scheduled baseline/reference features

The script files already live on HopsFS at the FUSE-mounted working directory, so
no upload is needed -- we just reference their hdfs:/// paths. Local-module
dependencies (synth_utils, generate_synth_data, compute_derived_features) are passed
via the job `files` field so the backend co-locates them with the app for import.

Run:  python3 deploy_jobs.py
"""

import hopsworks

HDFS_DIR = "hdfs:///Projects/visa/Users/meb10000/debitcard"


def p(fname):
    return f"{HDFS_DIR}/{fname}"


def main():
    project = hopsworks.login()
    ja = project.get_job_api()

    # --- 1. Producer (PYTHON, 24x7) -------------------------------------------
    producer = ja.get_configuration("PYTHON")
    producer["appPath"] = p("stream_producer.py")
    producer["files"] = ",".join([p("synth_utils.py"), p("generate_synth_data.py")])
    producer["defaultArgs"] = "--rate 10 --fraud-rate 0.02"
    producer["environmentName"] = "python-feature-pipeline"
    producer["resourceConfig"]["memory"] = 4096
    ja.create_job("debitcard_stream_producer", producer)

    # --- 2. Streaming aggregations (PYSPARK, 24x7) ----------------------------
    streaming = ja.get_configuration("PYSPARK")
    streaming["appPath"] = p("streaming_aggregations.py")
    streaming["defaultArgs"] = "--window-minutes 60 --watermark-minutes 15"
    streaming["environmentName"] = "spark-feature-pipeline"
    # Fixed allocation for a long-running streaming query (no dynamic scaling).
    streaming["spark.dynamicAllocation.enabled"] = False
    streaming["spark.executor.instances"] = 1
    streaming["spark.executor.memory"] = 4096
    ja.create_job("debitcard_streaming_aggr", streaming)

    # --- 3. Batch baseline features (PYTHON, scheduled) -----------------------
    batch = ja.get_configuration("PYTHON")
    batch["appPath"] = p("compute_batch_features.py")
    batch["files"] = ",".join([p("synth_utils.py"), p("compute_derived_features.py")])
    batch["environmentName"] = "python-feature-pipeline"
    batch["resourceConfig"]["memory"] = 8192  # reads ~5M rows of offline history
    ja.create_job("debitcard_batch_features", batch)

    print("\nCreated 3 jobs (not started):")
    print("  - debitcard_stream_producer (PYTHON, 24x7)")
    print("  - debitcard_streaming_aggr  (PYSPARK, 24x7)")
    print("  - debitcard_batch_features  (PYTHON, schedule nightly)")


if __name__ == "__main__":
    main()
