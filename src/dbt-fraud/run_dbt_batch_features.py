"""Build dbt fraud features in Trino and ingest them into Hopsworks.

Each invocation gets its own dbt target directory (dbt otherwise overwrites
run_results.json on the next command). The run is: dbt compile to get the
model SQL, dbt build to run the data tests, then a streamed Trino to
feature-group ingestion. The artifacts plus the ingestion outcome are merged
by dbt_run_graph into run_graph.json and execution_graph.html in the target
directory, where the Hopsworks executions UI picks the graph up.
"""

import argparse
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import hopsworks
import pandas as pd
from hsfs.feature import Feature

import dbt_run_graph

MODEL_NAME = "dbt_batch_fraud_features"
DBT_PROJECT_NAME = "debitcard_fraud"
MODEL_UNIQUE_ID = f"model.{DBT_PROJECT_NAME}.{MODEL_NAME}"
FG_VERSION = 1
DEFAULT_FETCH_SIZE = 25_000
NULLABLE_INT_FEATURES = ["day_of_week", "is_weekend", "fraud_next_active_day"]


FEATURES = [
    Feature("batch_feature_id", "string"),
    Feature("crd_num", "string"),
    Feature("feature_date", "date"),
    Feature("feature_ts", "timestamp"),
    Feature("day_of_week", "int"),
    Feature("is_weekend", "int"),
    Feature("txn_count", "bigint"),
    Feature("total_amount", "double"),
    Feature("avg_amount", "double"),
    Feature("max_amount", "double"),
    Feature("amount_stddev", "double"),
    Feature("declined_count", "bigint"),
    Feature("decline_ratio", "double"),
    Feature("review_count", "bigint"),
    Feature("high_risk_count", "bigint"),
    Feature("high_risk_ratio", "double"),
    Feature("cvv_failure_count", "bigint"),
    Feature("ecommerce_or_token_count", "bigint"),
    Feature("distinct_merchants", "bigint"),
    Feature("distinct_regions", "bigint"),
    Feature("distinct_networks", "bigint"),
    Feature("avg_travel_distance", "double"),
    Feature("max_travel_distance", "double"),
    Feature("max_cash_velocity_amount", "double"),
    Feature("avg_vaa_risk_score", "double"),
    Feature("avg_falcon_risk_score", "double"),
    Feature("txn_count_7_active_days", "bigint"),
    Feature("total_amount_7_active_days", "double"),
    Feature("avg_daily_amount_30_active_days", "double"),
    Feature("amount_to_30_active_day_avg", "double"),
    Feature("fraud_count_30_active_days", "bigint"),
    Feature("fraud_next_active_day", "int"),
]


def default_dbt_project_dir(project) -> Path:
    project_home = Path(project.home_path)
    hopsfs_mount = Path("/hopsfs")
    if hopsfs_mount.is_dir():
        project_root = Path("/Projects") / project.name
        project_home = hopsfs_mount / project_home.relative_to(project_root)
    return project_home / "debitcard" / "src" / "dbt-fraud" / "fraud_batch_dbt"


def default_target_dir() -> Path:
    """One artifact directory per invocation.

    In a Hopsworks job the directory is keyed by job name and execution id
    under Resources/dbt_runs, the path the executions UI reads the execution
    graph from. Outside a job, a timestamped directory next to this script.
    """
    job_name = os.environ.get("HOPSWORKS_JOB_NAME")
    execution_id = os.environ.get("HOPSWORKS_JOB_EXECUTION_ID")
    if job_name and execution_id and Path("/hopsfs").is_dir():
        return Path("/hopsfs/Resources/dbt_runs") / job_name / execution_id
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(__file__).resolve().parent / "artifacts" / f"run-{stamp}"


def dbt_environment(project) -> dict[str, str]:
    trino_api = project.get_trino_api()
    user, password = trino_api.get_basic_auth()
    env = os.environ.copy()
    env.update(
        {
            "DBT_TRINO_HOST": trino_api.get_host(),
            "DBT_TRINO_PORT": str(trino_api.get_port()),
            "DBT_TRINO_USER": user,
            "DBT_TRINO_PASSWORD": password,
            "DBT_TRINO_SCHEMA": f"{project.name}_featurestore",
            "DBT_TRINO_CA": str(trino_api._get_ca_chain_path(True)),
        }
    )
    return env


def dbt_args(command: str, dbt_project_dir: Path, target_dir: Path) -> list[str]:
    return [
        command,
        "--project-dir",
        str(dbt_project_dir),
        "--profiles-dir",
        str(dbt_project_dir),
        "--target-path",
        str(target_dir),
        "--log-path",
        str(target_dir / "logs"),
        "--select",
        MODEL_NAME,
    ]


def invoke_dbt(args: list[str]):
    try:
        from dbt.cli.main import dbtRunner
    except ImportError as err:
        raise RuntimeError(
            "dbt is not installed. Run this job with the dbt-pipeline environment."
        ) from err
    return dbtRunner().invoke(args)


def compile_dbt_sql(dbt_project_dir: Path, target_dir: Path) -> str:
    if not (dbt_project_dir / "dbt_project.yml").is_file():
        raise FileNotFoundError(f"dbt project not found: {dbt_project_dir}")
    result = invoke_dbt(dbt_args("compile", dbt_project_dir, target_dir))
    if not result.success:
        raise RuntimeError(f"dbt compile failed: {result.exception}")
    compiled = list((target_dir / "compiled").rglob(f"{MODEL_NAME}.sql"))
    if len(compiled) != 1:
        raise RuntimeError(
            f"Expected one compiled dbt model for {MODEL_NAME}, found {compiled}"
        )
    return compiled[0].read_text()


def build_dbt(dbt_project_dir: Path, target_dir: Path):
    """dbt build: the model is ephemeral, so this executes its data tests."""
    return invoke_dbt(dbt_args("build", dbt_project_dir, target_dir))


def feature_group(fs, source_fgs):
    return fs.get_or_create_feature_group(
        name=MODEL_NAME,
        version=FG_VERSION,
        description=(
            "Daily card-level batch fraud features computed by dbt in Hopsworks "
            "Trino. Includes trailing active-day aggregates and a next-active-day label."
        ),
        primary_key=["batch_feature_id"],
        event_time="feature_ts",
        features=FEATURES,
        online_enabled=False,
        statistics_config=True,
        parents=source_fgs,
    )


def normalize_feature_types(frame: pd.DataFrame) -> pd.DataFrame:
    frame[NULLABLE_INT_FEATURES] = frame[NULLABLE_INT_FEATURES].astype("Int32")
    return frame


def ingest_query(project, query: str, fetch_size: int) -> int:
    fs = project.get_feature_store()
    sources = [
        fs.get_feature_group("trans_crd_authrztn", version=1),
        fs.get_feature_group("trans_card_authrzn_sig_tran_aggr", version=1),
    ]
    if any(source is None for source in sources):
        raise RuntimeError(
            "Source feature groups are missing. Run generate_synth_data.py before the dbt pipeline."
        )

    fg = feature_group(fs, sources)
    schema = f"{project.name}_featurestore"
    connection = project.get_trino_api().connect(catalog="delta", schema=schema)
    cursor = connection.cursor()
    cursor.execute(query)
    columns = [column[0] for column in cursor.description]
    expected = [feature.name for feature in FEATURES]
    if columns != expected:
        raise RuntimeError(f"Unexpected dbt model schema. Expected {expected}, got {columns}")

    row_count = 0
    with fg.multi_part_insert() as writer:
        while True:
            rows = cursor.fetchmany(fetch_size)
            if not rows:
                break
            frame = normalize_feature_types(
                pd.DataFrame.from_records(rows, columns=columns)
            )
            writer.insert(
                frame,
                operation="upsert",
                storage="offline",
                validation_options={"run_validation": False},
            )
            row_count += len(frame)
            print(f"Queued {row_count:,} rows for offline ingestion")

    cursor.close()
    connection.close()
    if row_count == 0:
        raise RuntimeError(f"Compiled dbt model {MODEL_NAME} returned no rows")

    return row_count


def ingestion_graph_node(elapsed: float, row_count=None, error=None) -> dict:
    """The Trino to feature-group ingestion as an external execution-graph node."""
    message = (
        str(error)
        if error is not None
        else (
            f"Streamed the compiled model from Trino into offline feature group "
            f"{MODEL_NAME} v{FG_VERSION} with multi-part upserts."
        )
    )
    return {
        "id": f"external.hopsworks.{MODEL_NAME}_{FG_VERSION}",
        "label": f"feature group {MODEL_NAME} v{FG_VERSION}",
        "status": "error" if error is not None else "success",
        "execution_time": elapsed,
        "depends_on": [MODEL_UNIQUE_ID],
        "detail": {
            "resource_type": "Hopsworks feature group ingestion",
            "relation": f"{MODEL_NAME}_{FG_VERSION}",
            "rows_affected": row_count,
            "message": message,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dbt-project-dir", type=Path)
    parser.add_argument(
        "--target-dir",
        type=Path,
        help="Directory for this invocation's dbt artifacts and execution graph. "
        "Defaults to Resources/dbt_runs/<job>/<execution> in Hopsworks jobs.",
    )
    parser.add_argument("--fetch-size", type=int, default=DEFAULT_FETCH_SIZE)
    args = parser.parse_args()
    if args.fetch_size < 1:
        parser.error("--fetch-size must be positive")

    project = hopsworks.login()
    dbt_project_dir = args.dbt_project_dir or default_dbt_project_dir(project)
    target_dir = args.target_dir or default_target_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Project: {project.name}")
    print(f"dbt project: {dbt_project_dir}")
    print(f"dbt target dir: {target_dir}")
    os.environ.update(dbt_environment(project))

    query = compile_dbt_sql(dbt_project_dir, target_dir)
    build = build_dbt(dbt_project_dir, target_dir)

    external_nodes = []
    row_count = None
    ingest_error = None
    if build.success:
        started = time.perf_counter()
        try:
            row_count = ingest_query(project, query, args.fetch_size)
        except Exception as err:  # keep the failure for after the graph is written
            ingest_error = err
        external_nodes.append(
            ingestion_graph_node(
                time.perf_counter() - started, row_count=row_count, error=ingest_error
            )
        )

    graph_path = dbt_run_graph.write_execution_graph(
        target_dir,
        external_nodes=external_nodes,
        title=f"{project.name} · {MODEL_NAME}",
    )
    print(f"Execution graph: {graph_path}")

    if not build.success:
        raise RuntimeError(
            f"dbt build failed for {MODEL_NAME}: "
            f"{build.exception or 'data test failures'}. Artifacts in {target_dir}"
        )
    if ingest_error is not None:
        raise ingest_error
    print(f"Materialized {row_count:,} rows in {MODEL_NAME}_{FG_VERSION}")


if __name__ == "__main__":
    main()
