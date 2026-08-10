"""Build dbt fraud features in Trino and ingest them into Hopsworks."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import hopsworks
import pandas as pd
from hsfs.feature import Feature

MODEL_NAME = "dbt_batch_fraud_features"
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


def compile_dbt_sql(project, dbt_project_dir: Path) -> str:
    dbt = shutil.which("dbt")
    if dbt is None:
        raise RuntimeError(
            "dbt is not installed. Run setup_environment.py and execute this job "
            "with the debitcard-dbt environment."
        )
    if not (dbt_project_dir / "dbt_project.yml").is_file():
        raise FileNotFoundError(f"dbt project not found: {dbt_project_dir}")

    with tempfile.TemporaryDirectory(prefix="debitcard-dbt-") as artifact_dir:
        target_dir = Path(artifact_dir) / "target"
        command = [
            dbt,
            "compile",
            "--project-dir",
            str(dbt_project_dir),
            "--profiles-dir",
            str(dbt_project_dir),
            "--target-path",
            str(target_dir),
            "--log-path",
            str(Path(artifact_dir) / "logs"),
            "--select",
            MODEL_NAME,
        ]
        subprocess.run(command, check=True, env=dbt_environment(project))
        compiled = list(
            (target_dir / "compiled").rglob(f"{MODEL_NAME}.sql")
        )
        if len(compiled) != 1:
            raise RuntimeError(
                f"Expected one compiled dbt model for {MODEL_NAME}, found {compiled}"
            )
        return compiled[0].read_text()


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dbt-project-dir", type=Path)
    parser.add_argument("--fetch-size", type=int, default=DEFAULT_FETCH_SIZE)
    args = parser.parse_args()
    if args.fetch_size < 1:
        parser.error("--fetch-size must be positive")

    project = hopsworks.login()
    dbt_project_dir = args.dbt_project_dir or default_dbt_project_dir(project)
    print(f"Project: {project.name}")
    print(f"dbt project: {dbt_project_dir}")
    query = compile_dbt_sql(project, dbt_project_dir)
    count = ingest_query(project, query, args.fetch_size)
    print(f"Materialized {count:,} rows in {MODEL_NAME}_{FG_VERSION}")


if __name__ == "__main__":
    main()
