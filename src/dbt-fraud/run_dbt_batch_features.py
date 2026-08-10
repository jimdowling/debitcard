"""Build dbt fraud features in Trino and ingest them into Hopsworks."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import hopsworks
import pandas as pd
from hsfs.feature import Feature


MODEL_NAME = "dbt_batch_fraud_features"
FG_VERSION = 1
DEFAULT_FETCH_SIZE = 25_000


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
    return Path(project.home_path) / "debitcard" / "src" / "dbt-fraud" / "fraud_batch_dbt"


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


def run_dbt(project, dbt_project_dir: Path) -> None:
    dbt = shutil.which("dbt")
    if dbt is None:
        raise RuntimeError(
            "dbt is not installed. Run setup_environment.py and execute this job "
            "with the debitcard-dbt environment."
        )
    if not (dbt_project_dir / "dbt_project.yml").is_file():
        raise FileNotFoundError(f"dbt project not found: {dbt_project_dir}")

    with tempfile.TemporaryDirectory(prefix="debitcard-dbt-") as artifact_dir:
        command = [
            dbt,
            "build",
            "--project-dir",
            str(dbt_project_dir),
            "--profiles-dir",
            str(dbt_project_dir),
            "--target-path",
            str(Path(artifact_dir) / "target"),
            "--log-path",
            str(Path(artifact_dir) / "logs"),
            "--select",
            MODEL_NAME,
        ]
        subprocess.run(command, check=True, env=dbt_environment(project))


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


def ingest_view(project, fetch_size: int) -> int:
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
    cursor.execute(f'SELECT * FROM delta."{schema}"."{MODEL_NAME}"')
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
            frame = pd.DataFrame.from_records(rows, columns=columns)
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
        raise RuntimeError(f"dbt model {MODEL_NAME} returned no rows")

    fg.materialization_job.run(await_termination=True)
    return row_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dbt-project-dir", type=Path)
    parser.add_argument("--fetch-size", type=int, default=DEFAULT_FETCH_SIZE)
    parser.add_argument("--skip-dbt", action="store_true")
    args = parser.parse_args()
    if args.fetch_size < 1:
        parser.error("--fetch-size must be positive")

    project = hopsworks.login()
    dbt_project_dir = args.dbt_project_dir or default_dbt_project_dir(project)
    print(f"Project: {project.name}")
    print(f"dbt project: {dbt_project_dir}")
    if not args.skip_dbt:
        run_dbt(project, dbt_project_dir)
    count = ingest_view(project, args.fetch_size)
    print(f"Materialized {count:,} rows in {MODEL_NAME}_{FG_VERSION}")


if __name__ == "__main__":
    main()
