from pathlib import Path

import pandas as pd
import run_dbt_batch_features as pipeline
import setup_environment


class FakeTrinoApi:
    def get_basic_auth(self):
        return "fraud__admin", "secret"

    def get_host(self):
        return "trino.internal"

    def get_port(self):
        return 8443

    def _get_ca_chain_path(self, verify):
        assert verify is True
        return "/tmp/ca.pem"


class FakeProject:
    name = "fraud"
    home_path = "/Projects/fraud/Users/admin"

    def get_trino_api(self):
        return FakeTrinoApi()


def test_default_dbt_project_is_in_current_users_home():
    assert pipeline.default_dbt_project_dir(FakeProject()) == Path(
        "/Projects/fraud/Users/admin/debitcard/src/dbt-fraud/fraud_batch_dbt"
    )


def test_default_dbt_project_uses_hopsfs_mount_in_jobs(monkeypatch):
    monkeypatch.setattr(
        pipeline.Path,
        "is_dir",
        lambda path: path == pipeline.Path("/hopsfs"),
    )

    assert pipeline.default_dbt_project_dir(FakeProject()) == Path(
        "/hopsfs/Users/admin/debitcard/src/dbt-fraud/fraud_batch_dbt"
    )


def test_environment_uses_project_scoped_trino_credentials(monkeypatch):
    monkeypatch.setenv("UNRELATED", "preserved")
    env = pipeline.dbt_environment(FakeProject())

    assert env["DBT_TRINO_HOST"] == "trino.internal"
    assert env["DBT_TRINO_PORT"] == "8443"
    assert env["DBT_TRINO_USER"] == "fraud__admin"
    assert env["DBT_TRINO_PASSWORD"] == "secret"
    assert env["DBT_TRINO_SCHEMA"] == "fraud_featurestore"
    assert env["DBT_TRINO_CA"] == "/tmp/ca.pem"
    assert env["UNRELATED"] == "preserved"


def test_feature_schema_has_unique_names_and_expected_keys():
    names = [feature.name for feature in pipeline.FEATURES]
    assert len(names) == len(set(names))
    assert names[:4] == [
        "batch_feature_id",
        "crd_num",
        "feature_date",
        "feature_ts",
    ]
    assert names[-1] == "fraud_next_active_day"


def test_requirements_path_is_project_relative():
    assert setup_environment.requirements_path(FakeProject()) == (
        "Users/admin/debitcard/dbt-requirements.txt"
    )


def test_hopsworks_relation_macro_does_not_read_restricted_system_catalog():
    macro = (
        Path(__file__).parents[1]
        / "src/dbt-fraud/fraud_batch_dbt/macros/hopsworks_relations.sql"
    ).read_text()

    assert "trino__list_relations_without_caching" in macro
    assert "information_schema()" in macro
    assert "system.metadata" not in macro


def test_dbt_model_is_ephemeral_for_hopsworks_managed_persistence():
    project_config = (
        Path(__file__).parents[1]
        / "src/dbt-fraud/fraud_batch_dbt/dbt_project.yml"
    ).read_text()

    assert "+materialized: ephemeral" in project_config


def test_nullable_trino_integers_match_feature_group_schema():
    frame = pd.DataFrame(
        {
            "day_of_week": [1, 7],
            "is_weekend": [0, 1],
            "fraud_next_active_day": [1.0, None],
        }
    )

    normalized = pipeline.normalize_feature_types(frame)

    assert all(
        str(normalized[column].dtype) == "Int32"
        for column in pipeline.NULLABLE_INT_FEATURES
    )
    assert pd.isna(normalized.loc[1, "fraud_next_active_day"])


def test_pipeline_does_not_start_legacy_materialization_job():
    source = Path(pipeline.__file__).read_text()

    assert "materialization_job.run" not in source
