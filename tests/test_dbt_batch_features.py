from pathlib import Path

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
