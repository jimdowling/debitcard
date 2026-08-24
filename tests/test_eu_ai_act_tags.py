import apply_eu_ai_act_tags as tags


def test_schema_requires_every_tag_value_property():
    assert set(tags.TAG_SCHEMA["required"]) == set(tags.COMMON_TAG_VALUE) | {
        "artifact_role"
    }
    assert tags.TAG_SCHEMA["additionalProperties"] is False


def test_tag_value_is_schema_complete_and_artifact_specific():
    value = tags.tag_value("batch_prediction_feature_group")

    assert value["artifact_role"] == "batch_prediction_feature_group"
    assert value["risk_classification"] == "minimal_or_no_risk"
    assert value["automated_adverse_action"] is False
    assert set(value) == set(tags.TAG_SCHEMA["required"])


def test_feature_group_roles_are_explicit_and_distinguish_online_artifacts():
    roles = tags.FEATURE_GROUP_ROLES

    assert roles["trans_crd_authrztn"] == "source_feature_group"
    assert roles["dbt_batch_fraud_features"] == "batch_prediction_feature_group"
    assert roles["trans_crd_authrztn_online"] == "streaming_source_feature_group"
    assert roles["card_realtime_aggr_online"] == "streaming_aggregate_feature_group"
    assert (
        roles["account_risk_profile_online"]
        == "online_batch_baseline_feature_group"
    )
    assert "unrelated_feature_group" not in roles


class FakeFeatureGroup:
    def __init__(self, name):
        self.name = name
        self.version = 1
        self.tags = []

    def add_tag(self, name, value):
        self.tags.append((name, value))


class FakeFeatureStore:
    def __init__(self, feature_groups):
        self.feature_groups = feature_groups

    def get_feature_groups(self):
        return self.feature_groups


def test_tag_feature_groups_does_not_mutate_unrelated_artifacts():
    debitcard = FakeFeatureGroup("dbt_batch_fraud_features")
    unrelated = FakeFeatureGroup("customer_churn_features")

    count = tags.tag_feature_groups(FakeFeatureStore([debitcard, unrelated]))

    assert count == 1
    assert debitcard.tags[0][1]["artifact_role"] == "batch_prediction_feature_group"
    assert unrelated.tags == []
