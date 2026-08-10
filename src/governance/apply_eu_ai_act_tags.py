"""Register and apply EU AI Act governance metadata for the fraud example."""

from __future__ import annotations

import json
from typing import Any

import hopsworks
from hopsworks_common.client.exceptions import RestAPIError
from hopsworks_common.core.tag_schemas_api import TagSchemasApi

TAG_NAME = "eu_ai_act"
MODEL_NAME = "fraud_isolation_forest"

FEATURE_GROUP_ROLES = {
    "trans_crd_authrztn": "source_feature_group",
    "trans_card_authrzn_sig_tran_aggr": "source_feature_group",
    "dbt_crd_trans_dly_aggr_crd": "source_feature_group",
    "acct_ttl_tax_cert": "source_feature_group",
    "debit": "source_feature_group",
    "fraud_derived_features": "derived_training_feature_group",
    "account_risk_profile": "derived_training_feature_group",
    "card_baseline_profile": "online_batch_baseline_feature_group",
    "mcc_amount_baseline": "online_batch_baseline_feature_group",
    "account_risk_profile_online": "online_batch_baseline_feature_group",
    "dbt_batch_fraud_features": "batch_prediction_feature_group",
    "trans_crd_authrztn_online": "streaming_source_feature_group",
    "card_realtime_aggr_online": "streaming_aggregate_feature_group",
}

TAG_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "properties": {
        "system_name": {
            "type": "string",
            "description": "Name of the AI system covered by the assessment.",
        },
        "artifact_role": {
            "type": "string",
            "description": "Role of this artifact within the AI system.",
        },
        "risk_classification": {
            "type": "string",
            "description": "Current EU AI Act risk classification.",
        },
        "classification_basis": {
            "type": "string",
            "description": "Reason for the current risk classification.",
        },
        "provider_role": {
            "type": "string",
            "description": "Operator role under the EU AI Act.",
        },
        "decision_use": {
            "type": "string",
            "description": "How model output is used in a business decision.",
        },
        "automated_adverse_action": {
            "type": "boolean",
            "description": "Whether output directly causes adverse customer action.",
        },
        "human_oversight": {
            "type": "string",
            "description": "Human review and override control.",
        },
        "data_category": {
            "type": "string",
            "description": "Data category used by this example artifact.",
        },
        "contains_personal_data": {
            "type": "boolean",
            "description": "Whether this example artifact contains personal data.",
        },
        "governance_owner": {
            "type": "string",
            "description": "Team accountable for the assessment.",
        },
        "assessment_status": {
            "type": "string",
            "description": "Lifecycle state of the assessment.",
        },
        "assessment_date": {
            "type": "string",
            "description": "ISO-8601 date of the assessment.",
        },
        "review_frequency_months": {
            "type": "integer",
            "description": "Maximum interval between governance reviews.",
        },
    },
    "required": [
        "system_name",
        "artifact_role",
        "risk_classification",
        "classification_basis",
        "provider_role",
        "decision_use",
        "automated_adverse_action",
        "human_oversight",
        "data_category",
        "contains_personal_data",
        "governance_owner",
        "assessment_status",
        "assessment_date",
        "review_frequency_months",
    ],
    "additionalProperties": False,
}

COMMON_TAG_VALUE = {
    "system_name": "Debit Card Fraud Detection",
    "risk_classification": "minimal_or_no_risk",
    "classification_basis": (
        "Financial fraud detection is excluded from the high-risk creditworthiness "
        "use case in EU AI Act Annex III point 5(b). Reassess if the system is used "
        "to establish creditworthiness or independently deny an essential service."
    ),
    "provider_role": "provider_and_deployer",
    "decision_use": "fraud_analyst_decision_support",
    "automated_adverse_action": False,
    "human_oversight": (
        "Fraud analysts review alerts, can override scores, and approve customer "
        "actions through the bank's case-management process."
    ),
    "data_category": "synthetic_financial_transaction_data",
    "contains_personal_data": False,
    "governance_owner": "Fraud Risk Model Governance",
    "assessment_status": "initial_demo_assessment",
    "assessment_date": "2026-08-10",
    "review_frequency_months": 12,
}


def schema_from_response(response: dict[str, Any]) -> dict[str, Any]:
    value = response.get("value", response)
    return json.loads(value) if isinstance(value, str) else value


def ensure_tag_schema() -> None:
    api = TagSchemasApi()
    try:
        existing = schema_from_response(api.get(TAG_NAME))
    except RestAPIError as error:
        if getattr(error.response, "status_code", None) != 404:
            raise
        api.create(TAG_NAME, TAG_SCHEMA)
        print(f"Registered tag schema '{TAG_NAME}'")
        return
    if existing != TAG_SCHEMA:
        raise RuntimeError(
            f"Tag schema '{TAG_NAME}' already exists with a different definition"
        )
    print(f"Tag schema '{TAG_NAME}' is already registered")


def tag_value(artifact_role: str) -> dict[str, Any]:
    return {**COMMON_TAG_VALUE, "artifact_role": artifact_role}


def tag_feature_groups(feature_store) -> int:
    count = 0
    for feature_group in feature_store.get_feature_groups():
        role = FEATURE_GROUP_ROLES.get(feature_group.name)
        if role is None:
            print(f"Skipped unrelated feature group {feature_group.name}")
            continue
        feature_group.add_tag(TAG_NAME, tag_value(role))
        print(
            f"Tagged feature group {feature_group.name} v{feature_group.version}: {role}"
        )
        count += 1
    return count


def tag_registered_models(project) -> int:
    count = 0
    for model in project.get_model_registry().get_models(MODEL_NAME):
        model.add_tag(TAG_NAME, tag_value("registered_fraud_model"))
        print(f"Tagged model {model.name} v{model.version}")
        count += 1
    return count


def main() -> None:
    project = hopsworks.login()
    ensure_tag_schema()
    feature_group_count = tag_feature_groups(project.get_feature_store())
    model_count = tag_registered_models(project)
    print(
        f"Applied '{TAG_NAME}' to {feature_group_count} feature groups and "
        f"{model_count} registered models"
    )


if __name__ == "__main__":
    main()
