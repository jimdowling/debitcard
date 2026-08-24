"""The EU AI Act tag schema, and the values this pipeline attaches.

One schema, registered once by a platform administrator, attached to every
artifact the pipeline produces: feature groups, the feature view, the training
data, the model, the deployment, the jobs that built them, and the dataset the
job scripts live in.

The schema is deliberately a closed object with required fields. A governance
tag whose fields are optional records whatever each team remembered, which is
not evidence of anything; `additionalProperties: false` means a value either
answers every question or is rejected.
"""

from __future__ import annotations


# Renamed from "eu_ai_act": that global schema name is already registered by
# src/governance/apply_eu_ai_act_tags.py with a different (incompatible) shape,
# and tag schemas are cluster-wide singletons.
SCHEMA_NAME = "eu_ai_act_credit"

DRAFT7 = "http://json-schema.org/draft-07/schema#"

# Article 6 and Annex III of Regulation (EU) 2024/1689. "high_risk" is the case
# that carries obligations; the others are recorded so an audit can see the
# classification was made rather than skipped.
RISK_CLASSES = ["prohibited", "high_risk", "limited_risk", "minimal_risk"]

# Who the obligation falls on for this artifact (Article 3 definitions).
ROLES = ["provider", "deployer", "importer", "distributor"]

EU_AI_ACT_SCHEMA = {
    "$schema": DRAFT7,
    "type": "object",
    "properties": {
        "system_name": {
            "type": "string",
            "description": "The AI system this artifact belongs to, as named in the register.",
        },
        "risk_class": {
            "type": "string",
            "enum": RISK_CLASSES,
            "description": "Article 6 classification of the system.",
        },
        "role": {
            "type": "string",
            "enum": ROLES,
            "description": "The organisation's role for this system (Article 3).",
        },
        "intended_purpose": {
            "type": "string",
            "description": "Article 13: what the system is for, in one sentence.",
        },
        "human_oversight": {
            "type": "string",
            "description": "Article 14: how a person can intervene or override.",
        },
        "data_governance": {
            "type": "string",
            "description": "Article 10: provenance and quality measures for the data behind this artifact.",
        },
        "technical_documentation": {
            "type": "string",
            "description": "Article 11 / Annex IV: URL of the documentation for this system.",
        },
        "log_retention_days": {
            "type": "integer",
            "minimum": 180,
            "description": "Article 12 / 19: how long automatically generated logs are kept. Six months is the floor.",
        },
        "conformity_assessment": {
            "type": "string",
            "enum": ["not_required", "internal_control", "notified_body", "pending"],
            "description": "Article 43 route taken, or that none is required.",
        },
        "accountable_owner": {
            "type": "string",
            "description": "Email of the person answerable for this artifact.",
        },
        "last_reviewed": {
            "type": "string",
            "description": "Date of the last governance review, as YYYY-MM-DD.",
        },
    },
    "required": [
        "system_name",
        "risk_class",
        "role",
        "intended_purpose",
        "human_oversight",
        "data_governance",
        "technical_documentation",
        "log_retention_days",
        "conformity_assessment",
        "accountable_owner",
        "last_reviewed",
    ],
    "additionalProperties": False,
}


SYSTEM_NAME = "credit_scoring_eu"


def value(
    artifact: str,
    *,
    data_governance: str,
    reviewed: str = "2026-08-03",
    owner: str = "risk-office@example.com",
) -> dict:
    """A tag value for one artifact of the credit-scoring system.

    Every field is the same across the pipeline except `data_governance`, which
    is the one thing that genuinely differs per artifact: what the data behind
    a feature group is, is not what the data behind a deployment is.

    Parameters:
        artifact: What this value is attached to, folded into the purpose text
            so a reader of a single tag can tell what they are looking at.
        data_governance: Article 10 statement for this artifact.
        reviewed: Date of the governance review.
        owner: Who answers for it.
    """
    return {
        "system_name": SYSTEM_NAME,
        "risk_class": "high_risk",
        "role": "provider",
        "intended_purpose": (
            "Creditworthiness assessment of natural persons (Annex III, point 5(b)); "
            f"this tag covers the {artifact}."
        ),
        "human_oversight": (
            "A credit officer reviews every declined application and can override the score; "
            "the deployment is disabled by the risk office without a code change."
        ),
        "data_governance": data_governance,
        "technical_documentation": "https://example.com/ai-register/credit_scoring_eu/annex-iv",
        "log_retention_days": 365,
        "conformity_assessment": "internal_control",
        "accountable_owner": owner,
        "last_reviewed": reviewed,
    }


def register(connection_or_none=None) -> None:
    """Register the schema, if it is not registered already.

    Requires the platform-administrator role: a tag schema is cluster-wide, so
    registering one is not a project-level operation. Re-running is safe, and an
    existing schema with a different definition is reported rather than
    overwritten.
    """
    from hopsworks.core.tag_schemas_api import TagSchemasApi

    api = TagSchemasApi()
    existing = {s.get("name") for s in api.list().get("items") or []}
    if SCHEMA_NAME in existing:
        print(f"tag schema '{SCHEMA_NAME}' already registered")
        return
    api.create(SCHEMA_NAME, EU_AI_ACT_SCHEMA)
    print(f"registered tag schema '{SCHEMA_NAME}'")
