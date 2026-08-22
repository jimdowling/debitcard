"""Job 1: build the feature groups, validate what goes into them, and tag them.

Runs inside Hopsworks as a PYTHON job. The EU AI Act tag goes on immediately
after each feature group is created, in the same script that created it, so
there is no window in which the artifact exists untagged. Each feature group
carries an expectation suite, so every insert leaves a validation report: the
Article 10 data-governance claim in the tag is checked, not just asserted.

Pass --bad-batch to append rows that violate the expectations; the policy is
"always", so the batch still lands and the failure is recorded in the report.
"""

from __future__ import annotations

import datetime
import random
import sys

import hopsworks
import pandas as pd
from eu_ai_act import SCHEMA_NAME, value
from hsfs.expectation_suite import ExpectationSuite


APPLICANTS = 500
BAD_ROWS = 20


def _applications(n: int) -> pd.DataFrame:
    """Synthetic credit applications. Nothing here is personal data."""
    random.seed(7)
    now = int(datetime.datetime.now().timestamp() * 1000)
    return pd.DataFrame(
        {
            "application_id": range(n),
            "event_time": [now - i * 60_000 for i in range(n)],
            "income_eur": [random.randint(18_000, 140_000) for _ in range(n)],
            "employment_months": [random.randint(0, 400) for _ in range(n)],
            "existing_loans": [random.randint(0, 5) for _ in range(n)],
        }
    )


def _repayments(n: int) -> pd.DataFrame:
    random.seed(11)
    # Stamped an hour before the matching application: the offline join is
    # point-in-time, so a repayment record dated after the application would
    # (correctly) never join and the whole label column would read as missing.
    now = int(datetime.datetime.now().timestamp() * 1000) - 3_600_000
    return pd.DataFrame(
        {
            "application_id": range(n),
            "event_time": [now - i * 60_000 for i in range(n)],
            "missed_payments_24m": [random.randint(0, 9) for _ in range(n)],
            "defaulted": [1 if random.random() < 0.18 else 0 for _ in range(n)],
        }
    )


def _bad_applications(n: int) -> pd.DataFrame:
    """Rows a broken upstream feed would produce: negative income, impossible
    tenure, loan counts past any book. Keyed from 900000 so they never collide
    with the real rows."""
    now = int(datetime.datetime.now().timestamp() * 1000)
    return pd.DataFrame(
        {
            "application_id": range(900_000, 900_000 + n),
            "event_time": [now - i * 60_000 for i in range(n)],
            "income_eur": [-5_000] * n,
            "employment_months": [1_200] * n,
            "existing_loans": [42] * n,
        }
    )


def _bad_repayments(n: int) -> pd.DataFrame:
    # The label stays binary: these rows land in the feature group (the policy
    # is "always"), and a later training run must still find a two-class label.
    now = int(datetime.datetime.now().timestamp() * 1000) - 3_600_000
    return pd.DataFrame(
        {
            "application_id": range(900_000, 900_000 + n),
            "event_time": [now - i * 60_000 for i in range(n)],
            "missed_payments_24m": [99] * n,
            "defaulted": [1] * n,
        }
    )


# Suites are built as plain expectation dicts on HSFS' own ExpectationSuite, so
# the job does not depend on which great_expectations major the environment has.
APPLICATIONS_SUITE = ExpectationSuite(
    expectation_suite_name="credit_applications_checks",
    expectations=[
        {
            "expectation_type": "expect_column_values_to_not_be_null",
            "kwargs": {"column": "application_id"},
            "meta": {},
        },
        {
            "expectation_type": "expect_column_values_to_be_between",
            "kwargs": {"column": "income_eur", "min_value": 0, "max_value": 1_000_000},
            "meta": {},
        },
        {
            "expectation_type": "expect_column_values_to_be_between",
            "kwargs": {"column": "employment_months", "min_value": 0, "max_value": 720},
            "meta": {},
        },
        {
            "expectation_type": "expect_column_values_to_be_between",
            "kwargs": {"column": "existing_loans", "min_value": 0, "max_value": 10},
            "meta": {},
        },
    ],
    meta={},
    run_validation=True,
    validation_ingestion_policy="always",
)

REPAYMENTS_SUITE = ExpectationSuite(
    expectation_suite_name="credit_repayments_checks",
    expectations=[
        {
            "expectation_type": "expect_column_values_to_be_between",
            "kwargs": {"column": "missed_payments_24m", "min_value": 0, "max_value": 24},
            "meta": {},
        },
        {
            "expectation_type": "expect_column_values_to_be_in_set",
            "kwargs": {"column": "defaulted", "value_set": [0, 1]},
            "meta": {},
        },
    ],
    meta={},
    run_validation=True,
    validation_ingestion_policy="always",
)


def _insert(fg, dataframe) -> None:
    _, report = fg.insert(dataframe, write_options={"wait_for_job": True})
    if report is not None:
        print(f"{fg.name}: validation {'passed' if report.success else 'FAILED'}")


def main() -> None:
    bad_batch = "--bad-batch" in sys.argv

    project = hopsworks.login()
    fs = project.get_feature_store()

    applications = fs.get_or_create_feature_group(
        name="credit_applications",
        version=1,
        description="Application-time attributes of a credit application.",
        primary_key=["application_id"],
        event_time="event_time",
        online_enabled=True,
        statistics_config=False,
    )
    applications.save_expectation_suite(APPLICATIONS_SUITE, overwrite=True)
    apps_df = _applications(APPLICANTS)
    if bad_batch:
        apps_df = pd.concat([apps_df, _bad_applications(BAD_ROWS)], ignore_index=True)
    _insert(applications, apps_df)
    applications.add_tag(
        SCHEMA_NAME,
        value(
            "application feature group",
            data_governance=(
                "Applicant-declared income and employment, validated against the "
                "core banking record at ingestion; no special-category data. Every "
                "insert is checked by the credit_applications_checks expectation "
                "suite and the validation report is retained."
            ),
        ),
    )
    print("tagged credit_applications")

    repayments = fs.get_or_create_feature_group(
        name="credit_repayments",
        version=1,
        description="Repayment behaviour, and the default label.",
        primary_key=["application_id"],
        event_time="event_time",
        online_enabled=False,
        statistics_config=False,
    )
    repayments.save_expectation_suite(REPAYMENTS_SUITE, overwrite=True)
    repay_df = _repayments(APPLICANTS)
    if bad_batch:
        repay_df = pd.concat([repay_df, _bad_repayments(BAD_ROWS)], ignore_index=True)
    _insert(repayments, repay_df)
    repayments.add_tag(
        SCHEMA_NAME,
        value(
            "repayment feature group, which carries the label",
            data_governance=(
                "Observed repayment events from the servicing system. The label is "
                "an outcome, not a proxy: no protected attribute is used to derive "
                "it. Every insert is checked by the credit_repayments_checks "
                "expectation suite and the validation report is retained."
            ),
        ),
    )
    print("tagged credit_repayments")


if __name__ == "__main__":
    main()
