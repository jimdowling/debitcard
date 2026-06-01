"""
Unit tests for the Great Expectations data-quality contract attached to the
fraud_derived_features feature group by compute_derived_features.py.

The contract asserts that fraud_derived_features has no missing rows relative to
its trans_crd_authrztn source (1:1 on trans_id).

Run with:  pytest tests/test_expectations.py -v
"""

from compute_derived_features import build_completeness_expectation_suite


def test_suite_has_rowcount_and_notnull_expectations():
    suite = build_completeness_expectation_suite(expected_row_count=10_000_000)

    by_type = {e.expectation_type: e for e in suite.expectations}
    assert set(by_type) == {
        "expect_table_row_count_to_equal",
        "expect_column_values_to_not_be_null",
    }


def test_rowcount_expectation_matches_source_count():
    suite = build_completeness_expectation_suite(expected_row_count=987_654)
    rowcount = next(
        e for e in suite.expectations
        if e.expectation_type == "expect_table_row_count_to_equal"
    )
    assert rowcount.kwargs["value"] == 987_654


def test_notnull_expectation_guards_the_join_key():
    suite = build_completeness_expectation_suite(expected_row_count=1)
    notnull = next(
        e for e in suite.expectations
        if e.expectation_type == "expect_column_values_to_not_be_null"
    )
    assert notnull.kwargs["column"] == "trans_id"


def test_policy_is_report_only_not_blocking():
    # ALWAYS => the report is recorded but ingestion is never rejected on it;
    # the deterministic guard in main() is what aborts on a real mismatch.
    suite = build_completeness_expectation_suite(expected_row_count=1)
    assert suite.validation_ingestion_policy == "ALWAYS"


def test_rowcount_value_is_a_plain_int():
    # Hopsworks serializes the suite to JSON; numpy ints would break that.
    suite = build_completeness_expectation_suite(expected_row_count=5)
    rowcount = next(
        e for e in suite.expectations
        if e.expectation_type == "expect_table_row_count_to_equal"
    )
    assert type(rowcount.kwargs["value"]) is int
