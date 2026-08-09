"""
Batch feature pipeline: compute derived features from source feature groups.

Reads all 5 source FGs from Hopsworks, computes:
  1. Spreadsheet-defined derived features (final_fraud_flag, ref_date, debit aggregates)
  2. Engineered features for isolation forest anomaly detection (43 total output columns)

Writes results to two new online feature groups (with explicit provenance):
  - account_risk_profile: per-account debit event aggregates
  - fraud_derived_features: per-transaction derived + engineered features

Usage:
    python3 compute_derived_features.py              # full run
    python3 compute_derived_features.py --dry-run    # compute + print samples, skip insertion
"""

# --- make sibling src/ dirs importable. Works both locally (the src/ tree is
#     present) and on Hopsworks, where jobs co-locate dependency files flat at
#     runtime (the loop then finds nothing and is a harmless no-op). ---
import os as _os, sys as _sys
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("utils", "batch-features", "streaming-features", "train", "inference"):
    _p = _os.path.join(_SRC, _d)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import gc
import time

import polars as pl

import hopsworks
from hsfs.feature import Feature
from hsfs.expectation_suite import ExpectationSuite
from hsfs.core.constants import HAS_GREAT_EXPECTATIONS

from synth_utils import (
    compute_account_risk_profile,
    compute_fraud_derived_features,
)


def _mem_mb():
    """Current RSS in MB."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Feature group schemas
# ---------------------------------------------------------------------------

ACCOUNT_RISK_PROFILE_CONFIG = {
    "description": "Per-account risk profile derived from non-monetary debit events: lost card reports, phone/address changes, and event velocity",
    "primary_key": ["acct_id"],
    "event_time": "last_modified",
    "features": [
        Feature("acct_id", "string", description="Unique account identifier"),
        Feature("lostdt_change_flag", "int", description="1 if a lost/stolen card report (tran_code=064) exists for this account, else 0"),
        Feature("lostdt_change_days", "int", description="Days between account reference date and last lost card report date; null if no report exists"),
        Feature("nonmon_changes_07d", "int", description="Count of non-monetary account events in the 7 days before the account reference date"),
        Feature("nonmon_changes_14d", "int", description="Count of non-monetary account events in the 14 days before the account reference date"),
        Feature("nonmon_changes_30d", "int", description="Count of non-monetary account events in the 30 days before the account reference date"),
        Feature("phn_change_days", "int", description="Days between account reference date and last phone/address change; null if none"),
        Feature("total_nonmon_events", "int", description="Total count of all non-monetary events for this account"),
        Feature("has_pin_change", "int", description="1 if any PIN change event (tran_code=699) exists for this account"),
        Feature("has_address_change", "int", description="1 if any address change event (tran_code=056) exists for this account"),
        Feature("days_since_last_nonmon", "int", description="Days between account reference date and most recent non-monetary event"),
        Feature("last_modified", "timestamp", description="Timestamp of the most recent fraud reference date across all account events"),
    ],
}

FRAUD_DERIVED_FEATURES_CONFIG = {
    "description": "Per-transaction derived and engineered features (43 cols) for isolation forest fraud detection on debit card authorizations",
    "primary_key": ["trans_id"],
    "event_time": "trans_dt",
    "features": [
        # Keys
        Feature("trans_id", "bigint", description="Unique transaction identifier"),
        Feature("crd_num", "string", description="16-digit debit card number"),
        Feature("trans_dt", "timestamp", description="Transaction authorization timestamp"),
        # Spreadsheet derived
        Feature("final_fraud_flag", "int", description="max(approved_fraud_ind, declined_fraud_ind)"),
        Feature("ref_date", "date", description="Reference date: fraud report date if fraud, else measurement period date"),
        # Passthrough from joins
        Feature("curr_spend_ratio", "double", description="Current spend ratio from sig_tran_aggr"),
        Feature("wkly_sig_trans_amt", "double", description="Weekly significant transaction amount from daily card aggregation"),
        Feature("wkly_sig_trans_spnd_ratio", "double", description="Weekly spend ratio from daily card aggregation"),
        # Engineered - amounts
        Feature("trans_amt_log", "double", description="log(1 + transaction amount)"),
        Feature("amt_to_24hr_mrch_ratio", "double", description="Transaction amount / (24hr merchant category amount + 1)"),
        Feature("amt_to_cash_vel_ratio", "double", description="Transaction amount / (48hr cash velocity + 1)"),
        # Engineered - risk scores
        Feature("high_risk_score_flag", "int", description="1 if VAA or Falcon score > 500"),
        Feature("risk_score_product", "double", description="VAA score * Falcon score / 1M"),
        # Engineered - verification
        Feature("cvv_mismatch", "int", description="1 if CVV2 or CVV verification returned N"),
        # Engineered - channel
        Feature("is_ecommerce", "int", description="1 if e-commerce security level code present"),
        Feature("is_contactless_or_token", "int", description="1 if entry type is contactless (07) or tokenized (80, 81)"),
        # Engineered - buckets
        Feature("acct_age_bucket", "int", description="Account age: 0=<90d, 1=90-365d, 2=1-5yr, 3=>5yr"),
        Feature("plastic_age_bucket", "int", description="Card plastic age: 0=<30d, 1=30-180d, 2=180d-2yr, 3=>2yr"),
        Feature("travel_distance_bucket", "int", description="Travel distance: 0=<10mi, 1=10-50mi, 2=50-200mi, 3=>200mi"),
        # Engineered - flags
        Feature("is_queued", "int", description="1 if transaction queued for fraud review"),
        Feature("is_domestic", "int", description="1 if auth region is US"),
        # Engineered - time
        Feature("hour_of_day", "int", description="Hour (0-23) of transaction"),
        Feature("day_of_week", "int", description="Day of week (0=Mon, 6=Sun)"),
        Feature("is_night_txn", "int", description="1 if between midnight and 6am"),
        # Engineered - cross-table ratios
        Feature("dispute_per_device", "double", description="3-month disputes / (device count + 1)"),
        Feature("queued_to_total_ratio", "double", description="24hr queued count / (24hr total count + 1)"),
        # NEW: velocity / burst
        Feature("txn_count_1hr", "int", description="Transaction count on this card in 1-hour rolling window"),
        Feature("txn_count_6hr", "int", description="Transaction count on this card in 6-hour rolling window"),
        Feature("amt_stddev_24hr", "double", description="Std dev of transaction amounts on this card in 24hr window"),
        Feature("unique_merchants_24hr", "int", description="Distinct merchants visited by this card in 24hr window"),
        Feature("max_amt_ratio_24hr", "double", description="This txn amount / max amount on card in 24hr window"),
        # NEW: amount deviation
        Feature("amt_zscore_vs_card", "double", description="Z-score of amount vs card's historical mean/std"),
        Feature("amt_pctile_vs_mcc", "double", description="Percentile rank of amount within its MCC category"),
        # NEW: geographic / channel anomaly
        Feature("distinct_auth_regions_7d", "int", description="Distinct auth regions for this card in 7-day window"),
        Feature("channel_switch_flag", "int", description="1 if entry mode differs from previous txn on same card"),
        Feature("new_merchant_flag", "int", description="1 if first-ever transaction at this merchant for this card"),
        # NEW: time-based anomaly
        Feature("time_since_last_txn_minutes", "double", description="Minutes since previous transaction on same card; 99999 if first"),
        Feature("txn_hour_deviation", "double", description="Absolute deviation of txn hour from card's average hour"),
        # NEW: account-level cross features
        Feature("acct_age_x_amt", "double", description="Account age bucket * log(1 + amount) interaction"),
        Feature("plastic_age_x_travel", "int", description="Plastic age bucket * travel distance bucket interaction"),
        Feature("risk_velocity_interaction", "int", description="High risk flag * 6hr txn count interaction"),
        # NEW: network / device
        Feature("devices_per_card_ratio", "double", description="Token devices on card / (total token devices + 1)"),
        Feature("declined_then_approved_flag", "int", description="1 if previous txn on same card was declined and this one approved within 1hr"),
    ],
}


# ---------------------------------------------------------------------------
# Data validation (Great Expectations)
# ---------------------------------------------------------------------------

def build_completeness_expectation_suite(expected_row_count: int) -> ExpectationSuite:
    """Great Expectations suite asserting fraud_derived_features has no missing
    rows relative to its trans_crd_authrztn source.

    fraud_derived_features is 1:1 with trans_crd_authrztn (shared PK trans_id), so
    a correct run produces exactly one derived row per source transaction. The
    suite encodes that contract:

      * expect_table_row_count_to_equal(<source row count>) -- no source
        transaction was dropped (or duplicated) by the downstream joins.
      * expect_column_values_to_not_be_null(trans_id) -- every derived row still
        carries its source transaction key (a failed join would surface as a null).

    Attached to the feature group, the suite is stored as a data-quality contract
    in Hopsworks and is runnable wherever Great Expectations is installed.
    """
    return ExpectationSuite(
        expectation_suite_name="fraud_derived_features_completeness",
        # ALWAYS = record the validation report but never reject ingestion on it;
        # the hard guard in main() already aborts the run on a row-count mismatch.
        validation_ingestion_policy="always",
        meta={},
        expectations=[
            {
                "expectation_type": "expect_table_row_count_to_equal",
                "kwargs": {"value": int(expected_row_count)},
                "meta": {
                    "reason": "Every trans_crd_authrztn row must yield exactly one "
                              "fraud_derived_features row (no rows dropped by joins).",
                },
            },
            {
                "expectation_type": "expect_column_values_to_not_be_null",
                "kwargs": {"column": "trans_id"},
                "meta": {
                    "reason": "Every derived row must carry its source transaction key.",
                },
            },
        ],
    )


# ---------------------------------------------------------------------------
# Hopsworks insertion (with provenance via parents)
# ---------------------------------------------------------------------------

BATCH_SIZE = 500_000


def create_and_insert_fg(fs, name: str, df: pl.DataFrame, config: dict,
                         parents: list = None, expectation_suite: ExpectationSuite = None):
    """Create an online feature group (with parents for provenance + optional
    expectation suite) and insert data in batches."""
    print(f"\n  Creating feature group '{name}'...")

    kwargs = dict(
        name=name,
        version=1,
        description=config["description"],
        primary_key=config["primary_key"],
        event_time=config["event_time"],
        features=config["features"],
        online_enabled=False,
        statistics_config=False,
    )
    if parents:
        kwargs["parents"] = parents
    if expectation_suite is not None:
        kwargs["expectation_suite"] = expectation_suite

    fg = fs.get_or_create_feature_group(**kwargs)

    total_rows = len(df)
    num_batches = (total_rows + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"  Inserting {total_rows:,} rows into '{name}' ({num_batches} batches of {BATCH_SIZE:,})...")

    start = time.time()
    rows_inserted = 0

    for i in range(num_batches):
        # Refresh token every 10 batches to prevent expiry on large runs
        if i > 0 and i % 10 == 0:
            print(f"    Refreshing Hopsworks connection (batch {i})...")
            project = hopsworks.login()
            fs_new = project.get_feature_store()
            fg = fs_new.get_or_create_feature_group(**kwargs)

        batch_start = i * BATCH_SIZE
        batch_end = min(batch_start + BATCH_SIZE, total_rows)
        batch_df = df.slice(batch_start, batch_end - batch_start)
        print(f"    Batch {i + 1}/{num_batches}: inserting {len(batch_df):,} rows...")
        # Skip per-batch GE validation: the row-count expectation is a whole-table
        # contract that would (correctly) fail on each partial batch, and a missing
        # Great Expectations install would otherwise raise on ingestion. The full
        # suite is validated once, against the complete frame, after insertion.
        fg.insert(
            batch_df,
            write_options={"wait_for_job": True},
            validation_options={"run_validation": False},
        )
        rows_inserted += len(batch_df)
        del batch_df
        gc.collect()

    elapsed = time.time() - start
    print(f"  Inserted {rows_inserted:,} rows in {elapsed:.1f}s ({rows_inserted / elapsed:.0f} rows/s)")

    return fg


def validate_completeness(fg, df: pl.DataFrame, expected_row_count: int):
    """Enforce 'no missing rows' two ways:

      1. Deterministic guard (always runs, no GE dependency): the derived frame
         must have exactly `expected_row_count` rows. Raises on mismatch.
      2. Great Expectations report (best effort): when GE is installed, run the
         attached suite against a slim trans_id-only frame and persist the report
         to Hopsworks. Validating a single column keeps memory low on large runs.
    """
    actual = df.height
    print(f"\n  Completeness check: {actual:,} derived rows vs "
          f"{expected_row_count:,} trans_crd_authrztn source rows")
    if actual != expected_row_count:
        raise SystemExit(
            f"ABORT: fraud_derived_features has {actual:,} rows but trans_crd_authrztn "
            f"has {expected_row_count:,} — joins dropped or duplicated source rows."
        )
    print("  Row counts match — no missing rows from trans_crd_authrztn.")

    if not HAS_GREAT_EXPECTATIONS:
        print("  (Great Expectations not installed — skipping GE report; the "
              "suite is still attached to the feature group as a data contract.)")
        return
    try:
        slim = df.select("trans_id").to_pandas()
        report = fg.validate(slim, save_report=True, ingestion_result="FG_DATA")
        ok = getattr(report, "success", None)
        print(f"  Great Expectations validation: {'PASSED' if ok else 'see report'} "
              f"(saved to the feature group).")
    except Exception as exc:  # never let reporting break a successful pipeline
        print(f"  (Great Expectations report skipped: {exc})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compute derived features for fraud detection")
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute features and print samples, skip Hopsworks insertion")
    args = parser.parse_args()

    print("=" * 60)
    print("Derived Feature Pipeline")
    print("=" * 60)

    # Connect to Hopsworks
    print("\nConnecting to Hopsworks...")
    project = hopsworks.login()
    fs = project.get_feature_store()
    print(f"  Project: {project.name}")
    print(f"  Feature store: {fs.name}")

    # Read source feature groups (keep FG handles for provenance)
    print("\nReading source feature groups...")
    source_fgs = {
        "trans_crd_authrztn": fs.get_feature_group("trans_crd_authrztn", version=1),
        "trans_card_authrzn_sig_tran_aggr": fs.get_feature_group("trans_card_authrzn_sig_tran_aggr", version=1),
        "dbt_crd_trans_dly_aggr_crd": fs.get_feature_group("dbt_crd_trans_dly_aggr_crd", version=1),
        "acct_ttl_tax_cert": fs.get_feature_group("acct_ttl_tax_cert", version=1),
        "debit": fs.get_feature_group("debit", version=1),
    }

    dfs = {}
    for name, fg in source_fgs.items():
        print(f"  Reading {name}...")
        start = time.time()
        dfs[name] = fg.read(dataframe_type="polars")
        elapsed = time.time() - start
        print(f"    {name}: {dfs[name].shape} ({elapsed:.1f}s)")

    # Source row count for the fraud_derived_features completeness contract:
    # fraud_derived_features must produce exactly one row per source transaction.
    source_trans_count = dfs["trans_crd_authrztn"].height

    # Compute derived features
    print("\nComputing derived features...")

    acct_risk_df = compute_account_risk_profile(dfs["debit"])

    fraud_derived_df = compute_fraud_derived_features(
        trans_df=dfs["trans_crd_authrztn"],
        sig_df=dfs["trans_card_authrzn_sig_tran_aggr"],
        dly_df=dfs["dbt_crd_trans_dly_aggr_crd"],
        acct_df=dfs["acct_ttl_tax_cert"],
        acct_risk_df=acct_risk_df,
    )

    # Free source DataFrames to reclaim memory before insertion
    del dfs; gc.collect()
    print(f"  Source DataFrames freed. (RSS: {_mem_mb()} MB)")

    if args.dry_run:
        print("\n--dry-run: skipping Hopsworks insertion.")
        actual = fraud_derived_df.height
        status = "OK" if actual == source_trans_count else "MISMATCH"
        print(f"\nCompleteness check [{status}]: {actual:,} derived rows vs "
              f"{source_trans_count:,} trans_crd_authrztn source rows")
        print("\naccount_risk_profile sample (first 5 rows):")
        print(acct_risk_df.head(5))
        print(f"\nSchema: {acct_risk_df.schema}")
        print("\nfraud_derived_features sample (first 5 rows):")
        print(fraud_derived_df.head(5))
        print(f"\nSchema: {fraud_derived_df.schema}")
        return

    # Insert into Hopsworks (with parent provenance)
    print("\nInserting derived feature groups...")

    # account_risk_profile derives from: debit
    create_and_insert_fg(
        fs, "account_risk_profile", acct_risk_df, ACCOUNT_RISK_PROFILE_CONFIG,
        parents=[source_fgs["debit"]],
    )

    # fraud_derived_features derives from all 5 source FGs. Attach a Great
    # Expectations suite asserting it has no missing rows vs trans_crd_authrztn.
    completeness_suite = build_completeness_expectation_suite(source_trans_count)
    fraud_fg = create_and_insert_fg(
        fs, "fraud_derived_features", fraud_derived_df, FRAUD_DERIVED_FEATURES_CONFIG,
        parents=[
            source_fgs["trans_crd_authrztn"],
            source_fgs["trans_card_authrzn_sig_tran_aggr"],
            source_fgs["dbt_crd_trans_dly_aggr_crd"],
            source_fgs["acct_ttl_tax_cert"],
            source_fgs["debit"],
        ],
        expectation_suite=completeness_suite,
    )

    # Enforce + report the completeness contract on the full derived frame.
    validate_completeness(fraud_fg, fraud_derived_df, source_trans_count)

    print("\n" + "=" * 60)
    print("Done! Derived feature groups created and populated.")
    print("=" * 60)


if __name__ == "__main__":
    main()
