"""
Batch baseline/reference feature pipeline for the real-time fraud system.

These are the slow-moving, full-population features that do NOT belong in the
streaming job. They are computed periodically (e.g. nightly) from the EXISTING
OFFLINE historical feature groups and written to ONLINE feature groups so the
streaming aggregator and the online inference pipeline can look them up cheaply.

Outputs (all online, keyed for point lookups)
----------------------------------------------
  * card_baseline_profile        (PK crd_num)   -- per-card historical amount
        mean/std/median, typical hour, home region, avg risk scores. Provides the
        baselines for z-scores (amt_zscore_vs_card) and hour deviation that a
        streaming/inference step needs but cannot derive from a short live window.
  * mcc_amount_baseline          (PK mrch_ind_clsfcn_code) -- per-MCC amount
        mean/std and p50/p90/p99 percentiles, the reference for amt_pctile_vs_mcc.
  * account_risk_profile_online  (PK acct_id)   -- non-monetary account risk
        (lost-card reports, phone/address/PIN changes, event velocity). Reuses
        compute_account_risk_profile() and ACCOUNT_RISK_PROFILE_CONFIG unchanged.

The real-time producer writes online-only (no offline materialization), so this
job intentionally sources the pre-existing offline history rather than the live
online data -- the two pipelines are decoupled.

Usage
-----
    python3 compute_batch_features.py            # full run, write online FGs
    python3 compute_batch_features.py --dry-run  # compute + print samples, no writes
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
import datetime
import gc
import time

import polars as pl

import hopsworks
from hsfs.feature import Feature

# Reuse the account-risk computation and its schema from the existing batch pipeline.
from synth_utils import compute_account_risk_profile
from compute_derived_features import ACCOUNT_RISK_PROFILE_CONFIG


CARD_BASELINE_CONFIG = {
    "description": "Per-card historical baseline profile (amount mean/std/median, "
                   "typical hour, home region, avg risk) computed nightly from "
                   "offline transaction history. Reference for real-time z-scores "
                   "and hour-deviation features.",
    "primary_key": ["crd_num"],
    "event_time": "profile_updated",
    "features": [
        Feature("crd_num", "string", description="16-digit debit card number"),
        Feature("hist_txn_cnt", "bigint", description="Historical transaction count for this card"),
        Feature("amt_mean", "double", description="Historical mean transaction amount"),
        Feature("amt_std", "double", description="Historical std dev of transaction amount (0 if <2 txns)"),
        Feature("amt_median", "double", description="Historical median transaction amount"),
        Feature("typical_hour", "double", description="Average hour-of-day (0-23) of this card's transactions"),
        Feature("home_region", "string", description="Modal auth region for this card (home region)"),
        Feature("falcon_mean", "double", description="Historical mean Falcon fraud score"),
        Feature("vaa_mean", "double", description="Historical mean VAA risk score"),
        Feature("profile_updated", "timestamp", description="Timestamp this baseline profile was computed"),
    ],
}

MCC_BASELINE_CONFIG = {
    "description": "Per-MCC (merchant category) transaction-amount baseline: mean, "
                   "std and p50/p90/p99 percentiles from offline history. Reference "
                   "for the amt_pctile_vs_mcc feature.",
    "primary_key": ["mrch_ind_clsfcn_code"],
    "event_time": "profile_updated",
    "features": [
        Feature("mrch_ind_clsfcn_code", "string", description="Merchant Industry Classification (MCC) code"),
        Feature("mcc_txn_cnt", "bigint", description="Historical transaction count in this MCC"),
        Feature("mcc_amt_mean", "double", description="Mean transaction amount in this MCC"),
        Feature("mcc_amt_std", "double", description="Std dev of transaction amount in this MCC (0 if <2 txns)"),
        Feature("mcc_amt_p50", "double", description="Median (p50) transaction amount in this MCC"),
        Feature("mcc_amt_p90", "double", description="90th percentile transaction amount in this MCC"),
        Feature("mcc_amt_p99", "double", description="99th percentile transaction amount in this MCC"),
        Feature("profile_updated", "timestamp", description="Timestamp this baseline was computed"),
    ],
}

ACCOUNT_RISK_ONLINE_NAME = "account_risk_profile_online"


def compute_card_baseline(trans: pl.DataFrame, run_ts: datetime.datetime) -> pl.DataFrame:
    return (
        trans.group_by("crd_num")
        .agg(
            pl.len().alias("hist_txn_cnt"),
            pl.col("trans_amt").mean().alias("amt_mean"),
            pl.col("trans_amt").std().fill_null(0.0).alias("amt_std"),
            pl.col("trans_amt").median().alias("amt_median"),
            pl.col("trans_dt").dt.hour().mean().alias("typical_hour"),
            pl.col("auth_rgn_id").mode().first().alias("home_region"),
            pl.col("trans_curr_frd_falcon_scr").mean().alias("falcon_mean"),
            pl.col("vaa_adv_auth_risk_scr").mean().alias("vaa_mean"),
        )
        .with_columns(pl.lit(run_ts).alias("profile_updated"))
    )


def compute_mcc_baseline(trans: pl.DataFrame, run_ts: datetime.datetime) -> pl.DataFrame:
    return (
        trans.group_by("mrch_ind_clsfcn_code")
        .agg(
            pl.len().alias("mcc_txn_cnt"),
            pl.col("trans_amt").mean().alias("mcc_amt_mean"),
            pl.col("trans_amt").std().fill_null(0.0).alias("mcc_amt_std"),
            pl.col("trans_amt").quantile(0.5).alias("mcc_amt_p50"),
            pl.col("trans_amt").quantile(0.9).alias("mcc_amt_p90"),
            pl.col("trans_amt").quantile(0.99).alias("mcc_amt_p99"),
        )
        .with_columns(pl.lit(run_ts).alias("profile_updated"))
    )


def create_and_insert(fs, name, df, config, parents):
    print(f"\n  Creating online feature group '{name}' ({len(df):,} rows)...")
    fg = fs.get_or_create_feature_group(
        name=name,
        version=1,
        description=config["description"],
        primary_key=config["primary_key"],
        event_time=config["event_time"],
        features=config["features"],
        online_enabled=True,
        stream=True,
        statistics_config=False,
        parents=parents,
    )
    writer = fg.multi_part_insert()
    writer.insert(df)
    fg.finalize_multi_part_insert()
    print(f"  Inserted {len(df):,} rows into '{name}'.")
    return fg


def main():
    parser = argparse.ArgumentParser(description="Batch baseline/reference features for real-time fraud")
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute and print samples; skip Hopsworks insertion.")
    args = parser.parse_args()

    print("=" * 60)
    print("Batch Baseline Feature Pipeline (real-time fraud system)")
    print("=" * 60)

    print("\nConnecting to Hopsworks...")
    project = hopsworks.login()
    fs = project.get_feature_store()
    print(f"  Project: {project.name}  Feature store: {fs.name}")

    run_ts = datetime.datetime.now().replace(microsecond=0)

    # Source from the EXISTING OFFLINE history (not the live online producer data).
    print("\nReading offline source feature groups...")
    trans_fg = fs.get_feature_group("trans_crd_authrztn", version=1)
    debit_fg = fs.get_feature_group("debit", version=1)

    t0 = time.time()
    trans = trans_fg.select(
        ["crd_num", "trans_dt", "trans_amt", "mrch_ind_clsfcn_code",
         "auth_rgn_id", "trans_curr_frd_falcon_scr", "vaa_adv_auth_risk_scr"]
    ).read(dataframe_type="polars")
    print(f"  trans_crd_authrztn: {trans.shape} ({time.time() - t0:.1f}s)")

    debit = debit_fg.read(dataframe_type="polars")
    print(f"  debit: {debit.shape}")

    print("\nComputing baselines...")
    card_base = compute_card_baseline(trans, run_ts)
    mcc_base = compute_mcc_baseline(trans, run_ts)
    del trans
    gc.collect()
    acct_risk = compute_account_risk_profile(debit)
    del debit
    gc.collect()
    print(f"  card_baseline_profile: {card_base.shape}")
    print(f"  mcc_amount_baseline:   {mcc_base.shape}")
    print(f"  account_risk_profile:  {acct_risk.shape}")

    if args.dry_run:
        print("\n--dry-run: skipping insertion.\n")
        print("card_baseline_profile sample:")
        print(card_base.head(5))
        print("\nmcc_amount_baseline sample:")
        print(mcc_base.head(5))
        print("\naccount_risk_profile sample:")
        print(acct_risk.head(5))
        return

    print("\nInserting online baseline feature groups...")
    create_and_insert(fs, "card_baseline_profile", card_base, CARD_BASELINE_CONFIG,
                      parents=[trans_fg])
    create_and_insert(fs, "mcc_amount_baseline", mcc_base, MCC_BASELINE_CONFIG,
                      parents=[trans_fg])
    create_and_insert(fs, ACCOUNT_RISK_ONLINE_NAME, acct_risk, ACCOUNT_RISK_PROFILE_CONFIG,
                      parents=[debit_fg])

    print("\n" + "=" * 60)
    print("Done! Batch baseline feature groups created and populated.")
    print("=" * 60)


if __name__ == "__main__":
    main()
