#!/usr/bin/env python3
"""
Generate synthetic debit card fraud data and insert into Hopsworks feature groups.

Usage:
    python3 generate_feature_data.py                    # 1M transactions (default)
    python3 generate_feature_data.py --rows 1000        # small test
    python3 generate_feature_data.py --tables trans_crd_authrztn,debit
    python3 generate_feature_data.py --batch-size 50000
"""


# --- make sibling src/ dirs importable. Works both locally (the src/ tree is
#     present) and on Hopsworks, where jobs co-locate dependency files flat at
#     runtime (the loop then finds nothing and is a harmless no-op). ---
import os as _os
import sys as _sys

_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("utils", "batch-features", "streaming-features", "train", "inference"):
    _p = _os.path.join(_SRC, _d)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import gc
import sys
import time

import hopsworks
import numpy as np
from hsfs.feature import Feature
from synth_utils import (
    generate_acct_pool,
    generate_acct_ttl_tax_cert,
    generate_card_pool,
    generate_dbt_crd_trans_dly_aggr_crd,
    generate_debit,
    generate_fraud_plan,
    generate_merchant_names,
    generate_processor_ids,
    generate_token_requestor_ids,
    generate_trans_card_authrzn_sig_tran_aggr,
    generate_trans_crd_authrztn,
    generate_wallet_ids,
    power_law_indices,
    random_timestamps,
    slice_fraud_overlay,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_TRANS_ROWS = 5_000_000
DEFAULT_BATCH_SIZE = 500_000

ALL_TABLES = [
    "trans_crd_authrztn",
    "trans_card_authrzn_sig_tran_aggr",
    "dbt_crd_trans_dly_aggr_crd",
    "acct_ttl_tax_cert",
    "debit",
]


# ---------------------------------------------------------------------------
# Feature group schemas
# ---------------------------------------------------------------------------

def get_feature_group_configs():
    """Return feature group configuration for each table."""
    return {
        "trans_crd_authrztn": {
            "description": "Debit card transaction authorization events with risk scores and fraud signals",
            "primary_key": ["trans_id"],
            "event_time": "trans_dt",
            #"partitioned_by": ["day"],
            "features": [
                Feature("trans_id", "bigint", description="Unique transaction identifier"),
                Feature("crd_num", "string", description="16-digit debit card number identifying the card used"),
                Feature("trans_dt", "timestamp", description="Date and time when the transaction authorization was processed"),
                Feature("msrmnt_prd_dt", "date", description="Measurement period date, first day of the month of the transaction"),
                Feature("vaa_adv_auth_risk_scr", "double", description="Visa Advanced Authorization risk score (0-999, higher = riskier)"),
                Feature("trans_amt", "double", description="Transaction amount in USD"),
                Feature("frd_strtgy_id", "string", description="Fraud strategy ID that evaluated this transaction"),
                Feature("trans_auth_trace_num", "string", description="Unique 12-character authorization trace number for the transaction"),
                Feature("src_syst_trans_code", "string", description="Source system transaction code indicating transaction type (e.g. 00=purchase, 01=ATM, 51=reversal)"),
                Feature("v24_hr_trans_cnt", "int", description="Number of transactions on this card in the prior 24 hours"),
                Feature("v24_hr_mrch_ctgy_trans_amt", "double", description="Total transaction amount at this merchant category in the prior 24 hours"),
                Feature("v24_hr_mrch_ctgy_trans_cnt", "int", description="Number of transactions at this merchant category in the prior 24 hours"),
                Feature("trans_auth_ntwrk_id", "string", description="Debit network used for authorization (STAR, PULSE, NYCE, ACCEL, SHAZAM)"),
                Feature("trans_auth_acqring_prcssr_id", "string", description="Acquiring processor ID that routed the transaction"),
                Feature("mrch_zip_cd_trvl_distance", "double", description="Travel distance in miles between cardholder home ZIP and merchant ZIP"),
                Feature("v48_hr_csh_auth_vlcty_amt", "double", description="Cumulative cash authorization amount over the prior 48 hours"),
                Feature("frd_detctn_non_montry_trans_prmtd_code", "string", description="Fraud detection code for non-monetary transactions permitted on the card (0=none, 1-3=levels)"),
                Feature("cvv2_vldn_output_code", "string", description="CVV2 validation result from the issuer (M=match, N=no match, P=not processed, S=should be present, U=unknown)"),
                Feature("cvv_vrfcn_rslt_code", "string", description="CVV verification result code (M=match, N=no match, P=not processed, U=unknown)"),
                Feature("crd_acct_age", "int", description="Age of the card account in days since account opening"),
                Feature("curr_plstc_iss_dt_to_trans_dt_days_diff", "int", description="Days between current plastic (physical card) issue date and transaction date"),
                Feature("lst_mbl_add_dt_to_trans_dt_days_diff", "int", description="Days between last mobile wallet addition date and transaction date"),
                Feature("ecom_trans_sec_lvl_typ_code", "string", description="E-commerce transaction security level type code (01-05 indicating authentication strength)"),
                Feature("dcfm_drvd_trans_entry_typ_code", "string", description="Derived transaction entry type code indicating how the card was presented (01=manual, 02=swipe, 05=chip, 07=contactless, 09=e-commerce, 80/81=token, 90=magnetic stripe)"),
                Feature("dfnse_edge_trans_decsn_typ_code", "string", description="Defense Edge transaction decision type (A=approved, D=declined, R=referred for review)"),
                Feature("falcon_client_dfn_13_txt", "string", description="Falcon fraud model client-defined field 13, custom risk category text"),
                Feature("falcon_client_dfn_15_txt", "string", description="Falcon fraud model client-defined field 15, custom risk category text"),
                Feature("trans_mrch_num", "string", description="Unique merchant identification number for the transaction"),
                Feature("falcon_wallet_id", "string", description="Falcon-assigned digital wallet identifier, null if not a wallet transaction"),
                Feature("mrch_ind_clsfcn_code", "string", description="Merchant Industry Classification (MCC) code, 4-digit ISO 18245 standard"),
                Feature("trans_mrch_nm", "string", description="Merchant name as reported in the transaction authorization"),
                Feature("trans_curr_frd_falcon_scr", "int", description="Current Falcon fraud score for this transaction (0-999, higher = more likely fraud)"),
                Feature("trnsnt_data_queue_flg", "string", description="Transient data queue flag indicating if the transaction was queued for analyst review (Y/N)"),
                Feature("auth_rgn_id", "string", description="Authorization region identifier (US, CA, EU, AP, LA)"),
                Feature("v3ds_prtcl_ver_code", "string", description="3-D Secure protocol version used for e-commerce authentication (1.0, 2.0, 2.1, 2.2)"),
                Feature("trans_tkn_rqstr_id", "string", description="Token requestor ID identifying the digital payment service, null if not tokenized"),
            ],
        },
        "trans_card_authrzn_sig_tran_aggr": {
            "description": "Per-transaction aggregation: queued counts, spend ratios, fraud indicators, dispute stats",
            "primary_key": ["crd_num", "trans_dt"],
            "event_time": "trans_dt",
            "features": [
                Feature("crd_num", "string", description="16-digit debit card number, join key to trans_crd_authrztn"),
                Feature("trans_dt", "timestamp", description="Transaction date and time, aligns with the authorization event"),
                Feature("msrmnt_prd_dt", "date", description="Measurement period date, first day of the transaction month"),
                Feature("v6_hr_queued_trans_cnt", "int", description="Count of transactions queued for fraud review in the prior 6 hours for this card"),
                Feature("v24_hr_queued_trans_cnt", "int", description="Count of transactions queued for fraud review in the prior 24 hours for this card"),
                Feature("last_hr_sig_decln_trans_amt", "double", description="Total dollar amount of significant declined transactions in the last hour"),
                Feature("curr_spend_ratio", "double", description="Ratio of current transaction amount to the cardholder's average spending pattern"),
                Feature("v3_mnth_crd_hldr_tot_dispt_cnt", "int", description="Total number of cardholder disputes filed in the prior 3 months"),
                Feature("v3_mnth_crd_hldr_tot_dispt_amt", "double", description="Total dollar amount of cardholder disputes in the prior 3 months"),
                Feature("apprd_frd_ind", "int", description="DCAD approved fraud indicator: 1 if the transaction was approved but later confirmed as fraud"),
                Feature("dcln_frd_ind", "int", description="DCAD declined fraud indicator: 1 if the transaction was declined and confirmed as fraud"),
                Feature("drvd_trans_frd_ind", "int", description="DCAD derived transaction fraud indicator: 1 if either approved or declined fraud flag is set"),
                Feature("tkn_dvc_crd_cnt", "int", description="Number of distinct tokenized devices associated with this card"),
                Feature("tot_tkn_dvc_cnt", "int", description="Total number of token-device pairings across all cards on this account"),
                Feature("sec_mstr_frd_rprt_dt", "string", description="Security master fraud report date in YYYYMMDD format, null if no fraud report filed"),
            ],
        },
        "dbt_crd_trans_dly_aggr_crd": {
            "description": "Daily debit card transaction aggregation: weekly spend amounts and ratios per card",
            "primary_key": ["crd_num", "aggr_dt"],
            "event_time": "aggr_dt",
            "features": [
                Feature("crd_num", "string", description="16-digit debit card number, join key to transaction tables"),
                Feature("aggr_dt", "date", description="Aggregation date for the daily summary record"),
                Feature("wkly_sig_trans_amt", "double", description="Total significant transaction amount for this card over the trailing 7-day window"),
                Feature("wkly_sig_trans_spnd_ratio", "double", description="Ratio of this week's spending to the cardholder's historical weekly average"),
            ],
        },
        "acct_ttl_tax_cert": {
            "description": "Account tax certificate reference data with account close dates",
            "primary_key": ["acct_id"],
            "event_time": "last_modified",
            "features": [
                Feature("acct_id", "string", description="Unique account identifier linking to the customer's debit account"),
                Feature("cust_src_syst_acct_close_date", "string", description="Customer source system account close date in YYYYMMDD format; '0' indicates the account is still open"),
                Feature("last_modified", "timestamp", description="Timestamp when this account record was last modified"),
            ],
        },
        "debit": {
            "description": "Non-monetary debit account change events: phone changes, lost cards, address updates",
            "primary_key": ["event_id"],
            "event_time": "frd_ref_dt",
            "features": [
                Feature("event_id", "bigint", description="Unique identifier for the non-monetary account change event"),
                Feature("acct_id", "string", description="Account identifier linking to the customer's debit account"),
                Feature("tran_code", "string", description="Non-monetary transaction code (037=phone change, 056=address change, 064=lost/stolen card report, 699=PIN change, 100/200/300=other account maintenance)"),
                Feature("adt_yr", "string", description="2-digit audit year when the account change event occurred"),
                Feature("adt_mo", "string", description="2-digit audit month (01-12) when the account change event occurred"),
                Feature("adt_day", "string", description="2-digit audit day (01-28) when the account change event occurred"),
                Feature("frd_ref_dt", "date", description="DCAD fraud reference date constructed from audit year/month/day components"),
            ],
        },
    }


# ---------------------------------------------------------------------------
# Hopsworks integration
# ---------------------------------------------------------------------------

def create_and_insert(
    fs,
    table_name: str,
    generator,
    total_rows: int,
    config: dict,
    batch_size: int,
):
    """Create a feature group and insert data in generate-then-insert batches.
    Re-logins to Hopsworks every 10 batches to avoid token expiry on large runs.
    """
    print(f"\n  Creating feature group '{table_name}'...")

    fg = fs.get_or_create_feature_group(
        name=table_name,
        version=1,
        description=config["description"],
        primary_key=config["primary_key"],
        event_time=config["event_time"],
        #partitioned_by=config.get("partitioned_by"),
        features=config["features"],
        online_enabled=False,
        statistics_config=False,
    )

    num_batches = (total_rows + batch_size - 1) // batch_size
    print(f"  Inserting {total_rows:,} rows into '{table_name}' ({num_batches} batches of {batch_size:,})...")

    start_time = time.time()
    rows_inserted = 0

    for i in range(num_batches):
        # Refresh token every 10 batches to prevent expiry on large runs
        if i > 0 and i % 10 == 0:
            print(f"    Refreshing Hopsworks connection (batch {i})...")
            project = hopsworks.login()
            fs_new = project.get_feature_store()
            fg = fs_new.get_or_create_feature_group(
                name=table_name, version=1,
                description=config["description"],
                primary_key=config["primary_key"],
                event_time=config["event_time"],
                #partitioned_by=config.get("partitioned_by"),
                features=config["features"],
                online_enabled=False,
                statistics_config=False,
            )

        batch_rows = min(batch_size, total_rows - i * batch_size)
        print(f"    Batch {i + 1}/{num_batches}: generating {batch_rows:,} rows...")
        batch_df = generator(batch_rows)
        print(f"    Batch {i + 1}/{num_batches}: inserting {len(batch_df):,} rows...")
        fg.insert(batch_df, write_options={"wait_for_job": True})
        rows_inserted += len(batch_df)
        del batch_df
        gc.collect()

    elapsed = time.time() - start_time
    print(f"  Inserted {rows_inserted:,} rows in {elapsed:.1f}s ({rows_inserted / elapsed:.0f} rows/s)")

    return fg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic debit card fraud data for Hopsworks")
    parser.add_argument("--rows", type=int, default=DEFAULT_TRANS_ROWS,
                        help=f"Number of rows for trans_crd_authrztn (default: {DEFAULT_TRANS_ROWS:,})")
    parser.add_argument("--tables", type=str, default=None,
                        help="Comma-separated table names (default: all)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Batch size for insertion (default: {DEFAULT_BATCH_SIZE:,})")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--generate-only", action="store_true",
                        help="Only generate data, skip Hopsworks insertion")
    parser.add_argument("--fraud-rate", type=float, default=0.025,
                        help="Fraction of unique cards with fraud patterns (default: 0.025)")
    parser.add_argument("--no-fraud-patterns", action="store_true",
                        help="Disable realistic fraud patterns (use random fraud flags)")
    args = parser.parse_args()

    trans_rows = args.rows
    tables_to_process = args.tables.split(",") if args.tables else ALL_TABLES
    batch_size = args.batch_size

    # Validate table names
    for t in tables_to_process:
        if t not in ALL_TABLES:
            print(f"Error: Unknown table '{t}'. Valid tables: {ALL_TABLES}")
            sys.exit(1)

    # Derived row counts (proportional to trans_rows)
    row_counts = {
        "trans_crd_authrztn": trans_rows,
        "trans_card_authrzn_sig_tran_aggr": trans_rows,
        "dbt_crd_trans_dly_aggr_crd": max(200, trans_rows // 50),
        "acct_ttl_tax_cert": max(100, trans_rows // 100),
        "debit": max(1000, trans_rows // 10),
    }

    print("=" * 60)
    print("Synthetic Debit Card Fraud Data Generator")
    print("=" * 60)
    print(f"Tables: {tables_to_process}")
    print("Row counts:")
    for t in tables_to_process:
        print(f"  {t}: {row_counts[t]:,}")
    print(f"Batch size: {batch_size:,}")
    print(f"Seed: {args.seed}")
    print()

    rng = np.random.default_rng(args.seed)

    def _mem_mb():
        """Current RSS in MB."""
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) // 1024
        except (OSError, ValueError):
            return 0

    # Generate shared entity pools
    print(f"Generating shared entity pools... (RSS: {_mem_mb()} MB)")
    n_cards = max(10_000, trans_rows // 100)
    n_accts = max(10_000, trans_rows // 100)
    card_pool = generate_card_pool(n_cards, rng)
    acct_pool = generate_acct_pool(n_accts, rng)
    merchant_names = generate_merchant_names(5_000, rng)
    processor_ids = generate_processor_ids(50, rng)
    wallet_ids = generate_wallet_ids(20_000)
    token_requestor_ids = generate_token_requestor_ids(30)

    print(f"  Entity pools created. (RSS: {_mem_mb()} MB)")

    # Pre-generate shared (crd_num, trans_dt) pairs so that
    # trans_crd_authrztn and trans_card_authrzn_sig_tran_aggr reference the
    # same transactions (1:1 relationship), enabling correct joins in
    # compute_derived_features.py.
    print("Pre-generating shared transaction keys (crd_num, trans_dt)...")
    shared_card_indices = power_law_indices(rng, len(card_pool), trans_rows)
    shared_crd_nums = card_pool[shared_card_indices]
    shared_trans_dts = random_timestamps(rng, trans_rows)

    # Unique cards that appear in transactions (for daily aggregation table)
    del shared_card_indices
    transaction_cards = np.unique(shared_crd_nums)
    print(f"  Shared keys: {trans_rows:,} transactions across "
          f"{len(transaction_cards):,} unique cards (RSS: {_mem_mb()} MB)")
    gc.collect()

    # Generate fraud overlay (mutates shared_trans_dts in-place for clustering)
    fraud_overlay = None
    fraud_cards_set = set()
    if not args.no_fraud_patterns:
        print("Generating fraud patterns...")
        fraud_overlay = generate_fraud_plan(
            shared_crd_nums, shared_trans_dts, card_pool, rng,
            fraud_rate=args.fraud_rate,
        )
        fraud_cards_set = fraud_overlay.get("fraud_cards", set())
    else:
        print("Fraud patterns disabled (--no-fraud-patterns)")

    print(f"  Pre-generation complete. (RSS: {_mem_mb()} MB)")
    gc.collect()

    # Batch offset trackers: each generator slices from the shared arrays
    trans_offset = [0]
    sig_offset = [0]

    def _trans_generator(n):
        s = trans_offset[0]
        trans_offset[0] += n
        batch_overlay = slice_fraud_overlay(fraud_overlay, s, s + n) if fraud_overlay else None
        return generate_trans_crd_authrztn(
            n, card_pool, merchant_names, processor_ids, wallet_ids,
            token_requestor_ids, rng,
            shared_crd_nums=shared_crd_nums[s:s + n],
            shared_trans_dts=shared_trans_dts[s:s + n],
            fraud_overlay=batch_overlay,
        )

    def _sig_generator(n):
        s = sig_offset[0]
        sig_offset[0] += n
        batch_overlay = slice_fraud_overlay(fraud_overlay, s, s + n) if fraud_overlay else None
        return generate_trans_card_authrzn_sig_tran_aggr(
            n, card_pool, rng,
            shared_crd_nums=shared_crd_nums[s:s + n],
            shared_trans_dts=shared_trans_dts[s:s + n],
            fraud_overlay=batch_overlay,
        )

    generators = {
        "trans_crd_authrztn": _trans_generator,
        "trans_card_authrzn_sig_tran_aggr": _sig_generator,
        "dbt_crd_trans_dly_aggr_crd": lambda n: generate_dbt_crd_trans_dly_aggr_crd(
            n, card_pool, rng, transaction_cards=transaction_cards,
            fraud_cards=fraud_cards_set,
        ),
        "acct_ttl_tax_cert": lambda n: generate_acct_ttl_tax_cert(
            n, acct_pool, rng
        ),
        "debit": lambda n: generate_debit(
            n, acct_pool, rng
        ),
    }

    if args.generate_only:
        print("\n--generate-only: generating sample data...")
        for table in tables_to_process:
            sample_n = min(1000, row_counts[table])
            df = generators[table](sample_n)
            print(f"\n{table} sample (first 3 rows):")
            print(df.head(3))
            print(f"  Shape: {df.shape}")
        return

    # Connect to Hopsworks and insert
    print("\nConnecting to Hopsworks...")
    project = hopsworks.login()
    fs = project.get_feature_store()
    print(f"  Project: {project.name}")
    print(f"  Feature store: {fs.name}")

    fg_configs = get_feature_group_configs()

    for table in tables_to_process:
        create_and_insert(
            fs, table, generators[table], row_counts[table],
            fg_configs[table], batch_size,
        )

    print("\n" + "=" * 60)
    print("Done! All feature groups created and populated.")
    print("=" * 60)


if __name__ == "__main__":
    main()
