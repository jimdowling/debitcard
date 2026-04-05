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

import argparse
import gc
import time

import polars as pl

import hopsworks
from hsfs.feature import Feature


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
# Account Risk Profile (from debit table)
# ---------------------------------------------------------------------------

def compute_account_risk_profile(debit_df: pl.DataFrame) -> pl.DataFrame:
    """Compute per-account risk features from non-monetary debit events."""
    print("  Computing account_risk_profile...")

    debit = debit_df.with_columns(
        (pl.lit("20") + pl.col("adt_yr") + pl.lit("-") + pl.col("adt_mo") + pl.lit("-") + pl.col("adt_day"))
        .str.to_date("%Y-%m-%d", strict=False)
        .alias("event_date")
    )

    max_ref_dt = debit.select(pl.col("frd_ref_dt").max()).item()

    lost_card = (
        debit.filter(pl.col("tran_code") == "064")
        .group_by("acct_id")
        .agg(pl.col("event_date").max().alias("last_lost_crd_dt"))
    )

    phn_change = (
        debit.filter(pl.col("tran_code").is_in(["037", "056", "699"]))
        .group_by("acct_id")
        .agg(pl.col("event_date").max().alias("last_phn_chng_dt"))
    )

    acct_ref = debit.group_by("acct_id").agg(pl.col("frd_ref_dt").max().alias("acct_ref_dt"))
    debit_with_ref = debit.join(acct_ref, on="acct_id")

    nonmon_counts = (
        debit_with_ref
        .group_by("acct_id")
        .agg([
            pl.col("event_id").count().alias("total_nonmon_events"),
            ((pl.col("acct_ref_dt") - pl.col("event_date")).dt.total_days() <= 7)
            .sum().alias("nonmon_changes_07d"),
            ((pl.col("acct_ref_dt") - pl.col("event_date")).dt.total_days() <= 14)
            .sum().alias("nonmon_changes_14d"),
            ((pl.col("acct_ref_dt") - pl.col("event_date")).dt.total_days() <= 30)
            .sum().alias("nonmon_changes_30d"),
            pl.col("event_date").max().alias("last_nonmon_date"),
            pl.col("acct_ref_dt").first().alias("acct_ref_dt"),
        ])
    )

    event_flags = (
        debit
        .group_by("acct_id")
        .agg([
            (pl.col("tran_code") == "699").any().cast(pl.Int32).alias("has_pin_change"),
            (pl.col("tran_code") == "056").any().cast(pl.Int32).alias("has_address_change"),
            (pl.col("tran_code") == "064").any().cast(pl.Int32).alias("lostdt_change_flag"),
        ])
    )

    profile = (
        nonmon_counts
        .join(lost_card, on="acct_id", how="left")
        .join(phn_change, on="acct_id", how="left")
        .join(event_flags, on="acct_id", how="left")
        .with_columns([
            pl.when(pl.col("last_lost_crd_dt").is_not_null())
            .then((pl.col("acct_ref_dt") - pl.col("last_lost_crd_dt")).dt.total_days())
            .otherwise(None)
            .cast(pl.Int32)
            .alias("lostdt_change_days"),

            pl.when(pl.col("last_phn_chng_dt").is_not_null())
            .then((pl.col("acct_ref_dt") - pl.col("last_phn_chng_dt")).dt.total_days())
            .otherwise(None)
            .cast(pl.Int32)
            .alias("phn_change_days"),

            pl.when(pl.col("last_nonmon_date").is_not_null())
            .then((pl.col("acct_ref_dt") - pl.col("last_nonmon_date")).dt.total_days())
            .otherwise(None)
            .cast(pl.Int32)
            .alias("days_since_last_nonmon"),

            pl.col("nonmon_changes_07d").cast(pl.Int32),
            pl.col("nonmon_changes_14d").cast(pl.Int32),
            pl.col("nonmon_changes_30d").cast(pl.Int32),
            pl.col("total_nonmon_events").cast(pl.Int32),

            pl.lit(max_ref_dt).cast(pl.Datetime("us")).alias("last_modified"),
        ])
        .select([
            "acct_id",
            "lostdt_change_flag",
            "lostdt_change_days",
            "nonmon_changes_07d",
            "nonmon_changes_14d",
            "nonmon_changes_30d",
            "phn_change_days",
            "total_nonmon_events",
            "has_pin_change",
            "has_address_change",
            "days_since_last_nonmon",
            "last_modified",
        ])
    )

    print(f"    account_risk_profile: {profile.shape}")
    return profile


# ---------------------------------------------------------------------------
# Fraud Derived Features (per-transaction)
# ---------------------------------------------------------------------------

def compute_fraud_derived_features(
    trans_df: pl.DataFrame,
    sig_df: pl.DataFrame,
    dly_df: pl.DataFrame,
    acct_df: pl.DataFrame,
    acct_risk_df: pl.DataFrame,
) -> pl.DataFrame:
    """Compute per-transaction derived + engineered features (43 columns)."""
    print("  Computing fraud_derived_features...")

    # ---- Step 1: Self-referential features on transaction table ----
    print(f"    Step 1: Transaction self-referential features... (RSS: {_mem_mb()} MB)")
    trans = trans_df.sort("crd_num", "trans_dt")

    # --- Rolling window features ---
    # Use a minimal DataFrame for rolling ops to reduce memory ~5x
    print("      Building rolling base (minimal columns)...")
    rolling_base = trans.select([
        "crd_num", "trans_dt", "trans_id", "trans_amt", "trans_mrch_nm", "auth_rgn_id"
    ])

    print("      Rolling window: 1h...")
    r = rolling_base.rolling(index_column="trans_dt", period="1h", by="crd_num").agg(
        pl.col("trans_id").count().alias("txn_count_1hr"),
    )
    trans = trans.with_columns(r.get_column("txn_count_1hr").cast(pl.Int32))
    del r; gc.collect()

    print("      Rolling window: 6h...")
    r = rolling_base.rolling(index_column="trans_dt", period="6h", by="crd_num").agg(
        pl.col("trans_id").count().alias("txn_count_6hr"),
    )
    trans = trans.with_columns(r.get_column("txn_count_6hr").cast(pl.Int32))
    del r; gc.collect()

    print("      Rolling window: 24h...")
    r = rolling_base.rolling(index_column="trans_dt", period="24h", by="crd_num").agg([
        pl.col("trans_amt").std().alias("amt_stddev_24hr"),
        pl.col("trans_mrch_nm").n_unique().alias("unique_merchants_24hr"),
        pl.col("trans_amt").max().alias("_max_amt_24hr"),
    ])
    trans = trans.with_columns([
        r.get_column("amt_stddev_24hr").fill_null(0.0),
        r.get_column("unique_merchants_24hr").cast(pl.Int32),
        r.get_column("_max_amt_24hr"),
    ])
    del r; gc.collect()

    # max_amt_ratio: this txn amount / max amount in 24hr window
    trans = trans.with_columns(
        (pl.col("trans_amt") / (pl.col("_max_amt_24hr") + 1e-10)).alias("max_amt_ratio_24hr")
    ).drop("_max_amt_24hr")

    print("      Rolling window: 7d...")
    r = rolling_base.rolling(index_column="trans_dt", period="7d", by="crd_num").agg(
        pl.col("auth_rgn_id").n_unique().alias("distinct_auth_regions_7d"),
    )
    trans = trans.with_columns(r.get_column("distinct_auth_regions_7d").cast(pl.Int32))
    del r, rolling_base; gc.collect()
    print(f"      Rolling windows done. (RSS: {_mem_mb()} MB)")

    # --- Shift-based features (previous transaction on same card) ---
    print("      Shift-based features (previous txn on same card)...")
    trans = trans.with_columns([
        # Minutes since last transaction on same card
        ((pl.col("trans_dt") - pl.col("trans_dt").shift(1).over("crd_num"))
         .dt.total_minutes().cast(pl.Float64).fill_null(99999.0))
        .alias("time_since_last_txn_minutes"),

        # Channel switch: entry mode differs from previous txn
        pl.when(pl.col("dcfm_drvd_trans_entry_typ_code").shift(1).over("crd_num").is_null())
        .then(0)
        .when(pl.col("dcfm_drvd_trans_entry_typ_code") !=
              pl.col("dcfm_drvd_trans_entry_typ_code").shift(1).over("crd_num"))
        .then(1).otherwise(0).cast(pl.Int32).alias("channel_switch_flag"),

        # Temp columns for declined-then-approved
        pl.col("dfnse_edge_trans_decsn_typ_code").shift(1).over("crd_num").alias("_prev_decision"),
        pl.col("trans_dt").shift(1).over("crd_num").alias("_prev_dt"),
    ])

    # Declined then approved within 1 hour on same card
    trans = trans.with_columns(
        pl.when(
            (pl.col("_prev_decision") == "D")
            & (pl.col("dfnse_edge_trans_decsn_typ_code") == "A")
            & ((pl.col("trans_dt") - pl.col("_prev_dt")).dt.total_minutes() <= 60)
        ).then(1).otherwise(0).cast(pl.Int32).alias("declined_then_approved_flag")
    ).drop(["_prev_decision", "_prev_dt"])

    # --- Partition-based features ---
    print("      Partition-based features (z-score, percentile, hour dev, new merchant)...")
    trans = trans.with_columns([
        # Z-score of amount vs card's historical mean/std
        ((pl.col("trans_amt") - pl.col("trans_amt").mean().over("crd_num"))
         / (pl.col("trans_amt").std().over("crd_num") + 1e-10))
        .alias("amt_zscore_vs_card"),

        # Percentile rank of amount within its MCC category
        (pl.col("trans_amt").rank("ordinal").over("mrch_ind_clsfcn_code").cast(pl.Float64)
         / pl.col("trans_amt").count().over("mrch_ind_clsfcn_code").cast(pl.Float64))
        .alias("amt_pctile_vs_mcc"),

        # Absolute deviation of txn hour from card's typical hour
        (pl.col("trans_dt").dt.hour().cast(pl.Float64)
         - pl.col("trans_dt").dt.hour().cast(pl.Float64).mean().over("crd_num")).abs()
        .alias("txn_hour_deviation"),

        # New merchant flag: first-ever visit to this merchant by this card
        pl.col("trans_dt").shift(1).over("crd_num", "trans_mrch_nm").is_null()
        .cast(pl.Int32).alias("new_merchant_flag"),
    ])

    # ---- Step 2: Join with other source tables ----
    print(f"    Step 2: Joining source tables... (RSS: {_mem_mb()} MB)")
    sig_cols = [
        "crd_num", "trans_dt",
        "v6_hr_queued_trans_cnt", "v24_hr_queued_trans_cnt",
        "last_hr_sig_decln_trans_amt", "curr_spend_ratio",
        "v3_mnth_crd_hldr_tot_dispt_cnt", "v3_mnth_crd_hldr_tot_dispt_amt",
        "apprd_frd_ind", "dcln_frd_ind", "drvd_trans_frd_ind",
        "tkn_dvc_crd_cnt", "tot_tkn_dvc_cnt",
        "sec_mstr_frd_rprt_dt",
    ]
    joined = trans.join(sig_df.select(sig_cols), on=["crd_num", "trans_dt"], how="left")

    # Asof-join daily aggregates (closest aggr_dt <= trans_dt per card)
    joined = joined.with_columns(pl.col("trans_dt").cast(pl.Date).alias("trans_date"))
    dly_sorted = dly_df.sort("crd_num", "aggr_dt")
    joined = joined.sort("crd_num", "trans_date")
    result = joined.join_asof(
        dly_sorted, left_on="trans_date", right_on="aggr_dt",
        by="crd_num", strategy="backward",
    )
    del joined, dly_sorted; gc.collect()
    print(f"      Joins done. (RSS: {_mem_mb()} MB)")

    # ---- Step 3: Spreadsheet derived features ----
    print("    Step 3: Spreadsheet derived features...")
    result = result.with_columns(
        pl.max_horizontal("apprd_frd_ind", "dcln_frd_ind").alias("final_fraud_flag"),
    )
    result = result.with_columns(
        pl.col("sec_mstr_frd_rprt_dt").str.to_date("%Y%m%d", strict=False)
        .alias("report_date_parsed"),
    )
    result = result.with_columns(
        pl.when(pl.max_horizontal("apprd_frd_ind", "dcln_frd_ind") >= 1)
        .then(pl.coalesce(["report_date_parsed", "msrmnt_prd_dt"]))
        .otherwise(pl.col("msrmnt_prd_dt"))
        .alias("ref_date"),
    )

    # ---- Step 4: Engineered features ----
    print("    Step 4: Engineered features...")
    result = result.with_columns([
        # Amount transforms
        pl.col("trans_amt").log1p().alias("trans_amt_log"),
        (pl.col("trans_amt") / (pl.col("v24_hr_mrch_ctgy_trans_amt") + 1.0))
        .alias("amt_to_24hr_mrch_ratio"),
        (pl.col("trans_amt") / (pl.col("v48_hr_csh_auth_vlcty_amt") + 1.0))
        .alias("amt_to_cash_vel_ratio"),

        # Risk score features
        pl.when((pl.col("vaa_adv_auth_risk_scr") > 500)
                | (pl.col("trans_curr_frd_falcon_scr") > 500))
        .then(1).otherwise(0).cast(pl.Int32).alias("high_risk_score_flag"),
        (pl.col("vaa_adv_auth_risk_scr")
         * pl.col("trans_curr_frd_falcon_scr").cast(pl.Float64) / 1e6)
        .alias("risk_score_product"),

        # CVV mismatch
        pl.when((pl.col("cvv2_vldn_output_code") == "N")
                | (pl.col("cvv_vrfcn_rslt_code") == "N"))
        .then(1).otherwise(0).cast(pl.Int32).alias("cvv_mismatch"),

        # Channel / entry mode
        pl.when(pl.col("ecom_trans_sec_lvl_typ_code") != "")
        .then(1).otherwise(0).cast(pl.Int32).alias("is_ecommerce"),
        pl.when(pl.col("dcfm_drvd_trans_entry_typ_code").is_in(["07", "80", "81"]))
        .then(1).otherwise(0).cast(pl.Int32).alias("is_contactless_or_token"),

        # Age / distance buckets
        pl.when(pl.col("crd_acct_age") < 90).then(0)
        .when(pl.col("crd_acct_age") < 365).then(1)
        .when(pl.col("crd_acct_age") < 1825).then(2)
        .otherwise(3).cast(pl.Int32).alias("acct_age_bucket"),
        pl.when(pl.col("curr_plstc_iss_dt_to_trans_dt_days_diff") < 30).then(0)
        .when(pl.col("curr_plstc_iss_dt_to_trans_dt_days_diff") < 180).then(1)
        .when(pl.col("curr_plstc_iss_dt_to_trans_dt_days_diff") < 730).then(2)
        .otherwise(3).cast(pl.Int32).alias("plastic_age_bucket"),
        pl.when(pl.col("mrch_zip_cd_trvl_distance") < 10).then(0)
        .when(pl.col("mrch_zip_cd_trvl_distance") < 50).then(1)
        .when(pl.col("mrch_zip_cd_trvl_distance") < 200).then(2)
        .otherwise(3).cast(pl.Int32).alias("travel_distance_bucket"),

        # Flags
        pl.when(pl.col("trnsnt_data_queue_flg") == "Y")
        .then(1).otherwise(0).cast(pl.Int32).alias("is_queued"),
        pl.when(pl.col("auth_rgn_id") == "US")
        .then(1).otherwise(0).cast(pl.Int32).alias("is_domestic"),

        # Time features
        pl.col("trans_dt").dt.hour().cast(pl.Int32).alias("hour_of_day"),
        pl.col("trans_dt").dt.weekday().cast(pl.Int32).alias("day_of_week"),
        pl.when(pl.col("trans_dt").dt.hour() < 6)
        .then(1).otherwise(0).cast(pl.Int32).alias("is_night_txn"),

        # Cross-table ratios
        (pl.col("v3_mnth_crd_hldr_tot_dispt_cnt").cast(pl.Float64)
         / (pl.col("tkn_dvc_crd_cnt").cast(pl.Float64) + 1.0))
        .alias("dispute_per_device"),
        (pl.col("v24_hr_queued_trans_cnt").cast(pl.Float64)
         / (pl.col("v24_hr_trans_cnt").cast(pl.Float64) + 1.0))
        .alias("queued_to_total_ratio"),
    ])

    # ---- Step 5: Cross-table interaction features ----
    print("    Step 5: Cross-table interaction features...")
    result = result.with_columns([
        # Account age bucket * log amount
        (pl.col("acct_age_bucket").cast(pl.Float64) * pl.col("trans_amt").log1p())
        .alias("acct_age_x_amt"),
        # Plastic age bucket * travel distance bucket
        (pl.col("plastic_age_bucket") * pl.col("travel_distance_bucket"))
        .cast(pl.Int32).alias("plastic_age_x_travel"),
        # High risk flag * 6hr txn count
        (pl.col("high_risk_score_flag") * pl.col("txn_count_6hr"))
        .cast(pl.Int32).alias("risk_velocity_interaction"),
        # Token devices on card / total token devices
        (pl.col("tkn_dvc_crd_cnt").cast(pl.Float64)
         / (pl.col("tot_tkn_dvc_cnt").cast(pl.Float64) + 1.0))
        .alias("devices_per_card_ratio"),
    ])

    # ---- Select final 43 columns ----
    output_cols = [
        # Keys (3)
        "trans_id", "crd_num", "trans_dt",
        # Spreadsheet derived (2)
        "final_fraud_flag", "ref_date",
        # Passthrough from joins (3)
        "curr_spend_ratio", "wkly_sig_trans_amt", "wkly_sig_trans_spnd_ratio",
        # Engineered - amounts (3)
        "trans_amt_log", "amt_to_24hr_mrch_ratio", "amt_to_cash_vel_ratio",
        # Engineered - risk scores (2)
        "high_risk_score_flag", "risk_score_product",
        # Engineered - verification (1)
        "cvv_mismatch",
        # Engineered - channel (2)
        "is_ecommerce", "is_contactless_or_token",
        # Engineered - buckets (3)
        "acct_age_bucket", "plastic_age_bucket", "travel_distance_bucket",
        # Engineered - flags (2)
        "is_queued", "is_domestic",
        # Engineered - time (3)
        "hour_of_day", "day_of_week", "is_night_txn",
        # Engineered - cross-table (2)
        "dispute_per_device", "queued_to_total_ratio",
        # NEW: velocity / burst (5)
        "txn_count_1hr", "txn_count_6hr",
        "amt_stddev_24hr", "unique_merchants_24hr", "max_amt_ratio_24hr",
        # NEW: amount deviation (2)
        "amt_zscore_vs_card", "amt_pctile_vs_mcc",
        # NEW: geographic / channel anomaly (3)
        "distinct_auth_regions_7d", "channel_switch_flag", "new_merchant_flag",
        # NEW: time-based anomaly (2)
        "time_since_last_txn_minutes", "txn_hour_deviation",
        # NEW: account-level cross features (3)
        "acct_age_x_amt", "plastic_age_x_travel", "risk_velocity_interaction",
        # NEW: network / device (2)
        "devices_per_card_ratio", "declined_then_approved_flag",
    ]

    final = result.select(output_cols)
    print(f"    fraud_derived_features: {final.shape}")
    return final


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
# Hopsworks insertion (with provenance via parents)
# ---------------------------------------------------------------------------

BATCH_SIZE = 500_000


def create_and_insert_fg(fs, name: str, df: pl.DataFrame, config: dict,
                         parents: list = None):
    """Create an online feature group (with parents for provenance) and insert data in batches."""
    print(f"\n  Creating feature group '{name}'...")

    kwargs = dict(
        name=name,
        version=1,
        description=config["description"],
        primary_key=config["primary_key"],
        event_time=config["event_time"],
        features=config["features"],
        online_enabled=False,
    )
    if parents:
        kwargs["parents"] = parents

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
        fg.insert(batch_df, write_options={"wait_for_job": True})
        rows_inserted += len(batch_df)
        del batch_df
        gc.collect()

    elapsed = time.time() - start
    print(f"  Inserted {rows_inserted:,} rows in {elapsed:.1f}s ({rows_inserted / elapsed:.0f} rows/s)")

    return fg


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

    # fraud_derived_features derives from all 5 source FGs
    create_and_insert_fg(
        fs, "fraud_derived_features", fraud_derived_df, FRAUD_DERIVED_FEATURES_CONFIG,
        parents=[
            source_fgs["trans_crd_authrztn"],
            source_fgs["trans_card_authrzn_sig_tran_aggr"],
            source_fgs["dbt_crd_trans_dly_aggr_crd"],
            source_fgs["acct_ttl_tax_cert"],
            source_fgs["debit"],
        ],
    )

    print("\n" + "=" * 60)
    print("Done! Derived feature groups created and populated.")
    print("=" * 60)


if __name__ == "__main__":
    main()
