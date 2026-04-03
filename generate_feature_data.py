"""
Generate synthetic debit card fraud data and insert into Hopsworks feature groups.

Usage:
    python3 generate_feature_data.py                    # 1M transactions (default)
    python3 generate_feature_data.py --rows 1000        # small test
    python3 generate_feature_data.py --tables trans_crd_authrztn,debit
    python3 generate_feature_data.py --batch-size 50000
"""

import argparse
import datetime
import string
import sys
import time

import numpy as np
import polars as pl

import hopsworks
from hsfs.feature import Feature


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_TRANS_ROWS = 1_000_000
DEFAULT_BATCH_SIZE = 250_000

ALL_TABLES = [
    "trans_crd_authrztn",
    "trans_card_authrzn_sig_tran_aggr",
    "dbt_crd_trans_dly_aggr_crd",
    "acct_ttl_tax_cert",
    "debit",
]

# MCC codes for debit-card-relevant merchant categories
MCC_CODES = [
    "5411", "5812", "5541", "5311", "5999", "5912", "5814",
    "7011", "4829", "5310", "5691", "5651", "5200", "5732",
    "5331", "7523", "5542", "8011", "8021", "5047",
]

MERCHANT_PREFIXES = [
    "WALMART", "TARGET", "COSTCO", "KROGER", "WALGREENS", "CVS PHARMACY",
    "HOME DEPOT", "LOWES", "MCDONALDS", "STARBUCKS", "SHELL OIL",
    "CHEVRON", "BP AMOCO", "EXXONMOBIL", "AMAZON", "BEST BUY",
    "DOLLAR GENERAL", "FAMILY DOLLAR", "ALDI", "PUBLIX", "WAWA",
    "SHEETZ", "7-ELEVEN", "CIRCLE K", "SPEEDWAY", "PILOT TRAVEL",
    "SUBWAY", "WENDYS", "BURGER KING", "CHICK-FIL-A", "TACO BELL",
    "PIZZA HUT", "DOMINOS", "CHIPOTLE", "PANERA BREAD", "DUNKIN",
    "RITE AID", "SAMS CLUB", "BJS WHOLESALE", "TRADER JOES",
    "WHOLE FOODS", "SAFEWAY", "ALBERTSONS", "HEB GROCERY",
    "MEIJER", "GIANT EAGLE", "FOOD LION", "STOP AND SHOP",
    "MARSHALLS", "TJ MAXX",
]

DEBIT_NETWORKS = ["STAR", "PULSE", "NYCE", "ACCEL", "SHAZAM"]
DEBIT_NETWORK_WEIGHTS = [0.35, 0.25, 0.20, 0.12, 0.08]

AUTH_REGIONS = ["US", "CA", "EU", "AP", "LA"]
AUTH_REGION_WEIGHTS = [0.80, 0.05, 0.08, 0.05, 0.02]


# ---------------------------------------------------------------------------
# Shared pool generators
# ---------------------------------------------------------------------------

def generate_card_pool(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate pool of unique 16-digit card numbers (masked format)."""
    prefixes = ["4000", "4111", "4222", "4333", "4444", "4500", "4600", "4700"]
    cards = []
    for i in range(n):
        pfx = prefixes[i % len(prefixes)]
        suffix = f"{rng.integers(0, 10**12):012d}"
        cards.append(f"{pfx}{suffix}")
    return np.array(cards)


def generate_acct_pool(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate pool of unique account IDs."""
    return np.array([f"ACCT{i:08d}" for i in range(1, n + 1)])


def generate_merchant_names(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate pool of realistic merchant names with location suffixes."""
    names = []
    cities = [
        "NYC", "LA", "CHI", "HOU", "PHX", "PHL", "SA", "SD", "DAL", "SJ",
        "PIT", "CLE", "CIN", "COL", "IND", "DET", "MIL", "MIN", "STL", "KC",
    ]
    for i in range(n):
        prefix = MERCHANT_PREFIXES[i % len(MERCHANT_PREFIXES)]
        city = cities[rng.integers(0, len(cities))]
        store_num = rng.integers(100, 9999)
        names.append(f"{prefix} #{store_num} {city}")
    return np.array(names)


def generate_processor_ids(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate acquiring processor IDs."""
    return np.array([f"PROC{i:04d}" for i in range(1, n + 1)])


def generate_token_requestor_ids(n: int) -> np.ndarray:
    """Generate token requestor IDs."""
    return np.array([f"TR{i:06d}" for i in range(1, n + 1)])


def generate_wallet_ids(n: int) -> np.ndarray:
    """Generate wallet IDs."""
    return np.array([f"WLT{i:08d}" for i in range(1, n + 1)])


def weighted_choice(rng: np.random.Generator, choices: list, weights: list, n: int) -> np.ndarray:
    """Draw n samples from choices with given weights."""
    p = np.array(weights, dtype=float)
    p /= p.sum()
    return rng.choice(choices, size=n, p=p)


def random_timestamps(rng: np.random.Generator, n: int, days_back: int = 365) -> np.ndarray:
    """Generate random timestamps over past `days_back` days with realistic hour weighting."""
    now = datetime.datetime(2026, 3, 31, tzinfo=None)
    start = now - datetime.timedelta(days=days_back)
    start_ts = start.timestamp()
    end_ts = now.timestamp()

    # Generate uniform random seconds
    seconds = rng.uniform(start_ts, end_ts, size=n)

    # Apply hour-of-day weighting: boost 10am-8pm
    dts = (seconds - start_ts) % 86400  # second of day
    hours = dts / 3600
    # Acceptance probability: higher during business hours
    accept_prob = np.where(
        (hours >= 10) & (hours <= 20), 0.9,
        np.where((hours >= 7) & (hours < 10), 0.5,
                 np.where((hours > 20) & (hours <= 23), 0.4, 0.1))
    )
    # Rejection sampling (accept or shift to daytime)
    reject = rng.random(n) > accept_prob
    # Shift rejected samples to 10am-8pm
    new_hour = rng.uniform(10, 20, size=n)
    seconds = np.where(reject, seconds - dts + new_hour * 3600, seconds)

    return (seconds * 1_000_000).astype("datetime64[us]")


def power_law_indices(rng: np.random.Generator, pool_size: int, n: int, alpha: float = 1.5) -> np.ndarray:
    """Draw indices from a power-law distribution (some items much more popular)."""
    weights = np.arange(1, pool_size + 1, dtype=float) ** (-alpha)
    weights /= weights.sum()
    return rng.choice(pool_size, size=n, p=weights)


# ---------------------------------------------------------------------------
# Table generators
# ---------------------------------------------------------------------------

def generate_trans_crd_authrztn(
    n: int,
    card_pool: np.ndarray,
    merchant_names: np.ndarray,
    processor_ids: np.ndarray,
    wallet_ids: np.ndarray,
    token_requestor_ids: np.ndarray,
    rng: np.random.Generator,
    shared_crd_nums: np.ndarray = None,
    shared_trans_dts: np.ndarray = None,
) -> pl.DataFrame:
    """Generate trans_crd_authrztn table."""
    print(f"  Generating trans_crd_authrztn ({n:,} rows)...")

    # Card numbers: use shared if provided, else power-law distribution
    if shared_crd_nums is not None:
        crd_nums = shared_crd_nums
    else:
        card_indices = power_law_indices(rng, len(card_pool), n)
        crd_nums = card_pool[card_indices]

    # Timestamps: use shared if provided
    if shared_trans_dts is not None:
        trans_dts = shared_trans_dts
    else:
        trans_dts = random_timestamps(rng, n)

    # Transaction amounts: lognormal
    trans_amts = np.clip(rng.lognormal(mean=3.5, sigma=1.2, size=n), 0.01, 10000.0)
    trans_amts = np.round(trans_amts, 2)

    # Risk scores: right-skewed
    vaa_scores = np.round(rng.beta(2, 8, size=n) * 999, 1)

    # Falcon fraud scores: right-skewed
    falcon_scores = (rng.beta(2, 8, size=n) * 999).astype(np.int32)

    # Trace numbers: unique alphanumeric (vectorized)
    chars = np.array(list(string.ascii_uppercase + string.digits))
    trace_matrix = chars[rng.integers(0, len(chars), size=(n, 12))]
    trace_nums = np.array(["".join(row) for row in trace_matrix])

    # Strategy IDs
    strategies = [f"S{i:03d}" for i in range(1, 21)]
    strat_weights = rng.dirichlet(np.ones(20))
    frd_strtgy = weighted_choice(rng, strategies, strat_weights.tolist(), n)

    # Transaction codes
    trans_codes = ["00", "01", "05", "10", "28", "51", "54", "76"]
    tc_weights = [0.40, 0.15, 0.10, 0.10, 0.05, 0.08, 0.07, 0.05]
    src_syst_codes = weighted_choice(rng, trans_codes, tc_weights, n)

    # Velocity counts
    _24_hr_trans_cnt = rng.poisson(5, n).astype(np.int32)
    _24_hr_mrch_ctgy_trans_amt = np.round(np.clip(rng.lognormal(3.0, 1.0, n), 0, 5000), 2)
    _24_hr_mrch_ctgy_trans_cnt = rng.poisson(2, n).astype(np.int32)

    # Network IDs
    ntwrk_ids = weighted_choice(rng, DEBIT_NETWORKS, DEBIT_NETWORK_WEIGHTS, n)

    # Processor IDs
    proc_idx = rng.integers(0, len(processor_ids), n)
    proc_ids = processor_ids[proc_idx]

    # Travel distance: exponential, most near 0
    travel_dist = np.round(np.clip(rng.exponential(30, n), 0, 5000), 1)

    # Cash velocity: 70% zero
    cash_vel = np.where(
        rng.random(n) < 0.7, 0.0,
        np.round(np.clip(rng.lognormal(4, 1, n), 0, 5000), 2),
    )

    # Code columns
    frd_non_mon = weighted_choice(rng, ["0", "1", "2", "3"], [0.80, 0.10, 0.05, 0.05], n)
    cvv2_codes = weighted_choice(rng, ["M", "N", "P", "S", "U", ""], [0.70, 0.10, 0.05, 0.05, 0.05, 0.05], n)
    cvv_codes = weighted_choice(rng, ["M", "N", "P", "U", ""], [0.75, 0.10, 0.05, 0.05, 0.05], n)

    # Age and diff columns
    crd_acct_age = rng.integers(30, 7300, n, dtype=np.int32)
    plastic_diff = np.clip(rng.exponential(365, n), 0, 1825).astype(np.int32)
    mobile_diff = np.clip(rng.exponential(180, n), 0, 1825).astype(np.int32)

    # More code columns
    ecom_codes = weighted_choice(rng, ["01", "02", "03", "04", "05", ""], [0.25, 0.20, 0.15, 0.15, 0.15, 0.10], n)
    entry_codes = weighted_choice(rng, ["01", "02", "05", "07", "09", "80", "81", "90"],
                                  [0.25, 0.20, 0.15, 0.10, 0.05, 0.10, 0.10, 0.05], n)
    decision_codes = weighted_choice(rng, ["A", "D", "R"], [0.85, 0.10, 0.05], n)

    # Falcon client text fields
    falcon13_vals = [f"CD13_{i:02d}" for i in range(10)]
    falcon15_vals = [f"CD15_{i:02d}" for i in range(10)]
    falcon13 = rng.choice(falcon13_vals, n)
    falcon15 = rng.choice(falcon15_vals, n)

    # Merchant numbers
    mrch_idx = rng.integers(0, len(merchant_names), n)
    mrch_nums = np.array([f"MID{i:010d}" for i in rng.integers(1, 100000, n)])
    mrch_names = merchant_names[mrch_idx]

    # Wallet IDs (15% null) — use list to ensure proper string/null typing
    wlt_idx = rng.integers(0, len(wallet_ids), n)
    wlt = wallet_ids[wlt_idx]
    wlt_mask = rng.random(n) < 0.15
    wlt = [None if wlt_mask[i] else wlt[i] for i in range(n)]

    # MCC codes
    mcc = rng.choice(MCC_CODES, n)

    # Queue flag
    queue_flg = weighted_choice(rng, ["Y", "N"], [0.05, 0.95], n)

    # Auth region
    auth_rgn = weighted_choice(rng, AUTH_REGIONS, AUTH_REGION_WEIGHTS, n)

    # 3DS protocol
    _3ds = weighted_choice(rng, ["1.0", "2.0", "2.1", "2.2", ""], [0.05, 0.10, 0.20, 0.50, 0.15], n)

    # Token requestor (40% null) — use list to ensure proper string/null typing
    tkn_idx = rng.integers(0, len(token_requestor_ids), n)
    tkn = token_requestor_ids[tkn_idx]
    tkn_mask = rng.random(n) < 0.40
    tkn = [None if tkn_mask[i] else tkn[i] for i in range(n)]

    # Measurement period date (first of month)
    trans_dt_series = pl.Series("trans_dt", trans_dts)
    msrmnt_dates = trans_dt_series.cast(pl.Date).dt.truncate("1mo")

    df = pl.DataFrame({
        "trans_id": np.arange(1, n + 1, dtype=np.int64),
        "crd_num": crd_nums,
        "trans_dt": trans_dts,
        "msrmnt_prd_dt": msrmnt_dates,
        "vaa_adv_auth_risk_scr": vaa_scores,
        "trans_amt": trans_amts,
        "frd_strtgy_id": frd_strtgy,
        "trans_auth_trace_num": trace_nums,
        "src_syst_trans_code": src_syst_codes,
        "v24_hr_trans_cnt": _24_hr_trans_cnt,
        "v24_hr_mrch_ctgy_trans_amt": _24_hr_mrch_ctgy_trans_amt,
        "v24_hr_mrch_ctgy_trans_cnt": _24_hr_mrch_ctgy_trans_cnt,
        "trans_auth_ntwrk_id": ntwrk_ids,
        "trans_auth_acqring_prcssr_id": proc_ids,
        "mrch_zip_cd_trvl_distance": travel_dist,
        "v48_hr_csh_auth_vlcty_amt": cash_vel,
        "frd_detctn_non_montry_trans_prmtd_code": frd_non_mon,
        "cvv2_vldn_output_code": cvv2_codes,
        "cvv_vrfcn_rslt_code": cvv_codes,
        "crd_acct_age": crd_acct_age,
        "curr_plstc_iss_dt_to_trans_dt_days_diff": plastic_diff,
        "lst_mbl_add_dt_to_trans_dt_days_diff": mobile_diff,
        "ecom_trans_sec_lvl_typ_code": ecom_codes,
        "dcfm_drvd_trans_entry_typ_code": entry_codes,
        "dfnse_edge_trans_decsn_typ_code": decision_codes,
        "falcon_client_dfn_13_txt": falcon13,
        "falcon_client_dfn_15_txt": falcon15,
        "trans_mrch_num": mrch_nums,
        "falcon_wallet_id": wlt,
        "mrch_ind_clsfcn_code": mcc,
        "trans_mrch_nm": mrch_names,
        "trans_curr_frd_falcon_scr": falcon_scores,
        "trnsnt_data_queue_flg": queue_flg,
        "auth_rgn_id": auth_rgn,
        "v3ds_prtcl_ver_code": _3ds,
        "trans_tkn_rqstr_id": tkn,
    })

    return df


def generate_trans_card_authrzn_sig_tran_aggr(
    n: int,
    card_pool: np.ndarray,
    rng: np.random.Generator,
    shared_crd_nums: np.ndarray = None,
    shared_trans_dts: np.ndarray = None,
) -> pl.DataFrame:
    """Generate trans_card_authrzn_sig_tran_aggr table (1:1 with transactions)."""
    print(f"  Generating trans_card_authrzn_sig_tran_aggr ({n:,} rows)...")

    # Use shared keys from trans_crd_authrztn if provided (ensures 1:1 join)
    if shared_crd_nums is not None:
        crd_nums = shared_crd_nums
    else:
        card_indices = power_law_indices(rng, len(card_pool), n)
        crd_nums = card_pool[card_indices]
    if shared_trans_dts is not None:
        trans_dts = shared_trans_dts
    else:
        trans_dts = random_timestamps(rng, n)

    # Queued transaction counts
    _6hr_cnt = rng.poisson(1, n).astype(np.int32)
    _24hr_cnt = rng.poisson(3, n).astype(np.int32)

    # Declined amount: 80% zero
    decln_amt = np.where(
        rng.random(n) < 0.8, 0.0,
        np.round(np.clip(rng.lognormal(3, 1, n), 0, 5000), 2),
    )

    # Spend ratio
    spend_ratio = np.round(np.clip(rng.normal(1.0, 0.3, n), 0, 5), 3)

    # Dispute counts: 95% zero
    dispute_mask = rng.random(n) < 0.95
    disp_cnt = np.where(dispute_mask, 0, rng.poisson(1, n) + 1).astype(np.int32)
    disp_amt = np.where(dispute_mask, 0.0, np.round(np.clip(rng.lognormal(4, 1, n), 0, 10000), 2))

    # Fraud indicators
    apprd_frd = (rng.random(n) < 0.005).astype(np.int32)
    dcln_frd = (rng.random(n) < 0.003).astype(np.int32)
    drvd_frd = np.maximum(apprd_frd, dcln_frd)

    # Token/device counts
    tkn_dvc_cnt = (rng.poisson(2, n) + 1).astype(np.int32)
    tot_dvc_cnt = (rng.poisson(3, n) + 1).astype(np.int32)

    # Fraud report date: 99% null, rest YYYYMMDD within 30 days of trans_dt
    report_mask = rng.random(n) < 0.01
    offsets = rng.integers(1, 30, n)
    report_dt_arr = trans_dts.astype("datetime64[D]") + offsets.astype("timedelta64[D]")
    report_strs = [str(d).replace("-", "") for d in report_dt_arr]
    report_dates = [report_strs[i] if report_mask[i] else None for i in range(n)]

    trans_dt_series = pl.Series("trans_dt", trans_dts)
    msrmnt_dates = trans_dt_series.cast(pl.Date).dt.truncate("1mo")

    df = pl.DataFrame({
        "crd_num": crd_nums,
        "trans_dt": trans_dts,
        "msrmnt_prd_dt": msrmnt_dates,
        "v6_hr_queued_trans_cnt": _6hr_cnt,
        "v24_hr_queued_trans_cnt": _24hr_cnt,
        "last_hr_sig_decln_trans_amt": decln_amt,
        "curr_spend_ratio": spend_ratio,
        "v3_mnth_crd_hldr_tot_dispt_cnt": disp_cnt,
        "v3_mnth_crd_hldr_tot_dispt_amt": disp_amt,
        "apprd_frd_ind": apprd_frd,
        "dcln_frd_ind": dcln_frd,
        "drvd_trans_frd_ind": drvd_frd,
        "tkn_dvc_crd_cnt": tkn_dvc_cnt,
        "tot_tkn_dvc_cnt": tot_dvc_cnt,
        "sec_mstr_frd_rprt_dt": report_dates,
    })

    # Deduplicate on primary key (crd_num, trans_dt)
    df = df.unique(subset=["crd_num", "trans_dt"], keep="first")

    return df


def generate_dbt_crd_trans_dly_aggr_crd(
    n: int,
    card_pool: np.ndarray,
    rng: np.random.Generator,
    transaction_cards: np.ndarray = None,
) -> pl.DataFrame:
    """Generate dbt_crd_trans_dly_aggr_crd table (daily card aggregation)."""
    print(f"  Generating dbt_crd_trans_dly_aggr_crd ({n:,} rows)...")

    # Use actual transaction cards if provided (ensures asof-join matches)
    if transaction_cards is not None:
        card_indices = rng.integers(0, len(transaction_cards), n)
        crd_nums = transaction_cards[card_indices]
    else:
        subset_size = min(len(card_pool), n // 5 + 1)
        card_subset = card_pool[:subset_size]
        card_indices = rng.integers(0, subset_size, n)
        crd_nums = card_subset[card_indices]

    # Dates over past 365 days (matches trans_crd_authrztn date range)
    base_date = np.datetime64("2026-03-31")
    day_offsets = rng.integers(0, 365, n)
    aggr_dates = base_date - day_offsets.astype("timedelta64[D]")

    wkly_amt = np.round(np.clip(rng.lognormal(5, 1.0, n), 0, 50000), 2)
    spend_ratio = np.round(np.clip(rng.normal(1.0, 0.4, n), 0, 10), 3)

    df = pl.DataFrame({
        "crd_num": crd_nums,
        "aggr_dt": aggr_dates,
        "wkly_sig_trans_amt": wkly_amt,
        "wkly_sig_trans_spnd_ratio": spend_ratio,
    })

    # Deduplicate on primary key (crd_num, aggr_dt)
    df = df.unique(subset=["crd_num", "aggr_dt"], keep="first")

    return df


def generate_acct_ttl_tax_cert(
    n: int,
    acct_pool: np.ndarray,
    rng: np.random.Generator,
) -> pl.DataFrame:
    """Generate acct_ttl_tax_cert table (account reference data)."""
    print(f"  Generating acct_ttl_tax_cert ({n:,} rows)...")

    acct_ids = acct_pool[:n]

    # Close dates: 85% = "0" (open), 15% = date in past 2 years
    close_mask = rng.random(n) < 0.85
    days_back = rng.integers(1, 730, n)
    base = np.datetime64("2026-03-31")
    close_dt_arr = base - days_back.astype("timedelta64[D]")
    close_dates = np.where(
        close_mask,
        "0",
        np.array([str(d).replace("-", "") for d in close_dt_arr]),
    )

    last_modified = random_timestamps(rng, n)

    df = pl.DataFrame({
        "acct_id": acct_ids,
        "cust_src_syst_acct_close_date": close_dates,
        "last_modified": last_modified,
    })

    return df


def generate_debit(
    n: int,
    acct_pool: np.ndarray,
    rng: np.random.Generator,
) -> pl.DataFrame:
    """Generate debit table (non-monetary account change events)."""
    print(f"  Generating debit ({n:,} rows)...")

    # Account IDs: power-law distribution
    acct_subset_size = min(len(acct_pool), 30_000)
    acct_indices = power_law_indices(rng, acct_subset_size, n, alpha=1.2)
    acct_ids = acct_pool[acct_indices]

    # Transaction codes for non-monetary events
    tran_codes = weighted_choice(
        rng,
        ["037", "056", "064", "699", "100", "200", "300"],
        [0.15, 0.15, 0.10, 0.10, 0.20, 0.15, 0.15],
        n,
    )

    # Date components
    year_weights = [0.15, 0.35, 0.50]
    adt_yrs = weighted_choice(rng, ["24", "25", "26"], year_weights, n)
    adt_mos = np.array([f"{m:02d}" for m in rng.integers(1, 13, n)])
    adt_days = np.array([f"{d:02d}" for d in rng.integers(1, 29, n)])

    # Construct frd_ref_dt from components
    ref_dates = []
    for i in range(n):
        yr = int(adt_yrs[i]) + 2000
        mo = int(adt_mos[i])
        dy = int(adt_days[i])
        ref_dates.append(datetime.date(yr, mo, dy))

    df = pl.DataFrame({
        "event_id": np.arange(1, n + 1, dtype=np.int64),
        "acct_id": acct_ids,
        "tran_code": tran_codes,
        "adt_yr": adt_yrs,
        "adt_mo": adt_mos,
        "adt_day": adt_days,
        "frd_ref_dt": ref_dates,
    })

    return df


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
    """Create a feature group and insert data in generate-then-insert batches."""
    print(f"\n  Creating feature group '{table_name}'...")

    fg = fs.get_or_create_feature_group(
        name=table_name,
        version=1,
        description=config["description"],
        primary_key=config["primary_key"],
        event_time=config["event_time"],
        features=config["features"],
        online_enabled=True,
        stream=True,
    )

    num_batches = (total_rows + batch_size - 1) // batch_size
    print(f"  Inserting {total_rows:,} rows into '{table_name}' ({num_batches} batches of {batch_size:,})...")

    start_time = time.time()
    rows_inserted = 0

    for i in range(num_batches):
        batch_rows = min(batch_size, total_rows - i * batch_size)
        print(f"    Batch {i + 1}/{num_batches}: generating {batch_rows:,} rows...")
        batch_df = generator(batch_rows)
        print(f"    Batch {i + 1}/{num_batches}: inserting {len(batch_df):,} rows...")
        fg.multi_part_insert(batch_df)
        rows_inserted += len(batch_df)

    print(f"  Finalizing multi-part insert for '{table_name}'...")
    fg.finalize_multi_part_insert()

    elapsed = time.time() - start_time
    print(f"  Inserted {rows_inserted:,} rows in {elapsed:.1f}s ({rows_inserted / elapsed:.0f} rows/s)")

    print(f"  Triggering offline materialization for '{table_name}'...")
    try:
        fg.materialization_job.run(await_termination=False)
        print(f"  Materialization job launched for '{table_name}'")
    except Exception as e:
        print(f"  Warning: Could not start materialization job: {e}")

    return fg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic debit card fraud data for Hopsworks")
    parser.add_argument("--rows", type=int, default=DEFAULT_TRANS_ROWS,
                        help=f"Number of rows for trans_crd_authrztn (default: {DEFAULT_TRANS_ROWS:,})")
    parser.add_argument("--tables", type=str, default=None,
                        help=f"Comma-separated table names (default: all)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Batch size for insertion (default: {DEFAULT_BATCH_SIZE:,})")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--generate-only", action="store_true",
                        help="Only generate data, skip Hopsworks insertion")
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
        "dbt_crd_trans_dly_aggr_crd": max(1000, trans_rows // 10),
        "acct_ttl_tax_cert": max(500, trans_rows // 20),
        "debit": max(5000, trans_rows // 2),
    }

    print("=" * 60)
    print("Synthetic Debit Card Fraud Data Generator")
    print("=" * 60)
    print(f"Tables: {tables_to_process}")
    print(f"Row counts:")
    for t in tables_to_process:
        print(f"  {t}: {row_counts[t]:,}")
    print(f"Batch size: {batch_size:,}")
    print(f"Seed: {args.seed}")
    print()

    rng = np.random.default_rng(args.seed)

    # Generate shared entity pools
    print("Generating shared entity pools...")
    n_cards = max(50_000, trans_rows // 20)
    n_accts = max(50_000, trans_rows // 20)
    card_pool = generate_card_pool(n_cards, rng)
    acct_pool = generate_acct_pool(n_accts, rng)
    merchant_names = generate_merchant_names(5_000, rng)
    processor_ids = generate_processor_ids(50, rng)
    wallet_ids = generate_wallet_ids(20_000)
    token_requestor_ids = generate_token_requestor_ids(30)

    # Pre-generate shared (crd_num, trans_dt) pairs so that
    # trans_crd_authrztn and trans_card_authrzn_sig_tran_aggr reference the
    # same transactions (1:1 relationship), enabling correct joins in
    # compute_derived_features.py.
    print("Pre-generating shared transaction keys (crd_num, trans_dt)...")
    shared_card_indices = power_law_indices(rng, len(card_pool), trans_rows)
    shared_crd_nums = card_pool[shared_card_indices]
    shared_trans_dts = random_timestamps(rng, trans_rows)

    # Unique cards that appear in transactions (for daily aggregation table)
    transaction_cards = np.unique(shared_crd_nums)
    print(f"  Shared keys: {trans_rows:,} transactions across "
          f"{len(transaction_cards):,} unique cards")

    # Batch offset trackers: each generator slices from the shared arrays
    trans_offset = [0]
    sig_offset = [0]

    def _trans_generator(n):
        s = trans_offset[0]
        trans_offset[0] += n
        return generate_trans_crd_authrztn(
            n, card_pool, merchant_names, processor_ids, wallet_ids,
            token_requestor_ids, rng,
            shared_crd_nums=shared_crd_nums[s:s + n],
            shared_trans_dts=shared_trans_dts[s:s + n],
        )

    def _sig_generator(n):
        s = sig_offset[0]
        sig_offset[0] += n
        return generate_trans_card_authrzn_sig_tran_aggr(
            n, card_pool, rng,
            shared_crd_nums=shared_crd_nums[s:s + n],
            shared_trans_dts=shared_trans_dts[s:s + n],
        )

    generators = {
        "trans_crd_authrztn": _trans_generator,
        "trans_card_authrzn_sig_tran_aggr": _sig_generator,
        "dbt_crd_trans_dly_aggr_crd": lambda n: generate_dbt_crd_trans_dly_aggr_crd(
            n, card_pool, rng, transaction_cards=transaction_cards,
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
