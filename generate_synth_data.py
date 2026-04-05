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
import gc
import string
import sys
import time
from enum import Enum

import numpy as np
import polars as pl

import hopsworks
from hsfs.feature import Feature


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_TRANS_ROWS = 10_000_000
DEFAULT_BATCH_SIZE = 500_000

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
# Fraud scheme configuration
# ---------------------------------------------------------------------------

class FraudScheme(Enum):
    VELOCITY_SPIKE = "velocity_spike"
    CARD_TESTING = "card_testing"
    GEO_INCONSISTENCY = "geo_inconsistency"
    MERCHANT_ANOMALY = "merchant_anomaly"
    AMOUNT_ANOMALY = "amount_anomaly"
    ODD_HOUR = "odd_hour"
    HIGH_DECLINE_RATIO = "high_decline_ratio"
    CROSS_ENTITY = "cross_entity"


FRAUD_SCHEMES = list(FraudScheme)
FRAUD_SCHEME_WEIGHTS = [0.20, 0.15, 0.15, 0.10, 0.15, 0.10, 0.08, 0.07]

HIGH_RISK_MCC_CODES = [
    "5944",  # Jewelry stores
    "5094",  # Precious stones/metals
    "7995",  # Gambling
    "5045",  # Computers & peripherals
    "5065",  # Electronic parts
    "5946",  # Camera & photographic supply
    "5964",  # Direct marketing — catalog
]

SUSPICIOUS_MERCHANT_NAMES = [
    "CRYPTO EXCHANGE INTL", "GOLD BUYERS EXPRESS", "ONLINE GAMING SVCS",
    "WIRE TRANSFER DEPOT", "PREPAID CARDS PLUS", "DIGITAL GOODS STORE",
    "OVERSEAS ELECTRONICS", "GIFT CARD WAREHOUSE", "QUICK CASH ATM",
    "UNTRACEABLE PAYMENTS", "FOREIGN EXCHANGE HUB", "VIRTUAL CARD SHOP",
]

GEO_SETS = [
    ["US", "EU", "AP"],
    ["US", "LA", "CA"],
    ["EU", "AP", "LA"],
]


# ---------------------------------------------------------------------------
# Shared pool generators
# ---------------------------------------------------------------------------

def generate_card_pool(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate pool of unique 16-digit card numbers (vectorized)."""
    prefixes = np.array(["4000", "4111", "4222", "4333", "4444", "4500", "4600", "4700"])
    pfx = prefixes[np.arange(n) % len(prefixes)]
    suffixes = rng.integers(0, 10**12, size=n)
    suffix_strs = np.char.zfill(suffixes.astype(str), 12)
    return np.char.add(pfx, suffix_strs)


def generate_acct_pool(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate pool of unique account IDs (vectorized)."""
    nums = np.arange(1, n + 1)
    return np.char.add("ACCT", np.char.zfill(nums.astype(str), 8))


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
# Fraud overlay generation
# ---------------------------------------------------------------------------

def _make_empty_overlay(n: int) -> dict:
    """Create an empty fraud overlay dict with arrays of length n."""
    return {
        "is_fraud": np.zeros(n, dtype=bool),
        "scheme": np.full(n, "", dtype="U30"),
        # Column overrides (NaN = no override for floats, "" = no override for strings)
        "trans_amt": np.full(n, np.nan),
        "vaa_score": np.full(n, np.nan),
        "falcon_score": np.full(n, np.nan, dtype=np.float64),
        "v24_hr_trans_cnt": np.full(n, -1, dtype=np.int32),
        "v24_hr_mrch_ctgy_trans_cnt": np.full(n, -1, dtype=np.int32),
        "v24_hr_mrch_ctgy_trans_amt": np.full(n, np.nan),
        "travel_dist": np.full(n, np.nan),
        "cash_vel": np.full(n, np.nan),
        "auth_rgn": np.full(n, "", dtype="U5"),
        "entry_code": np.full(n, "", dtype="U5"),
        "decision_code": np.full(n, "", dtype="U5"),
        "mcc": np.full(n, "", dtype="U5"),
        "mrch_nm": np.full(n, "", dtype="U60"),
        "cvv2_code": np.full(n, "", dtype="U5"),
        "cvv_code": np.full(n, "", dtype="U5"),
        "queue_flg": np.full(n, "", dtype="U5"),
        "ecom_code": np.full(n, "", dtype="U5"),
        "wallet_id": np.full(n, "", dtype="U30"),
        "tkn_rqstr_id": np.full(n, "", dtype="U30"),
        # sig_tran_aggr overrides
        "sig_v6_hr_queued": np.full(n, -1, dtype=np.int32),
        "sig_v24_hr_queued": np.full(n, -1, dtype=np.int32),
        "sig_decln_amt": np.full(n, np.nan),
        "sig_spend_ratio": np.full(n, np.nan),
        "sig_tkn_dvc_crd_cnt": np.full(n, -1, dtype=np.int32),
        "sig_tot_tkn_dvc_cnt": np.full(n, -1, dtype=np.int32),
    }


def _cluster_timestamps(shared_trans_dts: np.ndarray, indices: np.ndarray,
                         base_ts: np.int64, window_minutes: int, rng: np.random.Generator):
    """Override timestamps at indices to cluster within a window, with microsecond jitter."""
    window_us = window_minutes * 60 * 1_000_000
    offsets = rng.integers(0, window_us, size=len(indices))
    # Add per-index jitter to avoid PK collisions
    jitter = np.arange(len(indices)) * 1_000  # 1ms apart minimum
    new_ts = base_ts + offsets + jitter
    shared_trans_dts[indices] = new_ts.astype("datetime64[us]")


def _apply_velocity_spike(card_indices: np.ndarray, shared_trans_dts: np.ndarray,
                           overlay: dict, rng: np.random.Generator):
    """Velocity spike: 10-20 rapid transactions within 30 minutes."""
    n_fraud = min(rng.integers(10, 21), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)

    # Cluster timestamps into a 30-minute window
    base_ts = shared_trans_dts[card_indices[0]].astype(np.int64)
    _cluster_timestamps(shared_trans_dts, chosen, base_ts, 30, rng)

    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.VELOCITY_SPIKE.value
    overlay["v24_hr_trans_cnt"][chosen] = rng.integers(20, 50, size=n_fraud).astype(np.int32)
    overlay["v24_hr_mrch_ctgy_trans_cnt"][chosen] = rng.integers(8, 20, size=n_fraud).astype(np.int32)
    overlay["falcon_score"][chosen] = rng.integers(800, 999, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(750, 980, size=n_fraud)
    overlay["queue_flg"][chosen] = "Y"
    # sig_tran_aggr
    overlay["sig_v6_hr_queued"][chosen] = rng.integers(8, 25, size=n_fraud).astype(np.int32)
    overlay["sig_v24_hr_queued"][chosen] = rng.integers(15, 40, size=n_fraud).astype(np.int32)
    overlay["sig_spend_ratio"][chosen] = np.round(rng.uniform(6.0, 20.0, size=n_fraud), 3)


def _apply_card_testing(card_indices: np.ndarray, shared_trans_dts: np.ndarray,
                         overlay: dict, rng: np.random.Generator):
    """Card testing: many small-amount transactions ($0.01-$5) within 2 hours."""
    n_fraud = min(rng.integers(5, 16), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)

    base_ts = shared_trans_dts[card_indices[0]].astype(np.int64)
    _cluster_timestamps(shared_trans_dts, chosen, base_ts, 120, rng)

    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.CARD_TESTING.value
    overlay["trans_amt"][chosen] = np.round(rng.uniform(0.01, 2.00, size=n_fraud), 2)
    overlay["mcc"][chosen] = rng.choice(["5999", "4829"], size=n_fraud)
    overlay["entry_code"][chosen] = "09"
    overlay["v24_hr_trans_cnt"][chosen] = rng.integers(15, 40, size=n_fraud).astype(np.int32)
    overlay["falcon_score"][chosen] = rng.integers(700, 999, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(600, 950, size=n_fraud)
    # Mostly declines (rapid-fire testing)
    decisions = rng.choice(["A", "D"], size=n_fraud, p=[0.15, 0.85])
    overlay["decision_code"][chosen] = decisions
    overlay["sig_decln_amt"][chosen] = np.where(
        decisions == "D",
        np.round(rng.uniform(0.01, 2.00, size=n_fraud), 2),
        0.0,
    )
    overlay["v24_hr_mrch_ctgy_trans_cnt"][chosen] = rng.integers(10, 30, size=n_fraud).astype(np.int32)


def _apply_geo_inconsistency(card_indices: np.ndarray, shared_trans_dts: np.ndarray,
                               overlay: dict, rng: np.random.Generator):
    """Geographic inconsistency: rapid region/entry-mode switching (impossible travel)."""
    n_fraud = min(rng.integers(4, 10), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)

    # Cluster within 2 hours
    base_ts = shared_trans_dts[card_indices[0]].astype(np.int64)
    _cluster_timestamps(shared_trans_dts, chosen, base_ts, 120, rng)

    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.GEO_INCONSISTENCY.value

    # Alternate regions — always non-US
    geo_set = GEO_SETS[rng.integers(0, len(GEO_SETS))]
    regions = [geo_set[i % len(geo_set)] for i in range(n_fraud)]
    overlay["auth_rgn"][chosen] = regions

    # Alternate entry modes — e-commerce / token
    entry_modes = ["09", "80", "81"]
    entries = [entry_modes[i % len(entry_modes)] for i in range(n_fraud)]
    overlay["entry_code"][chosen] = entries

    overlay["travel_dist"][chosen] = np.round(rng.uniform(2000, 8000, size=n_fraud), 1)
    overlay["falcon_score"][chosen] = rng.integers(800, 999, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(750, 990, size=n_fraud)
    overlay["trans_amt"][chosen] = np.round(rng.lognormal(6.5, 0.8, size=n_fraud), 2)


def _apply_merchant_anomaly(card_indices: np.ndarray, shared_trans_dts: np.ndarray,
                              overlay: dict, rng: np.random.Generator):
    """Merchant anomaly: purchases at high-risk MCCs unusual for the cardholder."""
    n_fraud = min(rng.integers(3, 8), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)

    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.MERCHANT_ANOMALY.value
    overlay["mcc"][chosen] = rng.choice(HIGH_RISK_MCC_CODES, size=n_fraud)
    overlay["mrch_nm"][chosen] = rng.choice(SUSPICIOUS_MERCHANT_NAMES, size=n_fraud)
    overlay["falcon_score"][chosen] = rng.integers(750, 999, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(650, 950, size=n_fraud)
    overlay["v24_hr_mrch_ctgy_trans_amt"][chosen] = np.round(rng.uniform(3000, 15000, size=n_fraud), 2)
    overlay["trans_amt"][chosen] = np.round(rng.lognormal(7.0, 0.5, size=n_fraud), 2)
    overlay["v24_hr_mrch_ctgy_trans_cnt"][chosen] = rng.integers(5, 15, size=n_fraud).astype(np.int32)


def _apply_amount_anomaly(card_indices: np.ndarray, shared_trans_dts: np.ndarray,
                            overlay: dict, rng: np.random.Generator):
    """Amount anomaly: unusual amounts — very high, round, or just-below-limit."""
    n_fraud = min(rng.integers(3, 8), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)

    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.AMOUNT_ANOMALY.value

    # Mix of 3 sub-patterns
    amounts = np.empty(n_fraud)
    for i in range(n_fraud):
        pattern = rng.integers(0, 3)
        if pattern == 0:  # Very high
            amounts[i] = round(rng.uniform(3000, 9999), 2)
        elif pattern == 1:  # Round numbers
            amounts[i] = rng.choice([500.0, 1000.0, 2000.0, 2500.0, 3000.0, 5000.0])
        else:  # Just below limit
            amounts[i] = rng.choice([499.99, 999.99, 2499.99, 4999.99, 9999.99])

    overlay["trans_amt"][chosen] = amounts
    overlay["falcon_score"][chosen] = rng.integers(800, 999, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(700, 980, size=n_fraud)
    overlay["sig_spend_ratio"][chosen] = np.round(rng.uniform(8.0, 25.0, size=n_fraud), 3)
    overlay["cash_vel"][chosen] = np.round(rng.uniform(1000, 8000, size=n_fraud), 2)


def _apply_odd_hour(card_indices: np.ndarray, shared_trans_dts: np.ndarray,
                      overlay: dict, rng: np.random.Generator):
    """Unusual time-of-day: transactions at 2-5 AM."""
    n_fraud = min(rng.integers(3, 8), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)

    # Shift timestamps to 2-5 AM
    for idx in chosen:
        ts = shared_trans_dts[idx].astype("datetime64[D]").astype(np.int64) * 86400 * 1_000_000
        hour_offset = rng.uniform(2.0, 5.0) * 3600 * 1_000_000
        jitter = rng.integers(0, 3600 * 1_000_000)
        shared_trans_dts[idx] = np.datetime64(int(ts + hour_offset + jitter), "us")

    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.ODD_HOUR.value
    overlay["entry_code"][chosen] = rng.choice(["09", "80", "81"], size=n_fraud)
    overlay["falcon_score"][chosen] = rng.integers(700, 999, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(600, 950, size=n_fraud)
    overlay["trans_amt"][chosen] = np.round(rng.lognormal(6.0, 1.0, size=n_fraud), 2)
    overlay["ecom_code"][chosen] = rng.choice(["01", "02", "03"], size=n_fraud)


def _apply_high_decline_ratio(card_indices: np.ndarray, shared_trans_dts: np.ndarray,
                                overlay: dict, rng: np.random.Generator):
    """High decline-to-approval ratio: N-1 declines then 1 approval."""
    n_fraud = min(rng.integers(4, 10), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)

    base_ts = shared_trans_dts[card_indices[0]].astype(np.int64)
    _cluster_timestamps(shared_trans_dts, chosen, base_ts, 90, rng)

    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.HIGH_DECLINE_RATIO.value

    # All declined except last one approved
    decisions = np.full(n_fraud, "D")
    decisions[-1] = "A"
    overlay["decision_code"][chosen] = decisions

    # CVV: "N" for declines, "M" for final approval
    cvv2 = np.full(n_fraud, "N")
    cvv2[-1] = "M"
    overlay["cvv2_code"][chosen] = cvv2
    cvv = np.full(n_fraud, "N")
    cvv[-1] = "M"
    overlay["cvv_code"][chosen] = cvv

    # Escalating falcon scores — start high and go higher
    base_score = rng.integers(700, 850)
    escalation = np.linspace(0, 200, n_fraud)
    scores = np.clip(base_score + escalation, 0, 999).astype(np.float64)
    overlay["falcon_score"][chosen] = scores
    overlay["vaa_score"][chosen] = rng.uniform(700, 980, size=n_fraud)

    # Declined amounts for sig_tran_aggr — much larger
    decline_amts = np.round(rng.lognormal(6, 1, size=n_fraud), 2)
    overlay["sig_decln_amt"][chosen] = np.where(decisions == "D", decline_amts, 0.0)
    overlay["sig_v6_hr_queued"][chosen] = rng.integers(5, 15, size=n_fraud).astype(np.int32)
    overlay["sig_v24_hr_queued"][chosen] = rng.integers(10, 25, size=n_fraud).astype(np.int32)


def _apply_cross_entity(card_indices_list: list[np.ndarray], shared_trans_dts: np.ndarray,
                          overlay: dict, rng: np.random.Generator):
    """Cross-entity linking: same wallet/token across multiple cards."""
    shared_wallet = f"WLT_FRAUD_{rng.integers(10000, 99999)}"
    shared_token = f"TR_FRAUD_{rng.integers(100000, 999999)}"

    for card_indices in card_indices_list:
        n_fraud = min(rng.integers(3, 8), len(card_indices))
        chosen = rng.choice(card_indices, size=n_fraud, replace=False)

        overlay["is_fraud"][chosen] = True
        overlay["scheme"][chosen] = FraudScheme.CROSS_ENTITY.value
        overlay["wallet_id"][chosen] = shared_wallet
        overlay["tkn_rqstr_id"][chosen] = shared_token
        overlay["falcon_score"][chosen] = rng.integers(750, 999, size=n_fraud).astype(np.float64)
        overlay["vaa_score"][chosen] = rng.uniform(650, 980, size=n_fraud)
        overlay["sig_tkn_dvc_crd_cnt"][chosen] = rng.integers(10, 30, size=n_fraud).astype(np.int32)
        overlay["sig_tot_tkn_dvc_cnt"][chosen] = rng.integers(20, 50, size=n_fraud).astype(np.int32)
        overlay["entry_code"][chosen] = rng.choice(["80", "81"], size=n_fraud)


def _apply_universal_fraud_signature(overlay: dict, rng: np.random.Generator):
    """Apply a common multi-dimensional outlier signature to ALL fraud transactions.

    This ensures that every fraud transaction (regardless of scheme) looks anomalous
    across several features simultaneously, making them detectable by Isolation Forest.
    Only sets values where the scheme-specific overlay hasn't already set a value.
    """
    fm = overlay["is_fraud"]
    n_fraud = fm.sum()
    if n_fraud == 0:
        return

    fraud_idx = np.where(fm)[0]

    # --- Risk scores: always elevated for fraud ---
    # Only override where scheme didn't already set (NaN = not set)
    vaa_unset = fm & np.isnan(overlay["vaa_score"])
    n_vaa = vaa_unset.sum()
    if n_vaa > 0:
        overlay["vaa_score"][vaa_unset] = rng.uniform(500, 950, size=n_vaa)

    falcon_unset = fm & np.isnan(overlay["falcon_score"])
    n_falcon = falcon_unset.sum()
    if n_falcon > 0:
        overlay["falcon_score"][falcon_unset] = rng.integers(500, 950, size=n_falcon).astype(np.float64)

    # --- CVV mismatch: 70% of fraud has CVV mismatch ---
    cvv2_unset = fm & (overlay["cvv2_code"] == "")
    n_cvv2 = cvv2_unset.sum()
    if n_cvv2 > 0:
        overlay["cvv2_code"][cvv2_unset] = np.where(
            rng.random(n_cvv2) < 0.70, "N", "M"
        )
    cvv_unset = fm & (overlay["cvv_code"] == "")
    n_cvv = cvv_unset.sum()
    if n_cvv > 0:
        overlay["cvv_code"][cvv_unset] = np.where(
            rng.random(n_cvv) < 0.70, "N", "M"
        )

    # --- Queue flag: 80% of fraud is queued ---
    q_unset = fm & (overlay["queue_flg"] == "")
    n_q = q_unset.sum()
    if n_q > 0:
        overlay["queue_flg"][q_unset] = np.where(
            rng.random(n_q) < 0.80, "Y", "N"
        )

    # --- E-commerce: 60% of fraud is e-commerce ---
    ecom_unset = fm & (overlay["ecom_code"] == "")
    n_ecom = ecom_unset.sum()
    if n_ecom > 0:
        overlay["ecom_code"][ecom_unset] = np.where(
            rng.random(n_ecom) < 0.60,
            rng.choice(["01", "02", "03"], size=n_ecom),
            ""
        )

    # --- Entry mode: e-commerce/token for fraud ---
    ent_unset = fm & (overlay["entry_code"] == "")
    n_ent = ent_unset.sum()
    if n_ent > 0:
        overlay["entry_code"][ent_unset] = rng.choice(
            ["09", "80", "81"], size=n_ent, p=[0.50, 0.25, 0.25]
        )

    # --- Travel distance: elevated for all fraud ---
    td_unset = fm & np.isnan(overlay["travel_dist"])
    n_td = td_unset.sum()
    if n_td > 0:
        overlay["travel_dist"][td_unset] = np.round(rng.uniform(200, 3000, size=n_td), 1)

    # --- Cash velocity: elevated for fraud ---
    cv_unset = fm & np.isnan(overlay["cash_vel"])
    n_cv = cv_unset.sum()
    if n_cv > 0:
        overlay["cash_vel"][cv_unset] = np.round(rng.uniform(500, 5000, size=n_cv), 2)

    # --- Transaction amount: elevated for fraud (where scheme didn't set) ---
    amt_unset = fm & np.isnan(overlay["trans_amt"])
    n_amt = amt_unset.sum()
    if n_amt > 0:
        overlay["trans_amt"][amt_unset] = np.round(rng.lognormal(6.0, 1.0, size=n_amt), 2)

    # --- Velocity: elevated for fraud (where scheme didn't set) ---
    v24_unset = fm & (overlay["v24_hr_trans_cnt"] < 0)
    n_v24 = v24_unset.sum()
    if n_v24 > 0:
        overlay["v24_hr_trans_cnt"][v24_unset] = rng.integers(8, 25, size=n_v24).astype(np.int32)

    vmcc_unset = fm & (overlay["v24_hr_mrch_ctgy_trans_cnt"] < 0)
    n_vmcc = vmcc_unset.sum()
    if n_vmcc > 0:
        overlay["v24_hr_mrch_ctgy_trans_cnt"][vmcc_unset] = rng.integers(4, 12, size=n_vmcc).astype(np.int32)

    vamt_unset = fm & np.isnan(overlay["v24_hr_mrch_ctgy_trans_amt"])
    n_vamt = vamt_unset.sum()
    if n_vamt > 0:
        overlay["v24_hr_mrch_ctgy_trans_amt"][vamt_unset] = np.round(
            rng.uniform(1000, 8000, size=n_vamt), 2
        )

    # --- Sig tran aggr: elevated queued counts and spend ratio ---
    sq6_unset = fm & (overlay["sig_v6_hr_queued"] < 0)
    n_sq6 = sq6_unset.sum()
    if n_sq6 > 0:
        overlay["sig_v6_hr_queued"][sq6_unset] = rng.integers(3, 12, size=n_sq6).astype(np.int32)

    sq24_unset = fm & (overlay["sig_v24_hr_queued"] < 0)
    n_sq24 = sq24_unset.sum()
    if n_sq24 > 0:
        overlay["sig_v24_hr_queued"][sq24_unset] = rng.integers(5, 20, size=n_sq24).astype(np.int32)

    sr_unset = fm & np.isnan(overlay["sig_spend_ratio"])
    n_sr = sr_unset.sum()
    if n_sr > 0:
        overlay["sig_spend_ratio"][sr_unset] = np.round(rng.uniform(4.0, 15.0, size=n_sr), 3)

    # --- Token/device counts: elevated for fraud ---
    tdc_unset = fm & (overlay["sig_tkn_dvc_crd_cnt"] < 0)
    n_tdc = tdc_unset.sum()
    if n_tdc > 0:
        overlay["sig_tkn_dvc_crd_cnt"][tdc_unset] = rng.integers(4, 15, size=n_tdc).astype(np.int32)

    ttdc_unset = fm & (overlay["sig_tot_tkn_dvc_cnt"] < 0)
    n_ttdc = ttdc_unset.sum()
    if n_ttdc > 0:
        overlay["sig_tot_tkn_dvc_cnt"][ttdc_unset] = rng.integers(8, 30, size=n_ttdc).astype(np.int32)

    # --- Declined amount: elevated for fraud ---
    da_unset = fm & np.isnan(overlay["sig_decln_amt"])
    n_da = da_unset.sum()
    if n_da > 0:
        overlay["sig_decln_amt"][da_unset] = np.round(rng.lognormal(5, 1, size=n_da), 2)


def generate_fraud_plan(
    shared_crd_nums: np.ndarray,
    shared_trans_dts: np.ndarray,
    card_pool: np.ndarray,
    rng: np.random.Generator,
    fraud_rate: float = 0.025,
) -> dict:
    """Generate a fraud overlay plan that assigns realistic fraud schemes to cards.

    Selects a fraction of unique cards as 'fraud cards', assigns each one or two
    fraud schemes, and generates per-transaction column overrides in an overlay dict.
    Mutates shared_trans_dts in-place for timestamp clustering schemes.

    Returns overlay dict with per-position override arrays.
    """
    n = len(shared_crd_nums)
    overlay = _make_empty_overlay(n)

    # Group transaction indices by card — O(n log n) via argsort
    unique_cards, inverse = np.unique(shared_crd_nums, return_inverse=True)
    sort_order = np.argsort(inverse, kind='mergesort')
    counts = np.bincount(inverse, minlength=len(unique_cards))
    offsets = np.zeros(len(unique_cards) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    card_to_indices = {}
    for i in range(len(unique_cards)):
        card_to_indices[unique_cards[i]] = sort_order[offsets[i]:offsets[i + 1]]
    del sort_order, counts, offsets

    # Select fraud cards
    n_fraud_cards = max(1, int(len(unique_cards) * fraud_rate))
    fraud_card_indices = rng.choice(len(unique_cards), size=n_fraud_cards, replace=False)
    fraud_card_names = unique_cards[fraud_card_indices]
    fraud_cards = set(fraud_card_names.tolist())

    # Assign schemes to fraud cards
    scheme_weights = np.array(FRAUD_SCHEME_WEIGHTS, dtype=float)
    scheme_weights /= scheme_weights.sum()

    # Reserve some cards for cross-entity linking (groups of 3-5)
    cross_entity_count = max(1, int(n_fraud_cards * 0.07))
    cross_entity_groups = []
    ce_cards_used = 0
    while ce_cards_used < cross_entity_count and ce_cards_used + 3 <= n_fraud_cards:
        group_size = min(rng.integers(3, 6), n_fraud_cards - ce_cards_used)
        group_cards = fraud_card_names[ce_cards_used:ce_cards_used + group_size]
        cross_entity_groups.append([card_to_indices[c] for c in group_cards])
        ce_cards_used += group_size

    # Remaining cards get individual schemes (exclude cross-entity index)
    remaining_cards = fraud_card_names[ce_cards_used:]

    # Non-cross-entity scheme weights (renormalize without cross_entity)
    individual_schemes = FRAUD_SCHEMES[:-1]  # exclude CROSS_ENTITY
    ind_weights = scheme_weights[:-1].copy()
    ind_weights /= ind_weights.sum()

    scheme_appliers = {
        FraudScheme.VELOCITY_SPIKE: _apply_velocity_spike,
        FraudScheme.CARD_TESTING: _apply_card_testing,
        FraudScheme.GEO_INCONSISTENCY: _apply_geo_inconsistency,
        FraudScheme.MERCHANT_ANOMALY: _apply_merchant_anomaly,
        FraudScheme.AMOUNT_ANOMALY: _apply_amount_anomaly,
        FraudScheme.ODD_HOUR: _apply_odd_hour,
        FraudScheme.HIGH_DECLINE_RATIO: _apply_high_decline_ratio,
    }

    scheme_counts = {s.value: 0 for s in FraudScheme}

    # Apply individual schemes
    for card in remaining_cards:
        indices = card_to_indices[card]
        if len(indices) < 3:
            continue
        scheme = rng.choice(individual_schemes, p=ind_weights)
        scheme_appliers[scheme](indices, shared_trans_dts, overlay, rng)
        scheme_counts[scheme.value] += 1

    # Apply cross-entity scheme
    for group in cross_entity_groups:
        _apply_cross_entity(group, shared_trans_dts, overlay, rng)
        scheme_counts[FraudScheme.CROSS_ENTITY.value] += 1

    # Apply universal fraud signature: every fraud txn gets elevated risk scores,
    # CVV mismatches, queue flags, travel distance, etc. — creating a strong
    # multi-dimensional outlier pattern for IF detection
    _apply_universal_fraud_signature(overlay, rng)

    fraud_count = overlay["is_fraud"].sum()
    print(f"  Fraud transactions: {fraud_count:,} ({100 * fraud_count / n:.2f}%)")
    print(f"  Fraud cards: {len(fraud_cards):,}")
    print(f"  Scheme distribution:")
    for scheme_name, count in scheme_counts.items():
        if count > 0:
            print(f"    {scheme_name}: {count} cards")

    overlay["fraud_cards"] = fraud_cards
    return overlay


def slice_fraud_overlay(overlay: dict, start: int, end: int) -> dict:
    """Slice all arrays in a fraud overlay to [start:end]."""
    sliced = {}
    for key, val in overlay.items():
        if isinstance(val, np.ndarray):
            sliced[key] = val[start:end]
        else:
            sliced[key] = val
    return sliced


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
    fraud_overlay: dict = None,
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

    # Transaction amounts: lognormal — legit transactions concentrated $5–$200
    trans_amts = np.clip(rng.lognormal(mean=3.5, sigma=0.8, size=n), 0.50, 2000.0)
    trans_amts = np.round(trans_amts, 2)

    # Risk scores: very right-skewed — legit transactions score low (95%+ below 150)
    vaa_scores = np.round(rng.beta(1.2, 20, size=n) * 999, 1)

    # Falcon fraud scores: very right-skewed — legit transactions score low (95%+ below 150)
    falcon_scores = (rng.beta(1.2, 20, size=n) * 999).astype(np.int32)

    # Trace numbers: unique alphanumeric (vectorized column concat)
    chars = np.array(list(string.ascii_uppercase + string.digits))
    trace_cols = chars[rng.integers(0, len(chars), size=(n, 12))]
    trace_nums = trace_cols[:, 0].copy()
    for j in range(1, 12):
        trace_nums = np.char.add(trace_nums, trace_cols[:, j])
    del trace_cols

    # Strategy IDs
    strategies = [f"S{i:03d}" for i in range(1, 21)]
    strat_weights = rng.dirichlet(np.ones(20))
    frd_strtgy = weighted_choice(rng, strategies, strat_weights.tolist(), n)

    # Transaction codes
    trans_codes = ["00", "01", "05", "10", "28", "51", "54", "76"]
    tc_weights = [0.40, 0.15, 0.10, 0.10, 0.05, 0.08, 0.07, 0.05]
    src_syst_codes = weighted_choice(rng, trans_codes, tc_weights, n)

    # Velocity counts — legit transactions have low velocity
    _24_hr_trans_cnt = rng.poisson(2, n).astype(np.int32)
    _24_hr_mrch_ctgy_trans_amt = np.round(np.clip(rng.lognormal(3.0, 0.6, n), 0, 2000), 2)
    _24_hr_mrch_ctgy_trans_cnt = rng.poisson(1, n).astype(np.int32)

    # Network IDs
    ntwrk_ids = weighted_choice(rng, DEBIT_NETWORKS, DEBIT_NETWORK_WEIGHTS, n)

    # Processor IDs
    proc_idx = rng.integers(0, len(processor_ids), n)
    proc_ids = processor_ids[proc_idx]

    # Travel distance: exponential, most near 0 — legit transactions are local
    travel_dist = np.round(np.clip(rng.exponential(10, n), 0, 200), 1)

    # Cash velocity: 85% zero — legit transactions rarely involve cash
    cash_vel = np.where(
        rng.random(n) < 0.85, 0.0,
        np.round(np.clip(rng.lognormal(3, 0.5, n), 0, 1000), 2),
    )

    # Code columns — legit transactions overwhelmingly pass CVV
    frd_non_mon = weighted_choice(rng, ["0", "1", "2", "3"], [0.90, 0.05, 0.03, 0.02], n)
    cvv2_codes = weighted_choice(rng, ["M", "N", "P", "S", "U", ""], [0.92, 0.02, 0.02, 0.02, 0.01, 0.01], n)
    cvv_codes = weighted_choice(rng, ["M", "N", "P", "U", ""], [0.93, 0.02, 0.02, 0.02, 0.01], n)

    # Age and diff columns — legit transactions skew toward mature accounts/cards
    crd_acct_age = np.clip(rng.integers(180, 7300, n), 90, 7300).astype(np.int32)
    plastic_diff = np.clip(rng.exponential(500, n), 30, 2500).astype(np.int32)
    mobile_diff = np.clip(rng.exponential(300, n), 30, 2500).astype(np.int32)

    # More code columns — legit: mostly in-person, chip/swipe, approved
    ecom_codes = weighted_choice(rng, ["01", "02", "03", "04", "05", ""], [0.05, 0.05, 0.03, 0.03, 0.04, 0.80], n)
    entry_codes = weighted_choice(rng, ["01", "02", "05", "07", "09", "80", "81", "90"],
                                  [0.05, 0.25, 0.30, 0.15, 0.02, 0.08, 0.08, 0.07], n)
    decision_codes = weighted_choice(rng, ["A", "D", "R"], [0.95, 0.03, 0.02], n)

    # Falcon client text fields
    falcon13_vals = [f"CD13_{i:02d}" for i in range(10)]
    falcon15_vals = [f"CD15_{i:02d}" for i in range(10)]
    falcon13 = rng.choice(falcon13_vals, n)
    falcon15 = rng.choice(falcon15_vals, n)

    # Merchant numbers
    mrch_idx = rng.integers(0, len(merchant_names), n)
    mrch_ints = rng.integers(1, 100000, n)
    mrch_nums = np.char.add("MID", np.char.zfill(mrch_ints.astype(str), 10))
    mrch_names = merchant_names[mrch_idx]

    # Wallet IDs (15% null) — use list to ensure proper string/null typing
    wlt_idx = rng.integers(0, len(wallet_ids), n)
    wlt_arr = wallet_ids[wlt_idx]
    wlt_mask = rng.random(n) < 0.15
    wlt = wlt_arr.tolist()
    for i in np.where(wlt_mask)[0]:
        wlt[i] = None
    del wlt_arr

    # MCC codes
    mcc = rng.choice(MCC_CODES, n)

    # Queue flag — legit transactions almost never queued
    queue_flg = weighted_choice(rng, ["Y", "N"], [0.01, 0.99], n)

    # Auth region
    auth_rgn = weighted_choice(rng, AUTH_REGIONS, AUTH_REGION_WEIGHTS, n)

    # 3DS protocol
    _3ds = weighted_choice(rng, ["1.0", "2.0", "2.1", "2.2", ""], [0.05, 0.10, 0.20, 0.50, 0.15], n)

    # Token requestor (40% null) — use list to ensure proper string/null typing
    tkn_idx = rng.integers(0, len(token_requestor_ids), n)
    tkn_arr = token_requestor_ids[tkn_idx]
    tkn_mask = rng.random(n) < 0.40
    tkn = tkn_arr.tolist()
    for i in np.where(tkn_mask)[0]:
        tkn[i] = None
    del tkn_arr

    # ---- Apply fraud overlay overrides ----
    if fraud_overlay is not None:
        fm = fraud_overlay["is_fraud"]
        if fm.any():
            # Amount overrides
            amt_mask = fm & ~np.isnan(fraud_overlay["trans_amt"])
            trans_amts[amt_mask] = fraud_overlay["trans_amt"][amt_mask]
            # Risk score overrides
            vaa_mask = fm & ~np.isnan(fraud_overlay["vaa_score"])
            vaa_scores[vaa_mask] = fraud_overlay["vaa_score"][vaa_mask]
            fscr_mask = fm & ~np.isnan(fraud_overlay["falcon_score"])
            falcon_scores[fscr_mask] = fraud_overlay["falcon_score"][fscr_mask].astype(np.int32)
            # Velocity overrides
            v24_mask = fm & (fraud_overlay["v24_hr_trans_cnt"] >= 0)
            _24_hr_trans_cnt[v24_mask] = fraud_overlay["v24_hr_trans_cnt"][v24_mask]
            vmcc_mask = fm & (fraud_overlay["v24_hr_mrch_ctgy_trans_cnt"] >= 0)
            _24_hr_mrch_ctgy_trans_cnt[vmcc_mask] = fraud_overlay["v24_hr_mrch_ctgy_trans_cnt"][vmcc_mask]
            vamt_mask = fm & ~np.isnan(fraud_overlay["v24_hr_mrch_ctgy_trans_amt"])
            _24_hr_mrch_ctgy_trans_amt[vamt_mask] = fraud_overlay["v24_hr_mrch_ctgy_trans_amt"][vamt_mask]
            # Travel distance
            td_mask = fm & ~np.isnan(fraud_overlay["travel_dist"])
            travel_dist[td_mask] = fraud_overlay["travel_dist"][td_mask]
            # Cash velocity
            cv_mask = fm & ~np.isnan(fraud_overlay["cash_vel"])
            cash_vel[cv_mask] = fraud_overlay["cash_vel"][cv_mask]
            # String column overrides
            rgn_mask = fm & (fraud_overlay["auth_rgn"] != "")
            auth_rgn[rgn_mask] = fraud_overlay["auth_rgn"][rgn_mask]
            ent_mask = fm & (fraud_overlay["entry_code"] != "")
            entry_codes[ent_mask] = fraud_overlay["entry_code"][ent_mask]
            dec_mask = fm & (fraud_overlay["decision_code"] != "")
            decision_codes[dec_mask] = fraud_overlay["decision_code"][dec_mask]
            mcc_mask = fm & (fraud_overlay["mcc"] != "")
            mcc[mcc_mask] = fraud_overlay["mcc"][mcc_mask]
            mrch_nm_mask = fm & (fraud_overlay["mrch_nm"] != "")
            mrch_names[mrch_nm_mask] = fraud_overlay["mrch_nm"][mrch_nm_mask]
            cvv2_mask = fm & (fraud_overlay["cvv2_code"] != "")
            cvv2_codes[cvv2_mask] = fraud_overlay["cvv2_code"][cvv2_mask]
            cvv_mask = fm & (fraud_overlay["cvv_code"] != "")
            cvv_codes[cvv_mask] = fraud_overlay["cvv_code"][cvv_mask]
            q_mask = fm & (fraud_overlay["queue_flg"] != "")
            queue_flg[q_mask] = fraud_overlay["queue_flg"][q_mask]
            ecom_mask = fm & (fraud_overlay["ecom_code"] != "")
            ecom_codes[ecom_mask] = fraud_overlay["ecom_code"][ecom_mask]
            # Wallet ID overrides (rebuild list for proper null handling)
            wlt_ov_mask = fm & (fraud_overlay["wallet_id"] != "")
            if wlt_ov_mask.any():
                for i in np.where(wlt_ov_mask)[0]:
                    wlt[i] = fraud_overlay["wallet_id"][i]
            # Token requestor overrides (rebuild list for proper null handling)
            tkn_ov_mask = fm & (fraud_overlay["tkn_rqstr_id"] != "")
            if tkn_ov_mask.any():
                for i in np.where(tkn_ov_mask)[0]:
                    tkn[i] = fraud_overlay["tkn_rqstr_id"][i]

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
    fraud_overlay: dict = None,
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

    # Queued transaction counts — legit: very few queued
    _6hr_cnt = rng.poisson(0.3, n).astype(np.int32)
    _24hr_cnt = rng.poisson(0.5, n).astype(np.int32)

    # Declined amount: 95% zero for legit
    decln_amt = np.where(
        rng.random(n) < 0.95, 0.0,
        np.round(np.clip(rng.lognormal(2, 0.5, n), 0, 500), 2),
    )

    # Spend ratio — legit: tightly around 1.0
    spend_ratio = np.round(np.clip(rng.normal(1.0, 0.15, n), 0.3, 2.0), 3)

    # Dispute counts: 99% zero for legit
    dispute_mask = rng.random(n) < 0.99
    disp_cnt = np.where(dispute_mask, 0, rng.poisson(1, n) + 1).astype(np.int32)
    disp_amt = np.where(dispute_mask, 0.0, np.round(np.clip(rng.lognormal(3, 0.5, n), 0, 2000), 2))

    # Fraud indicators — only set by overlay, no random baseline fraud
    apprd_frd = np.zeros(n, dtype=np.int32)
    dcln_frd = np.zeros(n, dtype=np.int32)
    drvd_frd = np.zeros(n, dtype=np.int32)

    # Token/device counts — legit: 1-2 devices
    tkn_dvc_cnt = (rng.poisson(1, n) + 1).astype(np.int32)
    tot_dvc_cnt = (rng.poisson(1.5, n) + 1).astype(np.int32)

    # Fraud report date: 99% null, rest YYYYMMDD within 30 days of trans_dt
    report_mask = rng.random(n) < 0.01
    offsets = rng.integers(1, 30, n)
    report_dt_arr = trans_dts.astype("datetime64[D]") + offsets.astype("timedelta64[D]")
    # Vectorized date-to-string via Polars (replaces n-length Python loop)
    _rpt_series = pl.Series("_rd", report_dt_arr).cast(pl.Date).dt.strftime("%Y%m%d")
    report_strs = _rpt_series.to_list()
    # Build list with None for non-report rows (iterate only ~1% non-null)
    report_dates = [None] * n
    for i in np.where(report_mask)[0]:
        report_dates[i] = report_strs[i]
    del _rpt_series

    # ---- Apply fraud overlay overrides ----
    if fraud_overlay is not None:
        fm = fraud_overlay["is_fraud"]
        if fm.any():
            # All fraud transactions get drvd_trans_frd_ind=1
            drvd_frd[fm] = 1
            # Decision-based fraud indicator split
            dec_ov = fraud_overlay["decision_code"]
            has_dec = fm & (dec_ov != "")
            apprd_frd[has_dec & (dec_ov == "A")] = 1
            dcln_frd[has_dec & (dec_ov == "D")] = 1
            # For fraud rows without explicit decision override, default to approved fraud
            no_dec = fm & (dec_ov == "")
            apprd_frd[no_dec] = 1

            # Queued count overrides
            q6_mask = fm & (fraud_overlay["sig_v6_hr_queued"] >= 0)
            _6hr_cnt[q6_mask] = fraud_overlay["sig_v6_hr_queued"][q6_mask]
            q24_mask = fm & (fraud_overlay["sig_v24_hr_queued"] >= 0)
            _24hr_cnt[q24_mask] = fraud_overlay["sig_v24_hr_queued"][q24_mask]

            # Declined amount override
            da_mask = fm & ~np.isnan(fraud_overlay["sig_decln_amt"])
            decln_amt[da_mask] = fraud_overlay["sig_decln_amt"][da_mask]

            # Spend ratio override
            sr_mask = fm & ~np.isnan(fraud_overlay["sig_spend_ratio"])
            spend_ratio[sr_mask] = fraud_overlay["sig_spend_ratio"][sr_mask]

            # Token/device count overrides
            tdc_mask = fm & (fraud_overlay["sig_tkn_dvc_crd_cnt"] >= 0)
            tkn_dvc_cnt[tdc_mask] = fraud_overlay["sig_tkn_dvc_crd_cnt"][tdc_mask]
            ttdc_mask = fm & (fraud_overlay["sig_tot_tkn_dvc_cnt"] >= 0)
            tot_dvc_cnt[ttdc_mask] = fraud_overlay["sig_tot_tkn_dvc_cnt"][ttdc_mask]

            # All fraud rows get a fraud report date
            for i in np.where(fm)[0]:
                report_dates[i] = report_strs[i]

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
    fraud_cards: set = None,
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

    # Legit: tighter weekly amounts and ratios close to 1.0
    wkly_amt = np.round(np.clip(rng.lognormal(5, 0.5, n), 10, 10000), 2)
    spend_ratio = np.round(np.clip(rng.normal(1.0, 0.15, n), 0.3, 2.0), 3)

    # Boost aggregation values dramatically for fraud cards
    if fraud_cards:
        fraud_mask = np.isin(crd_nums, list(fraud_cards))
        n_fraud = fraud_mask.sum()
        if n_fraud > 0:
            wkly_amt[fraud_mask] *= rng.uniform(5.0, 15.0, size=n_fraud)
            wkly_amt[fraud_mask] = np.round(np.clip(wkly_amt[fraud_mask], 0, 500000), 2)
            spend_ratio[fraud_mask] = np.round(rng.uniform(5.0, 20.0, size=n_fraud), 3)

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

    # Construct frd_ref_dt from components (vectorized via Polars string parsing)
    df = pl.DataFrame({
        "event_id": np.arange(1, n + 1, dtype=np.int64),
        "acct_id": acct_ids,
        "tran_code": tran_codes,
        "adt_yr": adt_yrs,
        "adt_mo": adt_mos,
        "adt_day": adt_days,
    }).with_columns(
        (pl.lit("20") + pl.col("adt_yr") + pl.lit("-")
         + pl.col("adt_mo") + pl.lit("-") + pl.col("adt_day"))
        .str.to_date("%Y-%m-%d", strict=False)
        .alias("frd_ref_dt")
    )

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
        features=config["features"],
        online_enabled=False,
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
                features=config["features"],
                online_enabled=False,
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
                        help=f"Comma-separated table names (default: all)")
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

    def _mem_mb():
        """Current RSS in MB."""
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) // 1024
        except Exception:
            return 0

    # Generate shared entity pools
    print(f"Generating shared entity pools... (RSS: {_mem_mb()} MB)")
    n_cards = max(50_000, trans_rows // 20)
    n_accts = max(50_000, trans_rows // 20)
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
