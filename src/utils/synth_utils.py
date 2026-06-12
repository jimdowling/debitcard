"""
Shared utilities for synthetic debit card fraud data generation and feature computation.

This module extracts reusable logic from generate_synth_data.py and
compute_derived_features.py so that the same code can be used for:
  - Batch data generation (generate_synth_data.py)
  - Feature engineering (compute_derived_features.py)
  - Inference / scoring in the Streamlit app (app.py)
"""

import datetime
import gc
import string
from enum import Enum

import numpy as np
import polars as pl


# ---------------------------------------------------------------------------
# Configuration / Constants
# ---------------------------------------------------------------------------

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
    "5944", "5094", "7995", "5045", "5065", "5946", "5964",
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

# Model feature lists (must match train.py)
DERIVED_FEATURES = [
    "risk_score_product", "curr_spend_ratio", "wkly_sig_trans_spnd_ratio",
    "high_risk_score_flag", "distinct_auth_regions_7d", "amt_to_cash_vel_ratio",
    "new_merchant_flag", "max_amt_ratio_24hr", "time_since_last_txn_minutes",
    "wkly_sig_trans_amt", "amt_to_24hr_mrch_ratio", "amt_stddev_24hr",
    "unique_merchants_24hr", "is_queued", "txn_count_1hr", "txn_count_6hr",
    "channel_switch_flag", "txn_hour_deviation", "trans_amt_log",
    "amt_zscore_vs_card", "cvv_mismatch", "declined_then_approved_flag",
    "devices_per_card_ratio", "queued_to_total_ratio", "is_night_txn",
    "is_ecommerce", "is_contactless_or_token", "acct_age_bucket",
    "plastic_age_bucket", "travel_distance_bucket", "is_domestic",
    "hour_of_day", "day_of_week", "amt_pctile_vs_mcc", "acct_age_x_amt",
    "plastic_age_x_travel", "risk_velocity_interaction",
]

TRANS_FEATURES = [
    "vaa_adv_auth_risk_scr",
    "trans_curr_frd_falcon_scr",
]

MODEL_FEATURES = DERIVED_FEATURES + TRANS_FEATURES

IMPUTE_FEATURES = [
    "amt_zscore_vs_card",
    "wkly_sig_trans_amt",
    "wkly_sig_trans_spnd_ratio",
]

TIME_CAP = 10080.0  # 7 days in minutes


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

    seconds = rng.uniform(start_ts, end_ts, size=n)

    dts = (seconds - start_ts) % 86400
    hours = dts / 3600
    accept_prob = np.where(
        (hours >= 10) & (hours <= 20), 0.9,
        np.where((hours >= 7) & (hours < 10), 0.5,
                 np.where((hours > 20) & (hours <= 23), 0.4, 0.1))
    )
    reject = rng.random(n) > accept_prob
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
    """Create an empty fraud overlay dict with arrays of length n.

    Two boolean masks govern behavior:
      is_fraud: drives the label (apprd_frd_ind / dcln_frd_ind in the sig FG).
      signal_mask: drives whether feature overrides are applied. By default
        signal_mask == is_fraud, but the noise-injection step rewrites it so
        some fraud rows are "stealth" (label only, no overrides) and some legit
        rows are "hard negatives" (overrides applied, label stays 0).
    """
    return {
        "is_fraud": np.zeros(n, dtype=bool),
        "signal_mask": np.zeros(n, dtype=bool),
        "scheme": np.full(n, "", dtype="U30"),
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
    jitter = np.arange(len(indices)) * 1_000
    new_ts = base_ts + offsets + jitter
    shared_trans_dts[indices] = new_ts.astype("datetime64[us]")


def _apply_velocity_spike(card_indices, shared_trans_dts, overlay, rng):
    n_fraud = min(rng.integers(6, 14), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)
    base_ts = shared_trans_dts[card_indices[0]].astype(np.int64)
    _cluster_timestamps(shared_trans_dts, chosen, base_ts, 60, rng)
    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.VELOCITY_SPIKE.value
    overlay["v24_hr_trans_cnt"][chosen] = rng.integers(8, 22, size=n_fraud).astype(np.int32)
    overlay["v24_hr_mrch_ctgy_trans_cnt"][chosen] = rng.integers(3, 10, size=n_fraud).astype(np.int32)
    overlay["falcon_score"][chosen] = rng.integers(400, 850, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(350, 800, size=n_fraud)
    # queue_flg left mostly unset so universal stealth applies probabilistically
    overlay["sig_v6_hr_queued"][chosen] = rng.integers(2, 10, size=n_fraud).astype(np.int32)
    overlay["sig_v24_hr_queued"][chosen] = rng.integers(5, 18, size=n_fraud).astype(np.int32)
    overlay["sig_spend_ratio"][chosen] = np.round(rng.uniform(2.0, 7.0, size=n_fraud), 3)


def _apply_card_testing(card_indices, shared_trans_dts, overlay, rng):
    n_fraud = min(rng.integers(3, 10), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)
    base_ts = shared_trans_dts[card_indices[0]].astype(np.int64)
    _cluster_timestamps(shared_trans_dts, chosen, base_ts, 240, rng)
    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.CARD_TESTING.value
    # Mix tiny test amounts with normal-looking small amounts (50/50)
    is_micro = rng.random(n_fraud) < 0.50
    test_amts = np.where(
        is_micro,
        np.round(rng.uniform(0.50, 5.00, size=n_fraud), 2),
        np.round(rng.lognormal(2.5, 0.6, size=n_fraud), 2),
    )
    overlay["trans_amt"][chosen] = test_amts
    overlay["mcc"][chosen] = rng.choice(["5999", "4829", "5732"], size=n_fraud)
    # entry_code partially set — only ~50% get the obvious "09" override
    ent_choice = rng.choice(["09", "05", "07", ""], size=n_fraud, p=[0.50, 0.20, 0.20, 0.10])
    overlay["entry_code"][chosen] = ent_choice
    overlay["v24_hr_trans_cnt"][chosen] = rng.integers(6, 18, size=n_fraud).astype(np.int32)
    overlay["falcon_score"][chosen] = rng.integers(350, 800, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(300, 750, size=n_fraud)
    # Less skew toward decline (was 85% decline → 60%)
    decisions = rng.choice(["A", "D"], size=n_fraud, p=[0.40, 0.60])
    overlay["decision_code"][chosen] = decisions
    overlay["sig_decln_amt"][chosen] = np.where(
        decisions == "D",
        np.round(rng.uniform(0.50, 5.00, size=n_fraud), 2),
        0.0,
    )
    overlay["v24_hr_mrch_ctgy_trans_cnt"][chosen] = rng.integers(4, 12, size=n_fraud).astype(np.int32)


def _apply_geo_inconsistency(card_indices, shared_trans_dts, overlay, rng):
    n_fraud = min(rng.integers(3, 8), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)
    base_ts = shared_trans_dts[card_indices[0]].astype(np.int64)
    _cluster_timestamps(shared_trans_dts, chosen, base_ts, 240, rng)
    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.GEO_INCONSISTENCY.value
    geo_set = GEO_SETS[rng.integers(0, len(GEO_SETS))]
    regions = [geo_set[i % len(geo_set)] for i in range(n_fraud)]
    overlay["auth_rgn"][chosen] = regions
    # Mix entry modes so token entry isn't a hard giveaway
    entry_modes = rng.choice(["09", "80", "81", "05", "07"], size=n_fraud, p=[0.30, 0.15, 0.15, 0.20, 0.20])
    overlay["entry_code"][chosen] = entry_modes
    # Travel distance: moderate elevation (legit can travel 200mi, so 500-2500 overlaps)
    overlay["travel_dist"][chosen] = np.round(rng.uniform(500, 2500, size=n_fraud), 1)
    overlay["falcon_score"][chosen] = rng.integers(400, 850, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(350, 800, size=n_fraud)
    overlay["trans_amt"][chosen] = np.round(rng.lognormal(5.0, 0.9, size=n_fraud), 2)


def _apply_merchant_anomaly(card_indices, shared_trans_dts, overlay, rng):
    n_fraud = min(rng.integers(2, 6), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)
    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.MERCHANT_ANOMALY.value
    # 60% high-risk MCC, 40% normal MCC (sophisticated fraud blends in)
    use_high_risk = rng.random(n_fraud) < 0.60
    overlay["mcc"][chosen] = np.where(
        use_high_risk,
        rng.choice(HIGH_RISK_MCC_CODES, size=n_fraud),
        rng.choice(MCC_CODES, size=n_fraud),
    )
    # Only set suspicious merchant name 50% of the time
    use_susp_name = rng.random(n_fraud) < 0.50
    merch_names_chosen = np.where(
        use_susp_name,
        rng.choice(SUSPICIOUS_MERCHANT_NAMES, size=n_fraud),
        "",
    )
    overlay["mrch_nm"][chosen] = merch_names_chosen
    overlay["falcon_score"][chosen] = rng.integers(400, 850, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(300, 800, size=n_fraud)
    overlay["v24_hr_mrch_ctgy_trans_amt"][chosen] = np.round(rng.uniform(500, 4000, size=n_fraud), 2)
    overlay["trans_amt"][chosen] = np.round(rng.lognormal(5.0, 0.8, size=n_fraud), 2)
    overlay["v24_hr_mrch_ctgy_trans_cnt"][chosen] = rng.integers(2, 7, size=n_fraud).astype(np.int32)


def _apply_amount_anomaly(card_indices, shared_trans_dts, overlay, rng):
    n_fraud = min(rng.integers(2, 6), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)
    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.AMOUNT_ANOMALY.value
    amounts = np.empty(n_fraud)
    for i in range(n_fraud):
        pattern = rng.integers(0, 3)
        if pattern == 0:
            amounts[i] = round(rng.uniform(600, 3500), 2)
        elif pattern == 1:
            amounts[i] = rng.choice([200.0, 300.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0])
        else:
            amounts[i] = rng.choice([199.99, 299.99, 499.99, 999.99, 1499.99, 1999.99])
    overlay["trans_amt"][chosen] = amounts
    overlay["falcon_score"][chosen] = rng.integers(400, 850, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(350, 800, size=n_fraud)
    overlay["sig_spend_ratio"][chosen] = np.round(rng.uniform(3.0, 9.0, size=n_fraud), 3)
    overlay["cash_vel"][chosen] = np.round(rng.uniform(300, 2500, size=n_fraud), 2)


def _apply_odd_hour(card_indices, shared_trans_dts, overlay, rng):
    n_fraud = min(rng.integers(2, 6), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)
    for idx in chosen:
        ts = shared_trans_dts[idx].astype("datetime64[D]").astype(np.int64) * 86400 * 1_000_000
        # Widen window: 1-6am instead of 2-5am
        hour_offset = rng.uniform(1.0, 6.0) * 3600 * 1_000_000
        jitter = rng.integers(0, 3600 * 1_000_000)
        shared_trans_dts[idx] = np.datetime64(int(ts + hour_offset + jitter), "us")
    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.ODD_HOUR.value
    overlay["entry_code"][chosen] = rng.choice(["09", "80", "81", "05", "07"], size=n_fraud, p=[0.30, 0.15, 0.15, 0.20, 0.20])
    overlay["falcon_score"][chosen] = rng.integers(350, 800, size=n_fraud).astype(np.float64)
    overlay["vaa_score"][chosen] = rng.uniform(300, 750, size=n_fraud)
    overlay["trans_amt"][chosen] = np.round(rng.lognormal(4.5, 1.0, size=n_fraud), 2)
    # Only 50% e-com (was 100%)
    ecom_choice = np.where(rng.random(n_fraud) < 0.50, rng.choice(["01", "02", "03"], size=n_fraud), "")
    overlay["ecom_code"][chosen] = ecom_choice


def _apply_high_decline_ratio(card_indices, shared_trans_dts, overlay, rng):
    n_fraud = min(rng.integers(3, 8), len(card_indices))
    chosen = rng.choice(card_indices, size=n_fraud, replace=False)
    base_ts = shared_trans_dts[card_indices[0]].astype(np.int64)
    _cluster_timestamps(shared_trans_dts, chosen, base_ts, 180, rng)
    overlay["is_fraud"][chosen] = True
    overlay["scheme"][chosen] = FraudScheme.HIGH_DECLINE_RATIO.value
    # Mix of decline/approve — 60% decline, last is approve (was 100% decline + 1 approve)
    decisions = np.where(rng.random(n_fraud) < 0.60, "D", "A")
    decisions[-1] = "A"
    overlay["decision_code"][chosen] = decisions
    # CVV mismatches only 60% of the time (was 100%)
    cvv2 = np.where(rng.random(n_fraud) < 0.60, "N", "M")
    cvv2[-1] = "M"
    overlay["cvv2_code"][chosen] = cvv2
    cvv = np.where(rng.random(n_fraud) < 0.60, "N", "M")
    cvv[-1] = "M"
    overlay["cvv_code"][chosen] = cvv
    base_score = rng.integers(350, 600)
    escalation = np.linspace(0, 150, n_fraud)
    scores = np.clip(base_score + escalation, 0, 999).astype(np.float64)
    overlay["falcon_score"][chosen] = scores
    overlay["vaa_score"][chosen] = rng.uniform(300, 750, size=n_fraud)
    decline_amts = np.round(rng.lognormal(4.5, 1, size=n_fraud), 2)
    overlay["sig_decln_amt"][chosen] = np.where(decisions == "D", decline_amts, 0.0)
    overlay["sig_v6_hr_queued"][chosen] = rng.integers(1, 7, size=n_fraud).astype(np.int32)
    overlay["sig_v24_hr_queued"][chosen] = rng.integers(3, 12, size=n_fraud).astype(np.int32)


def _apply_cross_entity(card_indices_list, shared_trans_dts, overlay, rng):
    shared_wallet = f"WLT_FRAUD_{rng.integers(10000, 99999)}"
    shared_token = f"TR_FRAUD_{rng.integers(100000, 999999)}"
    for card_indices in card_indices_list:
        n_fraud = min(rng.integers(2, 6), len(card_indices))
        chosen = rng.choice(card_indices, size=n_fraud, replace=False)
        overlay["is_fraud"][chosen] = True
        overlay["scheme"][chosen] = FraudScheme.CROSS_ENTITY.value
        # Only mark shared identifiers 60% of the time — sophisticated rings rotate IDs
        if rng.random() < 0.60:
            overlay["wallet_id"][chosen] = shared_wallet
        if rng.random() < 0.60:
            overlay["tkn_rqstr_id"][chosen] = shared_token
        overlay["falcon_score"][chosen] = rng.integers(400, 850, size=n_fraud).astype(np.float64)
        overlay["vaa_score"][chosen] = rng.uniform(350, 800, size=n_fraud)
        overlay["sig_tkn_dvc_crd_cnt"][chosen] = rng.integers(3, 10, size=n_fraud).astype(np.int32)
        overlay["sig_tot_tkn_dvc_cnt"][chosen] = rng.integers(6, 18, size=n_fraud).astype(np.int32)
        # Mix entry modes
        overlay["entry_code"][chosen] = rng.choice(["80", "81", "05", "07"], size=n_fraud, p=[0.30, 0.30, 0.20, 0.20])


def _apply_universal_fraud_signature(overlay: dict, rng: np.random.Generator):
    """Apply a SUBTLE multi-dimensional outlier signature to fraud transactions.

    Each feature override only fires with probability `p_apply` on a per-row basis,
    so each fraud row gets a random subset of override features rather than the
    full set. This produces realistic noise — sophisticated fraud rings vary their
    fingerprint, and many fraud transactions look near-normal on any single axis.
    The magnitudes are also closer to the legit distribution to reduce trivial
    separability.
    """
    # Universal signature operates on signal_mask, which excludes stealth fraud
    # (label-only rows) and includes hard negatives (legit rows with anomalous
    # features but no fraud label).
    fm = overlay["signal_mask"] if overlay["signal_mask"].any() else overlay["is_fraud"]
    n_fraud = fm.sum()
    if n_fraud == 0:
        return

    p_apply = 0.25  # only ~25% of signal rows get any given override (was ~40%)

    def _stealth_mask(base_mask: np.ndarray) -> np.ndarray:
        if not base_mask.any():
            return base_mask
        idx = np.where(base_mask)[0]
        keep = rng.random(len(idx)) < p_apply
        out = np.zeros_like(base_mask)
        out[idx[keep]] = True
        return out

    # Risk scores — narrower elevation, overlapping with legit upper tail
    vaa_unset = _stealth_mask(fm & np.isnan(overlay["vaa_score"]))
    n_vaa = vaa_unset.sum()
    if n_vaa > 0:
        overlay["vaa_score"][vaa_unset] = rng.uniform(250, 700, size=n_vaa)
    falcon_unset = _stealth_mask(fm & np.isnan(overlay["falcon_score"]))
    n_falcon = falcon_unset.sum()
    if n_falcon > 0:
        overlay["falcon_score"][falcon_unset] = rng.integers(250, 700, size=n_falcon).astype(np.float64)

    # CVV mismatch: 35% (was 70%)
    cvv2_unset = _stealth_mask(fm & (overlay["cvv2_code"] == ""))
    n_cvv2 = cvv2_unset.sum()
    if n_cvv2 > 0:
        overlay["cvv2_code"][cvv2_unset] = np.where(rng.random(n_cvv2) < 0.35, "N", "M")
    cvv_unset = _stealth_mask(fm & (overlay["cvv_code"] == ""))
    n_cvv = cvv_unset.sum()
    if n_cvv > 0:
        overlay["cvv_code"][cvv_unset] = np.where(rng.random(n_cvv) < 0.35, "N", "M")

    # Queue flag: 40% (was 80%)
    q_unset = _stealth_mask(fm & (overlay["queue_flg"] == ""))
    n_q = q_unset.sum()
    if n_q > 0:
        overlay["queue_flg"][q_unset] = np.where(rng.random(n_q) < 0.40, "Y", "N")

    # E-commerce: 30% (was 60%)
    ecom_unset = _stealth_mask(fm & (overlay["ecom_code"] == ""))
    n_ecom = ecom_unset.sum()
    if n_ecom > 0:
        overlay["ecom_code"][ecom_unset] = np.where(
            rng.random(n_ecom) < 0.30, rng.choice(["01", "02", "03"], size=n_ecom), ""
        )

    # Entry mode
    ent_unset = _stealth_mask(fm & (overlay["entry_code"] == ""))
    n_ent = ent_unset.sum()
    if n_ent > 0:
        overlay["entry_code"][ent_unset] = rng.choice(
            ["09", "80", "81", "05", "07"], size=n_ent, p=[0.30, 0.15, 0.15, 0.20, 0.20]
        )

    # Travel distance — much closer to legit range
    td_unset = _stealth_mask(fm & np.isnan(overlay["travel_dist"]))
    n_td = td_unset.sum()
    if n_td > 0:
        overlay["travel_dist"][td_unset] = np.round(rng.uniform(50, 800, size=n_td), 1)

    # Cash velocity — closer to legit
    cv_unset = _stealth_mask(fm & np.isnan(overlay["cash_vel"]))
    n_cv = cv_unset.sum()
    if n_cv > 0:
        overlay["cash_vel"][cv_unset] = np.round(rng.uniform(100, 1500, size=n_cv), 2)

    # Transaction amount — much smaller skew (legit median ~$33, fraud median ~$90)
    amt_unset = _stealth_mask(fm & np.isnan(overlay["trans_amt"]))
    n_amt = amt_unset.sum()
    if n_amt > 0:
        overlay["trans_amt"][amt_unset] = np.round(rng.lognormal(4.5, 1.0, size=n_amt), 2)

    # Velocity — much smaller
    v24_unset = _stealth_mask(fm & (overlay["v24_hr_trans_cnt"] < 0))
    n_v24 = v24_unset.sum()
    if n_v24 > 0:
        overlay["v24_hr_trans_cnt"][v24_unset] = rng.integers(3, 10, size=n_v24).astype(np.int32)
    vmcc_unset = _stealth_mask(fm & (overlay["v24_hr_mrch_ctgy_trans_cnt"] < 0))
    n_vmcc = vmcc_unset.sum()
    if n_vmcc > 0:
        overlay["v24_hr_mrch_ctgy_trans_cnt"][vmcc_unset] = rng.integers(2, 6, size=n_vmcc).astype(np.int32)
    vamt_unset = _stealth_mask(fm & np.isnan(overlay["v24_hr_mrch_ctgy_trans_amt"]))
    n_vamt = vamt_unset.sum()
    if n_vamt > 0:
        overlay["v24_hr_mrch_ctgy_trans_amt"][vamt_unset] = np.round(rng.uniform(300, 3000, size=n_vamt), 2)

    # Sig tran aggr — closer to legit
    sq6_unset = _stealth_mask(fm & (overlay["sig_v6_hr_queued"] < 0))
    n_sq6 = sq6_unset.sum()
    if n_sq6 > 0:
        overlay["sig_v6_hr_queued"][sq6_unset] = rng.integers(1, 5, size=n_sq6).astype(np.int32)
    sq24_unset = _stealth_mask(fm & (overlay["sig_v24_hr_queued"] < 0))
    n_sq24 = sq24_unset.sum()
    if n_sq24 > 0:
        overlay["sig_v24_hr_queued"][sq24_unset] = rng.integers(2, 8, size=n_sq24).astype(np.int32)
    sr_unset = _stealth_mask(fm & np.isnan(overlay["sig_spend_ratio"]))
    n_sr = sr_unset.sum()
    if n_sr > 0:
        overlay["sig_spend_ratio"][sr_unset] = np.round(rng.uniform(1.5, 5.0, size=n_sr), 3)

    # Token/device counts — closer to legit
    tdc_unset = _stealth_mask(fm & (overlay["sig_tkn_dvc_crd_cnt"] < 0))
    n_tdc = tdc_unset.sum()
    if n_tdc > 0:
        overlay["sig_tkn_dvc_crd_cnt"][tdc_unset] = rng.integers(2, 7, size=n_tdc).astype(np.int32)
    ttdc_unset = _stealth_mask(fm & (overlay["sig_tot_tkn_dvc_cnt"] < 0))
    n_ttdc = ttdc_unset.sum()
    if n_ttdc > 0:
        overlay["sig_tot_tkn_dvc_cnt"][ttdc_unset] = rng.integers(3, 10, size=n_ttdc).astype(np.int32)

    # Declined amount
    da_unset = _stealth_mask(fm & np.isnan(overlay["sig_decln_amt"]))
    n_da = da_unset.sum()
    if n_da > 0:
        overlay["sig_decln_amt"][da_unset] = np.round(rng.lognormal(4, 1, size=n_da), 2)


def generate_fraud_plan(
    shared_crd_nums: np.ndarray,
    shared_trans_dts: np.ndarray,
    card_pool: np.ndarray,
    rng: np.random.Generator,
    fraud_rate: float = 0.025,
    signal_dropout: float = 0.35,
    hard_negative_rate: float = 0.012,
) -> dict:
    """Generate fraud overlay plan with label noise.

    Args:
        signal_dropout: Fraction of fraud rows that get NO scheme overlay applied
            (only universal signature attempts, which themselves are stealth). These
            fraud rows look like legit on most features — sophisticated fraud.
        hard_negative_rate: Fraction of legit rows that get a fraud-like overlay
            applied without setting is_fraud=True. These look anomalous but are not
            labeled fraud — confounders that should depress precision.
    """
    """Generate a fraud overlay plan that assigns realistic fraud schemes to cards."""
    n = len(shared_crd_nums)
    overlay = _make_empty_overlay(n)

    unique_cards, inverse = np.unique(shared_crd_nums, return_inverse=True)
    sort_order = np.argsort(inverse, kind='mergesort')
    counts = np.bincount(inverse, minlength=len(unique_cards))
    offsets = np.zeros(len(unique_cards) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    card_to_indices = {}
    for i in range(len(unique_cards)):
        card_to_indices[unique_cards[i]] = sort_order[offsets[i]:offsets[i + 1]]
    del sort_order, counts, offsets

    n_fraud_cards = max(1, int(len(unique_cards) * fraud_rate))
    fraud_card_indices = rng.choice(len(unique_cards), size=n_fraud_cards, replace=False)
    fraud_card_names = unique_cards[fraud_card_indices]
    fraud_cards = set(fraud_card_names.tolist())

    scheme_weights = np.array(FRAUD_SCHEME_WEIGHTS, dtype=float)
    scheme_weights /= scheme_weights.sum()

    cross_entity_count = max(1, int(n_fraud_cards * 0.07))
    cross_entity_groups = []
    ce_cards_used = 0
    while ce_cards_used < cross_entity_count and ce_cards_used + 3 <= n_fraud_cards:
        group_size = min(rng.integers(3, 6), n_fraud_cards - ce_cards_used)
        group_cards = fraud_card_names[ce_cards_used:ce_cards_used + group_size]
        cross_entity_groups.append([card_to_indices[c] for c in group_cards])
        ce_cards_used += group_size

    remaining_cards = fraud_card_names[ce_cards_used:]

    individual_schemes = FRAUD_SCHEMES[:-1]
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

    for card in remaining_cards:
        indices = card_to_indices[card]
        if len(indices) < 3:
            continue
        scheme = rng.choice(individual_schemes, p=ind_weights)
        scheme_appliers[scheme](indices, shared_trans_dts, overlay, rng)
        scheme_counts[scheme.value] += 1

    for group in cross_entity_groups:
        _apply_cross_entity(group, shared_trans_dts, overlay, rng)
        scheme_counts[FraudScheme.CROSS_ENTITY.value] += 1

    # --- Signal dropout: some fraud rows lose all per-scheme overrides ---
    fraud_idx = np.where(overlay["is_fraud"])[0]
    n_drop = int(len(fraud_idx) * signal_dropout)
    if n_drop > 0:
        drop_idx = rng.choice(fraud_idx, size=n_drop, replace=False)
        _clear_overlay_at_indices(overlay, drop_idx)
        n_stealth = n_drop
    else:
        n_stealth = 0

    # --- Hard negatives: pick legit rows that will receive a fraud-like overlay ---
    legit_idx = np.where(~overlay["is_fraud"])[0]
    n_hard_neg = int(len(legit_idx) * hard_negative_rate)
    if n_hard_neg > 0:
        hard_neg_idx = rng.choice(legit_idx, size=n_hard_neg, replace=False)
        # Mark them as signal so universal signature applies, but is_fraud stays False
    else:
        hard_neg_idx = np.array([], dtype=np.int64)

    # signal_mask = (fraud with intact signal) | hard_negative
    overlay["signal_mask"][:] = overlay["is_fraud"]
    if n_stealth > 0:
        overlay["signal_mask"][drop_idx] = False
    overlay["signal_mask"][hard_neg_idx] = True

    _apply_universal_fraud_signature(overlay, rng)

    fraud_count = overlay["is_fraud"].sum()
    signal_count = overlay["signal_mask"].sum()
    print(f"  Fraud transactions: {fraud_count:,} ({100 * fraud_count / n:.2f}%)")
    print(f"  Stealth fraud (no overrides): {n_stealth:,}")
    print(f"  Hard negatives (legit w/ fraud-like features): {n_hard_neg:,}")
    print(f"  Signal-active rows: {signal_count:,}")
    print(f"  Fraud cards: {len(fraud_cards):,}")
    print(f"  Scheme distribution:")
    for scheme_name, count in scheme_counts.items():
        if count > 0:
            print(f"    {scheme_name}: {count} cards")

    overlay["fraud_cards"] = fraud_cards
    return overlay


_OVERLAY_FLOAT_KEYS = (
    "trans_amt", "vaa_score", "falcon_score", "v24_hr_mrch_ctgy_trans_amt",
    "travel_dist", "cash_vel", "sig_decln_amt", "sig_spend_ratio",
)
_OVERLAY_INT_KEYS = (
    "v24_hr_trans_cnt", "v24_hr_mrch_ctgy_trans_cnt",
    "sig_v6_hr_queued", "sig_v24_hr_queued",
    "sig_tkn_dvc_crd_cnt", "sig_tot_tkn_dvc_cnt",
)
_OVERLAY_STR_KEYS = (
    "auth_rgn", "entry_code", "decision_code", "mcc", "mrch_nm",
    "cvv2_code", "cvv_code", "queue_flg", "ecom_code",
    "wallet_id", "tkn_rqstr_id",
)


def _clear_overlay_at_indices(overlay: dict, idx: np.ndarray):
    """Reset all per-feature overlay slots at the given indices to their unset defaults."""
    for k in _OVERLAY_FLOAT_KEYS:
        overlay[k][idx] = np.nan
    for k in _OVERLAY_INT_KEYS:
        overlay[k][idx] = -1
    for k in _OVERLAY_STR_KEYS:
        overlay[k][idx] = ""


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
    if shared_crd_nums is not None:
        crd_nums = shared_crd_nums
    else:
        card_indices = power_law_indices(rng, len(card_pool), n)
        crd_nums = card_pool[card_indices]
    if shared_trans_dts is not None:
        trans_dts = shared_trans_dts
    else:
        trans_dts = random_timestamps(rng, n)

    # Legit amounts: heavier tail so big-ticket purchases aren't auto-suspect
    trans_amts = np.clip(rng.lognormal(mean=3.5, sigma=1.1, size=n), 0.50, 3000.0)
    trans_amts = np.round(trans_amts, 2)
    # Legit risk scores: mixture (95% low, 5% mid-range) so high scores aren't a clean fraud tell
    vaa_low = rng.beta(1.5, 12, size=n) * 999
    vaa_high = rng.uniform(150, 600, size=n)
    vaa_is_high = rng.random(n) < 0.05
    vaa_scores = np.round(np.where(vaa_is_high, vaa_high, vaa_low), 1)
    falcon_low = rng.beta(1.5, 12, size=n) * 999
    falcon_high = rng.uniform(150, 600, size=n)
    falcon_is_high = rng.random(n) < 0.05
    falcon_scores = np.where(falcon_is_high, falcon_high, falcon_low).astype(np.int32)

    chars = np.array(list(string.ascii_uppercase + string.digits))
    trace_cols = chars[rng.integers(0, len(chars), size=(n, 12))]
    trace_nums = trace_cols[:, 0].copy()
    for j in range(1, 12):
        trace_nums = np.char.add(trace_nums, trace_cols[:, j])
    del trace_cols

    strategies = [f"S{i:03d}" for i in range(1, 21)]
    strat_weights = rng.dirichlet(np.ones(20))
    frd_strtgy = weighted_choice(rng, strategies, strat_weights.tolist(), n)

    trans_codes = ["00", "01", "05", "10", "28", "51", "54", "76"]
    tc_weights = [0.40, 0.15, 0.10, 0.10, 0.05, 0.08, 0.07, 0.05]
    src_syst_codes = weighted_choice(rng, trans_codes, tc_weights, n)

    # Legit velocity: mixture — most are quiet, 5% are heavy shoppers (8-25 txns/24h)
    base_v24 = rng.poisson(2, n).astype(np.int32)
    heavy_v24 = rng.integers(8, 25, n).astype(np.int32)
    is_heavy = rng.random(n) < 0.05
    _24_hr_trans_cnt = np.where(is_heavy, heavy_v24, base_v24).astype(np.int32)
    _24_hr_mrch_ctgy_trans_amt = np.round(np.clip(rng.lognormal(3.0, 0.9, n), 0, 4000), 2)
    base_vmcc = rng.poisson(1, n).astype(np.int32)
    heavy_vmcc = rng.integers(3, 10, n).astype(np.int32)
    _24_hr_mrch_ctgy_trans_cnt = np.where(is_heavy, heavy_vmcc, base_vmcc).astype(np.int32)

    ntwrk_ids = weighted_choice(rng, DEBIT_NETWORKS, DEBIT_NETWORK_WEIGHTS, n)
    proc_idx = rng.integers(0, len(processor_ids), n)
    proc_ids = processor_ids[proc_idx]
    # Legit travel: 95% local (<200mi), 4% regional (200-800mi), 1% travelers (800-2500mi)
    travel_base = np.clip(rng.exponential(15, n), 0, 200)
    travel_regional = rng.uniform(200, 800, n)
    travel_far = rng.uniform(800, 2500, n)
    travel_cat = rng.random(n)
    travel_dist = np.round(
        np.where(travel_cat < 0.01, travel_far,
                 np.where(travel_cat < 0.05, travel_regional, travel_base)),
        1,
    )
    # Legit cash velocity: 75% zero, 23% small, 2% larger (ATM use varies a lot)
    cv_cat = rng.random(n)
    cv_small = np.round(np.clip(rng.lognormal(3, 0.6, n), 0, 1000), 2)
    cv_large = np.round(np.clip(rng.lognormal(5, 0.7, n), 0, 3000), 2)
    cash_vel = np.where(cv_cat < 0.75, 0.0, np.where(cv_cat < 0.98, cv_small, cv_large))
    frd_non_mon = weighted_choice(rng, ["0", "1", "2", "3"], [0.90, 0.05, 0.03, 0.02], n)
    # Legit CVV: slight increase in mismatch rate so it isn't a perfect fraud tell
    cvv2_codes = weighted_choice(rng, ["M", "N", "P", "S", "U", ""], [0.88, 0.04, 0.03, 0.02, 0.02, 0.01], n)
    cvv_codes = weighted_choice(rng, ["M", "N", "P", "U", ""], [0.89, 0.04, 0.03, 0.02, 0.02], n)
    crd_acct_age = np.clip(rng.integers(180, 7300, n), 90, 7300).astype(np.int32)
    plastic_diff = np.clip(rng.exponential(500, n), 30, 2500).astype(np.int32)
    mobile_diff = np.clip(rng.exponential(300, n), 30, 2500).astype(np.int32)
    ecom_codes = weighted_choice(rng, ["01", "02", "03", "04", "05", ""], [0.05, 0.05, 0.03, 0.03, 0.04, 0.80], n)
    entry_codes = weighted_choice(rng, ["01", "02", "05", "07", "09", "80", "81", "90"],
                                  [0.05, 0.25, 0.30, 0.15, 0.02, 0.08, 0.08, 0.07], n)
    decision_codes = weighted_choice(rng, ["A", "D", "R"], [0.95, 0.03, 0.02], n)

    falcon13_vals = [f"CD13_{i:02d}" for i in range(10)]
    falcon15_vals = [f"CD15_{i:02d}" for i in range(10)]
    falcon13 = rng.choice(falcon13_vals, n)
    falcon15 = rng.choice(falcon15_vals, n)

    mrch_idx = rng.integers(0, len(merchant_names), n)
    mrch_ints = rng.integers(1, 100000, n)
    mrch_nums = np.char.add("MID", np.char.zfill(mrch_ints.astype(str), 10))
    mrch_names = merchant_names[mrch_idx]

    wlt_idx = rng.integers(0, len(wallet_ids), n)
    wlt_arr = wallet_ids[wlt_idx]
    wlt_mask = rng.random(n) < 0.15
    wlt = wlt_arr.tolist()
    for i in np.where(wlt_mask)[0]:
        wlt[i] = None
    del wlt_arr

    mcc = rng.choice(MCC_CODES, n)
    # Legit queue flag: 4% Y (up from 1%) so it isn't a perfect signal
    queue_flg = weighted_choice(rng, ["Y", "N"], [0.04, 0.96], n)
    auth_rgn = weighted_choice(rng, AUTH_REGIONS, AUTH_REGION_WEIGHTS, n)
    _3ds = weighted_choice(rng, ["1.0", "2.0", "2.1", "2.2", ""], [0.05, 0.10, 0.20, 0.50, 0.15], n)

    tkn_idx = rng.integers(0, len(token_requestor_ids), n)
    tkn_arr = token_requestor_ids[tkn_idx]
    tkn_mask = rng.random(n) < 0.40
    tkn = tkn_arr.tolist()
    for i in np.where(tkn_mask)[0]:
        tkn[i] = None
    del tkn_arr

    # Apply fraud overlay overrides — use signal_mask (not is_fraud) so that:
    #   - stealth-fraud rows (is_fraud=True, signal_mask=False) get NO overrides
    #   - hard-negative rows (is_fraud=False, signal_mask=True) DO get overrides
    if fraud_overlay is not None:
        sm = fraud_overlay.get("signal_mask")
        if sm is None or not sm.any():
            sm = fraud_overlay["is_fraud"]
        fm = sm
        if fm.any():
            amt_mask = fm & ~np.isnan(fraud_overlay["trans_amt"])
            trans_amts[amt_mask] = fraud_overlay["trans_amt"][amt_mask]
            vaa_mask = fm & ~np.isnan(fraud_overlay["vaa_score"])
            vaa_scores[vaa_mask] = fraud_overlay["vaa_score"][vaa_mask]
            fscr_mask = fm & ~np.isnan(fraud_overlay["falcon_score"])
            falcon_scores[fscr_mask] = fraud_overlay["falcon_score"][fscr_mask].astype(np.int32)
            v24_mask = fm & (fraud_overlay["v24_hr_trans_cnt"] >= 0)
            _24_hr_trans_cnt[v24_mask] = fraud_overlay["v24_hr_trans_cnt"][v24_mask]
            vmcc_mask = fm & (fraud_overlay["v24_hr_mrch_ctgy_trans_cnt"] >= 0)
            _24_hr_mrch_ctgy_trans_cnt[vmcc_mask] = fraud_overlay["v24_hr_mrch_ctgy_trans_cnt"][vmcc_mask]
            vamt_mask = fm & ~np.isnan(fraud_overlay["v24_hr_mrch_ctgy_trans_amt"])
            _24_hr_mrch_ctgy_trans_amt[vamt_mask] = fraud_overlay["v24_hr_mrch_ctgy_trans_amt"][vamt_mask]
            td_mask = fm & ~np.isnan(fraud_overlay["travel_dist"])
            travel_dist[td_mask] = fraud_overlay["travel_dist"][td_mask]
            cv_mask = fm & ~np.isnan(fraud_overlay["cash_vel"])
            cash_vel[cv_mask] = fraud_overlay["cash_vel"][cv_mask]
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
            wlt_ov_mask = fm & (fraud_overlay["wallet_id"] != "")
            if wlt_ov_mask.any():
                for i in np.where(wlt_ov_mask)[0]:
                    wlt[i] = fraud_overlay["wallet_id"][i]
            tkn_ov_mask = fm & (fraud_overlay["tkn_rqstr_id"] != "")
            if tkn_ov_mask.any():
                for i in np.where(tkn_ov_mask)[0]:
                    tkn[i] = fraud_overlay["tkn_rqstr_id"][i]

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
    if shared_crd_nums is not None:
        crd_nums = shared_crd_nums
    else:
        card_indices = power_law_indices(rng, len(card_pool), n)
        crd_nums = card_pool[card_indices]
    if shared_trans_dts is not None:
        trans_dts = shared_trans_dts
    else:
        trans_dts = random_timestamps(rng, n)

    # Sig aggr legit baselines: widen so some legit rows look fraud-ish
    base_6hr = rng.poisson(0.3, n).astype(np.int32)
    heavy_sig = rng.random(n) < 0.04  # 4% legit have elevated sig counts
    heavy_6hr = rng.integers(2, 8, n).astype(np.int32)
    _6hr_cnt = np.where(heavy_sig, heavy_6hr, base_6hr).astype(np.int32)
    base_24hr = rng.poisson(0.5, n).astype(np.int32)
    heavy_24hr = rng.integers(3, 12, n).astype(np.int32)
    _24hr_cnt = np.where(heavy_sig, heavy_24hr, base_24hr).astype(np.int32)
    # Decline amounts: 90% zero (was 95%), wider tail
    decln_amt = np.where(rng.random(n) < 0.90, 0.0, np.round(np.clip(rng.lognormal(2.5, 0.8, n), 0, 1500), 2))
    # Spend ratio: heavier tail — some legit are big spenders this week
    base_ratio = rng.normal(1.0, 0.25, n)
    big_spender = rng.random(n) < 0.04
    big_ratio = rng.uniform(2.0, 5.0, n)
    spend_ratio = np.round(np.clip(np.where(big_spender, big_ratio, base_ratio), 0.2, 6.0), 3)
    dispute_mask = rng.random(n) < 0.99
    disp_cnt = np.where(dispute_mask, 0, rng.poisson(1, n) + 1).astype(np.int32)
    disp_amt = np.where(dispute_mask, 0.0, np.round(np.clip(rng.lognormal(3, 0.5, n), 0, 2000), 2))
    apprd_frd = np.zeros(n, dtype=np.int32)
    dcln_frd = np.zeros(n, dtype=np.int32)
    drvd_frd = np.zeros(n, dtype=np.int32)
    # Token/device counts: 4% legit are multi-device users (frequent travelers)
    base_tkn = (rng.poisson(1, n) + 1).astype(np.int32)
    heavy_tkn = rng.integers(3, 10, n).astype(np.int32)
    tkn_dvc_cnt = np.where(heavy_sig, heavy_tkn, base_tkn).astype(np.int32)
    base_tot = (rng.poisson(1.5, n) + 1).astype(np.int32)
    heavy_tot = rng.integers(5, 18, n).astype(np.int32)
    tot_dvc_cnt = np.where(heavy_sig, heavy_tot, base_tot).astype(np.int32)

    report_mask = rng.random(n) < 0.01
    offsets = rng.integers(1, 30, n)
    report_dt_arr = trans_dts.astype("datetime64[D]") + offsets.astype("timedelta64[D]")
    _rpt_series = pl.Series("_rd", report_dt_arr).cast(pl.Date).dt.strftime("%Y%m%d")
    report_strs = _rpt_series.to_list()
    report_dates = [None] * n
    for i in np.where(report_mask)[0]:
        report_dates[i] = report_strs[i]
    del _rpt_series

    if fraud_overlay is not None:
        # is_fraud drives label fields; signal_mask drives feature overrides
        is_fraud_mask = fraud_overlay["is_fraud"]
        sm = fraud_overlay.get("signal_mask")
        if sm is None or not sm.any():
            sm = is_fraud_mask
        if is_fraud_mask.any():
            drvd_frd[is_fraud_mask] = 1
            dec_ov = fraud_overlay["decision_code"]
            has_dec = is_fraud_mask & (dec_ov != "")
            apprd_frd[has_dec & (dec_ov == "A")] = 1
            dcln_frd[has_dec & (dec_ov == "D")] = 1
            no_dec = is_fraud_mask & (dec_ov == "")
            apprd_frd[no_dec] = 1
        fm = sm
        if fm.any():
            q6_mask = fm & (fraud_overlay["sig_v6_hr_queued"] >= 0)
            _6hr_cnt[q6_mask] = fraud_overlay["sig_v6_hr_queued"][q6_mask]
            q24_mask = fm & (fraud_overlay["sig_v24_hr_queued"] >= 0)
            _24hr_cnt[q24_mask] = fraud_overlay["sig_v24_hr_queued"][q24_mask]
            da_mask = fm & ~np.isnan(fraud_overlay["sig_decln_amt"])
            decln_amt[da_mask] = fraud_overlay["sig_decln_amt"][da_mask]
            sr_mask = fm & ~np.isnan(fraud_overlay["sig_spend_ratio"])
            spend_ratio[sr_mask] = fraud_overlay["sig_spend_ratio"][sr_mask]
            tdc_mask = fm & (fraud_overlay["sig_tkn_dvc_crd_cnt"] >= 0)
            tkn_dvc_cnt[tdc_mask] = fraud_overlay["sig_tkn_dvc_crd_cnt"][tdc_mask]
            ttdc_mask = fm & (fraud_overlay["sig_tot_tkn_dvc_cnt"] >= 0)
            tot_dvc_cnt[ttdc_mask] = fraud_overlay["sig_tot_tkn_dvc_cnt"][ttdc_mask]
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
    if transaction_cards is not None:
        card_indices = rng.integers(0, len(transaction_cards), n)
        crd_nums = transaction_cards[card_indices]
    else:
        subset_size = min(len(card_pool), n // 5 + 1)
        card_subset = card_pool[:subset_size]
        card_indices = rng.integers(0, subset_size, n)
        crd_nums = card_subset[card_indices]

    base_date = np.datetime64("2026-03-31")
    day_offsets = rng.integers(0, 365, n)
    aggr_dates = base_date - day_offsets.astype("timedelta64[D]")
    wkly_amt = np.round(np.clip(rng.lognormal(5, 0.5, n), 10, 10000), 2)
    spend_ratio = np.round(np.clip(rng.normal(1.0, 0.15, n), 0.3, 2.0), 3)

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
    df = df.unique(subset=["crd_num", "aggr_dt"], keep="first")
    return df


def generate_acct_ttl_tax_cert(
    n: int,
    acct_pool: np.ndarray,
    rng: np.random.Generator,
) -> pl.DataFrame:
    """Generate acct_ttl_tax_cert table (account reference data)."""
    acct_ids = acct_pool[:n]
    close_mask = rng.random(n) < 0.85
    days_back = rng.integers(1, 730, n)
    base = np.datetime64("2026-03-31")
    close_dt_arr = base - days_back.astype("timedelta64[D]")
    close_dates = np.where(
        close_mask, "0",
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
    acct_subset_size = min(len(acct_pool), 30_000)
    acct_indices = power_law_indices(rng, acct_subset_size, n, alpha=1.2)
    acct_ids = acct_pool[acct_indices]

    tran_codes = weighted_choice(
        rng,
        ["037", "056", "064", "699", "100", "200", "300"],
        [0.15, 0.15, 0.10, 0.10, 0.20, 0.15, 0.15],
        n,
    )

    year_weights = [0.15, 0.35, 0.50]
    adt_yrs = weighted_choice(rng, ["24", "25", "26"], year_weights, n)
    adt_mos = np.array([f"{m:02d}" for m in rng.integers(1, 13, n)])
    adt_days = np.array([f"{d:02d}" for d in rng.integers(1, 29, n)])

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
# Feature computation (extracted from compute_derived_features.py)
# ---------------------------------------------------------------------------

def compute_account_risk_profile(debit_df: pl.DataFrame) -> pl.DataFrame:
    """Compute per-account risk features from non-monetary debit events."""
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
    return profile


def compute_fraud_derived_features(
    trans_df: pl.DataFrame,
    sig_df: pl.DataFrame,
    dly_df: pl.DataFrame,
    acct_df: pl.DataFrame,
    acct_risk_df: pl.DataFrame,
) -> pl.DataFrame:
    """Compute per-transaction derived + engineered features (43 columns)."""
    trans = trans_df.sort("crd_num", "trans_dt")

    # --- Rolling window features ---
    rolling_base = trans.select([
        "crd_num", "trans_dt", "trans_id", "trans_amt", "trans_mrch_nm", "auth_rgn_id"
    ])

    r = rolling_base.rolling(index_column="trans_dt", period="1h", by="crd_num").agg(
        pl.col("trans_id").count().alias("txn_count_1hr"),
    )
    trans = trans.with_columns(r.get_column("txn_count_1hr").cast(pl.Int32))
    del r; gc.collect()

    r = rolling_base.rolling(index_column="trans_dt", period="6h", by="crd_num").agg(
        pl.col("trans_id").count().alias("txn_count_6hr"),
    )
    trans = trans.with_columns(r.get_column("txn_count_6hr").cast(pl.Int32))
    del r; gc.collect()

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

    trans = trans.with_columns(
        (pl.col("trans_amt") / (pl.col("_max_amt_24hr") + 1e-10)).alias("max_amt_ratio_24hr")
    ).drop("_max_amt_24hr")

    r = rolling_base.rolling(index_column="trans_dt", period="7d", by="crd_num").agg(
        pl.col("auth_rgn_id").n_unique().alias("distinct_auth_regions_7d"),
    )
    trans = trans.with_columns(r.get_column("distinct_auth_regions_7d").cast(pl.Int32))
    del r, rolling_base; gc.collect()

    # --- Shift-based features ---
    trans = trans.with_columns([
        ((pl.col("trans_dt") - pl.col("trans_dt").shift(1).over("crd_num"))
         .dt.total_minutes().cast(pl.Float64).fill_null(99999.0))
        .alias("time_since_last_txn_minutes"),

        pl.when(pl.col("dcfm_drvd_trans_entry_typ_code").shift(1).over("crd_num").is_null())
        .then(0)
        .when(pl.col("dcfm_drvd_trans_entry_typ_code") !=
              pl.col("dcfm_drvd_trans_entry_typ_code").shift(1).over("crd_num"))
        .then(1).otherwise(0).cast(pl.Int32).alias("channel_switch_flag"),

        pl.col("dfnse_edge_trans_decsn_typ_code").shift(1).over("crd_num").alias("_prev_decision"),
        pl.col("trans_dt").shift(1).over("crd_num").alias("_prev_dt"),
    ])

    trans = trans.with_columns(
        pl.when(
            (pl.col("_prev_decision") == "D")
            & (pl.col("dfnse_edge_trans_decsn_typ_code") == "A")
            & ((pl.col("trans_dt") - pl.col("_prev_dt")).dt.total_minutes() <= 60)
        ).then(1).otherwise(0).cast(pl.Int32).alias("declined_then_approved_flag")
    ).drop(["_prev_decision", "_prev_dt"])

    # --- Partition-based features ---
    trans = trans.with_columns([
        ((pl.col("trans_amt") - pl.col("trans_amt").mean().over("crd_num"))
         / (pl.col("trans_amt").std().over("crd_num") + 1e-10))
        .alias("amt_zscore_vs_card"),

        (pl.col("trans_amt").rank("ordinal").over("mrch_ind_clsfcn_code").cast(pl.Float64)
         / pl.col("trans_amt").count().over("mrch_ind_clsfcn_code").cast(pl.Float64))
        .alias("amt_pctile_vs_mcc"),

        (pl.col("trans_dt").dt.hour().cast(pl.Float64)
         - pl.col("trans_dt").dt.hour().cast(pl.Float64).mean().over("crd_num")).abs()
        .alias("txn_hour_deviation"),

        pl.col("trans_dt").shift(1).over("crd_num", "trans_mrch_nm").is_null()
        .cast(pl.Int32).alias("new_merchant_flag"),
    ])

    # --- Step 2: Join with other source tables ---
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

    # Asof-join daily aggregates
    joined = joined.with_columns(pl.col("trans_dt").cast(pl.Date).alias("trans_date"))
    dly_sorted = dly_df.sort("crd_num", "aggr_dt")
    joined = joined.sort("crd_num", "trans_date")
    result = joined.join_asof(
        dly_sorted, left_on="trans_date", right_on="aggr_dt",
        by="crd_num", strategy="backward",
    )
    del joined, dly_sorted; gc.collect()

    # --- Step 3: Spreadsheet derived features ---
    result = result.with_columns(
        pl.max_horizontal("apprd_frd_ind", "dcln_frd_ind").alias("final_fraud_flag"),
    )
    result = result.with_columns(
        # Cast to String first: when a small/low-fraud batch produces no report
        # dates at all, the column is all-null and Polars infers a Null dtype,
        # on which `.str.to_date` raises a SchemaError. Casting makes it a
        # String column of nulls so parsing yields null dates as intended.
        pl.col("sec_mstr_frd_rprt_dt").cast(pl.String).str.to_date("%Y%m%d", strict=False)
        .alias("report_date_parsed"),
    )
    result = result.with_columns(
        pl.when(pl.max_horizontal("apprd_frd_ind", "dcln_frd_ind") >= 1)
        .then(pl.coalesce(["report_date_parsed", "msrmnt_prd_dt"]))
        .otherwise(pl.col("msrmnt_prd_dt"))
        .alias("ref_date"),
    )

    # --- Step 4: Engineered features ---
    result = result.with_columns([
        pl.col("trans_amt").log1p().alias("trans_amt_log"),
        (pl.col("trans_amt") / (pl.col("v24_hr_mrch_ctgy_trans_amt") + 1.0))
        .alias("amt_to_24hr_mrch_ratio"),
        (pl.col("trans_amt") / (pl.col("v48_hr_csh_auth_vlcty_amt") + 1.0))
        .alias("amt_to_cash_vel_ratio"),

        pl.when((pl.col("vaa_adv_auth_risk_scr") > 500)
                | (pl.col("trans_curr_frd_falcon_scr") > 500))
        .then(1).otherwise(0).cast(pl.Int32).alias("high_risk_score_flag"),
        (pl.col("vaa_adv_auth_risk_scr")
         * pl.col("trans_curr_frd_falcon_scr").cast(pl.Float64) / 1e6)
        .alias("risk_score_product"),

        pl.when((pl.col("cvv2_vldn_output_code") == "N")
                | (pl.col("cvv_vrfcn_rslt_code") == "N"))
        .then(1).otherwise(0).cast(pl.Int32).alias("cvv_mismatch"),

        pl.when(pl.col("ecom_trans_sec_lvl_typ_code") != "")
        .then(1).otherwise(0).cast(pl.Int32).alias("is_ecommerce"),
        pl.when(pl.col("dcfm_drvd_trans_entry_typ_code").is_in(["07", "80", "81"]))
        .then(1).otherwise(0).cast(pl.Int32).alias("is_contactless_or_token"),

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

        pl.when(pl.col("trnsnt_data_queue_flg") == "Y")
        .then(1).otherwise(0).cast(pl.Int32).alias("is_queued"),
        pl.when(pl.col("auth_rgn_id") == "US")
        .then(1).otherwise(0).cast(pl.Int32).alias("is_domestic"),

        pl.col("trans_dt").dt.hour().cast(pl.Int32).alias("hour_of_day"),
        pl.col("trans_dt").dt.weekday().cast(pl.Int32).alias("day_of_week"),
        pl.when(pl.col("trans_dt").dt.hour() < 6)
        .then(1).otherwise(0).cast(pl.Int32).alias("is_night_txn"),

        (pl.col("v3_mnth_crd_hldr_tot_dispt_cnt").cast(pl.Float64)
         / (pl.col("tkn_dvc_crd_cnt").cast(pl.Float64) + 1.0))
        .alias("dispute_per_device"),
        (pl.col("v24_hr_queued_trans_cnt").cast(pl.Float64)
         / (pl.col("v24_hr_trans_cnt").cast(pl.Float64) + 1.0))
        .alias("queued_to_total_ratio"),
    ])

    # --- Step 5: Cross-table interaction features ---
    result = result.with_columns([
        (pl.col("acct_age_bucket").cast(pl.Float64) * pl.col("trans_amt").log1p())
        .alias("acct_age_x_amt"),
        (pl.col("plastic_age_bucket") * pl.col("travel_distance_bucket"))
        .cast(pl.Int32).alias("plastic_age_x_travel"),
        (pl.col("high_risk_score_flag") * pl.col("txn_count_6hr"))
        .cast(pl.Int32).alias("risk_velocity_interaction"),
        (pl.col("tkn_dvc_crd_cnt").cast(pl.Float64)
         / (pl.col("tot_tkn_dvc_cnt").cast(pl.Float64) + 1.0))
        .alias("devices_per_card_ratio"),
    ])

    # --- Select final 43 columns ---
    output_cols = [
        "trans_id", "crd_num", "trans_dt",
        "final_fraud_flag", "ref_date",
        "curr_spend_ratio", "wkly_sig_trans_amt", "wkly_sig_trans_spnd_ratio",
        "trans_amt_log", "amt_to_24hr_mrch_ratio", "amt_to_cash_vel_ratio",
        "high_risk_score_flag", "risk_score_product",
        "cvv_mismatch",
        "is_ecommerce", "is_contactless_or_token",
        "acct_age_bucket", "plastic_age_bucket", "travel_distance_bucket",
        "is_queued", "is_domestic",
        "hour_of_day", "day_of_week", "is_night_txn",
        "dispute_per_device", "queued_to_total_ratio",
        "txn_count_1hr", "txn_count_6hr",
        "amt_stddev_24hr", "unique_merchants_24hr", "max_amt_ratio_24hr",
        "amt_zscore_vs_card", "amt_pctile_vs_mcc",
        "distinct_auth_regions_7d", "channel_switch_flag", "new_merchant_flag",
        "time_since_last_txn_minutes", "txn_hour_deviation",
        "acct_age_x_amt", "plastic_age_x_travel", "risk_velocity_interaction",
        "devices_per_card_ratio", "declined_then_approved_flag",
    ]

    final = result.select(output_cols)
    return final


# ---------------------------------------------------------------------------
# High-level batch generation + scoring for inference
# ---------------------------------------------------------------------------

def generate_batch(n_transactions: int, fraud_pct: float, seed: int = None) -> dict:
    """Generate a batch of synthetic transactions with derived features.

    Args:
        n_transactions: Number of transactions to generate.
        fraud_pct: Percentage of unique cards that should have fraud patterns (0-100).
        seed: Random seed for reproducibility.

    Returns:
        dict with keys:
          - "derived_df": Polars DataFrame with 43 derived feature columns
          - "trans_df": Polars DataFrame with raw transaction data
          - "fraud_overlay": The fraud overlay dict (contains scheme info)
    """
    rng = np.random.default_rng(seed)

    # Scale pools proportionally to batch size
    n_cards = max(100, n_transactions // 5)
    n_accts = max(100, n_transactions // 10)

    card_pool = generate_card_pool(n_cards, rng)
    acct_pool = generate_acct_pool(n_accts, rng)
    merchant_names = generate_merchant_names(min(500, n_transactions), rng)
    processor_ids = generate_processor_ids(20, rng)
    wallet_ids = generate_wallet_ids(min(5000, n_transactions))
    token_requestor_ids = generate_token_requestor_ids(30)

    # Pre-generate shared keys
    shared_card_indices = power_law_indices(rng, len(card_pool), n_transactions)
    shared_crd_nums = card_pool[shared_card_indices]
    shared_trans_dts = random_timestamps(rng, n_transactions)
    transaction_cards = np.unique(shared_crd_nums)

    # Generate fraud overlay
    fraud_overlay = None
    fraud_cards_set = set()
    if fraud_pct > 0:
        fraud_overlay = generate_fraud_plan(
            shared_crd_nums, shared_trans_dts, card_pool, rng,
            fraud_rate=fraud_pct / 100.0,
        )
        fraud_cards_set = fraud_overlay.get("fraud_cards", set())

    # Generate all 5 source tables
    trans_df = generate_trans_crd_authrztn(
        n_transactions, card_pool, merchant_names, processor_ids,
        wallet_ids, token_requestor_ids, rng,
        shared_crd_nums=shared_crd_nums,
        shared_trans_dts=shared_trans_dts,
        fraud_overlay=fraud_overlay,
    )

    sig_df = generate_trans_card_authrzn_sig_tran_aggr(
        n_transactions, card_pool, rng,
        shared_crd_nums=shared_crd_nums,
        shared_trans_dts=shared_trans_dts,
        fraud_overlay=fraud_overlay,
    )

    dly_rows = max(100, n_transactions // 10)
    dly_df = generate_dbt_crd_trans_dly_aggr_crd(
        dly_rows, card_pool, rng,
        transaction_cards=transaction_cards,
        fraud_cards=fraud_cards_set,
    )

    acct_rows = max(50, n_transactions // 20)
    acct_df = generate_acct_ttl_tax_cert(acct_rows, acct_pool, rng)

    debit_rows = max(200, n_transactions // 2)
    debit_df = generate_debit(debit_rows, acct_pool, rng)

    # Compute derived features
    acct_risk = compute_account_risk_profile(debit_df)
    derived_df = compute_fraud_derived_features(trans_df, sig_df, dly_df, acct_df, acct_risk)

    return {
        "derived_df": derived_df,
        "trans_df": trans_df,
        "fraud_overlay": fraud_overlay,
    }


def prepare_model_input(derived_df: pl.DataFrame, trans_df: pl.DataFrame):
    """Prepare model input from derived features, matching train.py preprocessing.

    Returns:
        (X_pd, ground_truth_series): pandas DataFrame of model features, and
        a pandas Series of ground truth fraud labels.
    """
    import pandas as pd

    # Select derived features
    feature_cols = [c for c in DERIVED_FEATURES if c in derived_df.columns]
    X = derived_df.select(["trans_id"] + feature_cols)

    # Join raw risk scores from trans_df
    raw_cols = ["trans_id"] + [c for c in TRANS_FEATURES if c in trans_df.columns]
    X = X.join(trans_df.select(raw_cols), on="trans_id", how="left")

    # Get ground truth
    ground_truth = derived_df.select(["trans_id", "final_fraud_flag"])

    # Convert to pandas
    X_pd = X.drop("trans_id").to_pandas()
    gt_pd = ground_truth.get_column("final_fraud_flag").to_pandas().astype(int)

    # Preprocessing matching train.py
    if "time_since_last_txn_minutes" in X_pd.columns:
        X_pd["time_since_last_txn_minutes"] = X_pd["time_since_last_txn_minutes"].clip(upper=TIME_CAP)

    # Median imputation
    for col in IMPUTE_FEATURES:
        if col in X_pd.columns:
            median_val = X_pd[col].median()
            X_pd[col] = X_pd[col].fillna(median_val)

    # Safety net: fill any remaining NaNs
    X_pd = X_pd.fillna(0)

    return X_pd, gt_pd


def score_batch(model_dict: dict, X_pd, ground_truth) -> dict:
    """Score a prepared batch with the IF+HGBT model.

    Args:
        model_dict: dict with "if_model" and "hgbt_model" keys (loaded from pkl).
        X_pd: pandas DataFrame of model features.
        ground_truth: pandas Series of ground truth fraud labels.

    Returns:
        dict with scoring results.
    """
    import pandas as pd

    if_model = model_dict["if_model"]
    hgbt_model = model_dict.get("hgbt_model")

    # IF anomaly scores
    anomaly_scores = if_model.decision_function(X_pd)

    # HGBT probability scores (if available)
    if hgbt_model is not None:
        X_aug = X_pd.copy()
        X_aug["if_anomaly_score"] = anomaly_scores
        X_aug["if_is_anomaly"] = (if_model.predict(X_pd) == -1).astype(int)
        X_aug = X_aug.replace([np.inf, -np.inf], np.nan)
        fraud_proba = hgbt_model.predict_proba(X_aug)[:, 1]
    else:
        fraud_proba = -anomaly_scores  # higher = more anomalous

    # Find optimal threshold via F1
    from sklearn.metrics import precision_recall_curve
    y_true = ground_truth.values.ravel().astype(int)

    if y_true.sum() > 0:
        prec_vals, rec_vals, thresholds = precision_recall_curve(y_true, fraud_proba)
        f1_vals = 2 * prec_vals[:-1] * rec_vals[:-1] / (prec_vals[:-1] + rec_vals[:-1] + 1e-10)
        best_idx = np.argmax(f1_vals)
        best_threshold = thresholds[best_idx]
        y_pred = (fraud_proba >= best_threshold).astype(int)
    else:
        # No fraud in ground truth — use IF default
        y_pred = (if_model.predict(X_pd) == -1).astype(int)
        best_threshold = 0.5

    results = pd.DataFrame({
        "anomaly_score": anomaly_scores,
        "fraud_probability": fraud_proba,
        "predicted_fraud": y_pred,
        "actual_fraud": y_true,
    })

    return {
        "results_df": results,
        "threshold": best_threshold,
        "y_pred": y_pred,
        "y_true": y_true,
        "fraud_proba": fraud_proba,
        "anomaly_scores": anomaly_scores,
    }
