"""
Unit tests for compute_derived_features.py

Builds small synthetic Polars DataFrames that exercise every feature
computation in compute_account_risk_profile and compute_fraud_derived_features.
Run with:  pytest tests/test_compute_derived_features.py -v
"""

from datetime import date, datetime, timedelta
import math

import polars as pl
import pytest

from compute_derived_features import (
    compute_account_risk_profile,
    compute_fraud_derived_features,
)

# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════


@pytest.fixture
def debit_df() -> pl.DataFrame:
    """Debit table with two accounts, covering lost-card, phone-change,
    PIN-change, address-change, and windowed event counts."""
    ref_dt = datetime(2025, 3, 15)
    return pl.DataFrame({
        "event_id":  [1,    2,    3,    4,    5,    6],
        "acct_id":   ["A1", "A1", "A1", "A1", "A2", "A2"],
        # tran_codes: 064=lost card, 056=address, 699=PIN, 037=phone
        "tran_code": ["064","056","699","037","056","999"],
        # Build event dates via adt_yr/mo/day (relative to ref_dt 2025-03-15):
        #   A1 event 1: 2025-03-14 (1d before ref)  -> in 7d,14d,30d windows
        #   A1 event 2: 2025-03-10 (5d before ref)  -> in 7d,14d,30d
        #   A1 event 3: 2025-03-01 (14d before ref) -> in 14d,30d but NOT 7d
        #   A1 event 4: 2025-02-01 (42d before ref) -> outside all windows
        #   A2 event 5: 2025-03-12 (3d before ref)
        #   A2 event 6: 2025-03-11 (4d before ref)
        "adt_yr":  ["25","25","25","25","25","25"],
        "adt_mo":  ["03","03","03","02","03","03"],
        "adt_day": ["14","10","01","01","12","11"],
        "frd_ref_dt": [ref_dt]*6,
    })


@pytest.fixture
def trans_df() -> pl.DataFrame:
    """Transaction table: 4 txns across 2 cards.

    Card C1 has 3 txns tightly spaced (velocity tests).
    Card C2 has 1 txn (baseline / null-shift tests).
    """
    base = datetime(2025, 3, 15, 10, 0, 0)
    return pl.DataFrame({
        "trans_id":  [100, 101, 102, 200],
        "crd_num":   ["C1","C1","C1","C2"],
        "trans_dt":  [
            base,                                # C1 txn0: 10:00
            base + timedelta(minutes=30),        # C1 txn1: 10:30  (30 min gap)
            base + timedelta(hours=2),           # C1 txn2: 12:00  (90 min gap)
            datetime(2025, 3, 15, 3, 0, 0),      # C2 txn0: 03:00 (night)
        ],
        "trans_amt": [100.0, 500.0, 200.0, 50.0],
        "trans_mrch_nm": ["Shop_A","Shop_B","Shop_A","Shop_C"],
        "auth_rgn_id":   ["US","CA","US","US"],
        "dcfm_drvd_trans_entry_typ_code": ["05","07","05","81"],
        "dfnse_edge_trans_decsn_typ_code": ["A","D","A","A"],
        "mrch_ind_clsfcn_code": ["5411","5411","5411","5999"],
        "cvv2_vldn_output_code": ["Y","N","Y","Y"],
        "cvv_vrfcn_rslt_code":   ["Y","Y","Y","N"],
        "ecom_trans_sec_lvl_typ_code": ["","05","",""],
        "crd_acct_age":          [30, 30, 30, 400],
        "curr_plstc_iss_dt_to_trans_dt_days_diff": [10, 10, 10, 200],
        "mrch_zip_cd_trvl_distance": [5.0, 60.0, 5.0, 250.0],
        "trnsnt_data_queue_flg": ["N","Y","N","N"],
        "vaa_adv_auth_risk_scr": [200, 600, 200, 100],
        "trans_curr_frd_falcon_scr": [100, 700, 100, 50],
        "msrmnt_prd_dt": [date(2025,3,15)]*4,
    })


@pytest.fixture
def sig_df() -> pl.DataFrame:
    """Sig-tran aggregation table, keyed by (crd_num, trans_dt)."""
    base = datetime(2025, 3, 15, 10, 0, 0)
    return pl.DataFrame({
        "crd_num":  ["C1","C1","C1","C2"],
        "trans_dt": [
            base,
            base + timedelta(minutes=30),
            base + timedelta(hours=2),
            datetime(2025, 3, 15, 3, 0, 0),
        ],
        "v6_hr_queued_trans_cnt":  [0, 1, 0, 0],
        "v24_hr_queued_trans_cnt": [1, 2, 1, 0],
        "last_hr_sig_decln_trans_amt": [0.0, 100.0, 0.0, 0.0],
        "curr_spend_ratio":        [0.5, 0.8, 0.5, 0.1],
        "v3_mnth_crd_hldr_tot_dispt_cnt": [2, 2, 2, 0],
        "v3_mnth_crd_hldr_tot_dispt_amt": [300.0, 300.0, 300.0, 0.0],
        "apprd_frd_ind":     [0, 0, 1, 0],
        "dcln_frd_ind":      [0, 1, 0, 0],
        "drvd_trans_frd_ind":[0, 1, 1, 0],
        "tkn_dvc_crd_cnt":   [2, 2, 2, 1],
        "tot_tkn_dvc_cnt":   [5, 5, 5, 3],
        "sec_mstr_frd_rprt_dt": ["","20250310","",""],
    })


@pytest.fixture
def dly_df() -> pl.DataFrame:
    """Daily card aggregation table, keyed by (crd_num, aggr_dt)."""
    return pl.DataFrame({
        "crd_num":  ["C1","C1","C2"],
        "aggr_dt":  [date(2025,3,14), date(2025,3,15), date(2025,3,14)],
        "v24_hr_mrch_ctgy_trans_amt": [1000.0, 1200.0, 500.0],
        "v48_hr_csh_auth_vlcty_amt":  [200.0, 250.0, 100.0],
        "wkly_sig_trans_amt":          [5000.0, 5500.0, 2000.0],
        "wkly_sig_trans_spnd_ratio":   [0.6, 0.65, 0.3],
        "v24_hr_trans_cnt":            [10, 12, 4],
    })


@pytest.fixture
def acct_df() -> pl.DataFrame:
    """Minimal account table (not consumed by current logic)."""
    return pl.DataFrame({"acct_id": ["A1","A2"]})


@pytest.fixture
def acct_risk_df(debit_df) -> pl.DataFrame:
    """Pre-computed account risk profile (used as param, not consumed)."""
    return compute_account_risk_profile(debit_df)


# ═══════════════════════════════════════════════════════════════════════════
# Tests: compute_account_risk_profile
# ═══════════════════════════════════════════════════════════════════════════


class TestAccountRiskProfile:

    def test_output_columns(self, debit_df):
        result = compute_account_risk_profile(debit_df)
        expected_cols = {
            "acct_id", "lostdt_change_flag", "lostdt_change_days",
            "nonmon_changes_07d", "nonmon_changes_14d", "nonmon_changes_30d",
            "phn_change_days", "total_nonmon_events",
            "has_pin_change", "has_address_change", "days_since_last_nonmon",
            "last_modified",
        }
        assert set(result.columns) == expected_cols

    def test_output_row_count(self, debit_df):
        result = compute_account_risk_profile(debit_df)
        assert result.shape[0] == 2  # two distinct acct_ids

    def test_lost_card_flag(self, debit_df):
        result = compute_account_risk_profile(debit_df)
        rows = result.sort("acct_id")
        # A1 has tran_code 064 -> flag=1 ; A2 does not -> flag=0
        assert rows["lostdt_change_flag"][0] == 1
        assert rows["lostdt_change_flag"][1] == 0

    def test_lost_card_days(self, debit_df):
        result = compute_account_risk_profile(debit_df).sort("acct_id")
        # A1 last lost card date = 2025-03-14 ; ref = 2025-03-15 -> 1 day
        assert result["lostdt_change_days"][0] == 1
        # A2 has no lost card event -> null
        assert result["lostdt_change_days"][1] is None

    def test_phn_change_days(self, debit_df):
        result = compute_account_risk_profile(debit_df).sort("acct_id")
        # A1 phone change codes: 056 (2025-03-10), 699 (2025-03-01), 037 (2025-02-01)
        # max date among those = 2025-03-10; ref = 2025-03-15 -> 5 days
        assert result["phn_change_days"][0] == 5
        # A2 has code 056 at 2025-03-12; ref = 2025-03-15 -> 3 days
        assert result["phn_change_days"][1] == 3

    def test_has_pin_change(self, debit_df):
        result = compute_account_risk_profile(debit_df).sort("acct_id")
        # A1 has tran_code 699 -> 1 ; A2 does not -> 0
        assert result["has_pin_change"][0] == 1
        assert result["has_pin_change"][1] == 0

    def test_has_address_change(self, debit_df):
        result = compute_account_risk_profile(debit_df).sort("acct_id")
        # A1 has 056 -> 1 ; A2 also has 056 -> 1
        assert result["has_address_change"][0] == 1
        assert result["has_address_change"][1] == 1

    def test_nonmon_changes_windows(self, debit_df):
        result = compute_account_risk_profile(debit_df).sort("acct_id")
        # A1 events relative to ref 2025-03-15:
        #   2025-03-14 (1d) -> in 7d,14d,30d
        #   2025-03-10 (5d) -> in 7d,14d,30d
        #   2025-03-01 (14d)-> NOT in 7d (>7), in 14d,30d
        #   2025-02-01 (42d)-> NOT in any
        assert result["nonmon_changes_07d"][0] == 2
        assert result["nonmon_changes_14d"][0] == 3
        assert result["nonmon_changes_30d"][0] == 3

    def test_total_nonmon_events(self, debit_df):
        result = compute_account_risk_profile(debit_df).sort("acct_id")
        assert result["total_nonmon_events"][0] == 4  # A1 has 4 events
        assert result["total_nonmon_events"][1] == 2  # A2 has 2 events

    def test_days_since_last_nonmon(self, debit_df):
        result = compute_account_risk_profile(debit_df).sort("acct_id")
        # A1 latest event = 2025-03-14 -> 1 day from ref
        assert result["days_since_last_nonmon"][0] == 1
        # A2 latest event = 2025-03-12 -> 3 days from ref
        assert result["days_since_last_nonmon"][1] == 3

    def test_last_modified_is_max_ref_dt(self, debit_df):
        result = compute_account_risk_profile(debit_df)
        max_ref = debit_df.select(pl.col("frd_ref_dt").max()).item()
        for val in result["last_modified"]:
            assert val == max_ref

    def test_no_lost_card_account(self):
        """Account with no lost-card event has null days and flag=0."""
        ref = datetime(2025, 4, 1)
        df = pl.DataFrame({
            "event_id": [1],
            "acct_id":  ["X1"],
            "tran_code":["037"],
            "adt_yr":   ["25"],
            "adt_mo":   ["03"],
            "adt_day":  ["30"],
            "frd_ref_dt": [ref],
        })
        result = compute_account_risk_profile(df)
        assert result["lostdt_change_flag"][0] == 0
        assert result["lostdt_change_days"][0] is None


# ═══════════════════════════════════════════════════════════════════════════
# Tests: compute_fraud_derived_features
# ═══════════════════════════════════════════════════════════════════════════


class TestFraudDerivedFeatures:

    @pytest.fixture(autouse=True)
    def _build(self, trans_df, sig_df, dly_df, acct_df, acct_risk_df):
        self.result = compute_fraud_derived_features(
            trans_df, sig_df, dly_df, acct_df, acct_risk_df,
        ).sort("trans_id")

    # ---- Schema ----

    def test_column_count(self):
        assert len(self.result.columns) == 43

    def test_expected_columns_present(self):
        expected = {
            "trans_id","crd_num","trans_dt",
            "final_fraud_flag","ref_date",
            "curr_spend_ratio","wkly_sig_trans_amt","wkly_sig_trans_spnd_ratio",
            "trans_amt_log","amt_to_24hr_mrch_ratio","amt_to_cash_vel_ratio",
            "high_risk_score_flag","risk_score_product",
            "cvv_mismatch",
            "is_ecommerce","is_contactless_or_token",
            "acct_age_bucket","plastic_age_bucket","travel_distance_bucket",
            "is_queued","is_domestic",
            "hour_of_day","day_of_week","is_night_txn",
            "dispute_per_device","queued_to_total_ratio",
            "txn_count_1hr","txn_count_6hr",
            "amt_stddev_24hr","unique_merchants_24hr","max_amt_ratio_24hr",
            "amt_zscore_vs_card","amt_pctile_vs_mcc",
            "distinct_auth_regions_7d","channel_switch_flag","new_merchant_flag",
            "time_since_last_txn_minutes","txn_hour_deviation",
            "acct_age_x_amt","plastic_age_x_travel","risk_velocity_interaction",
            "devices_per_card_ratio","declined_then_approved_flag",
        }
        assert set(self.result.columns) == expected

    def test_row_count(self):
        assert self.result.shape[0] == 4

    # ---- Rolling window features ----

    def test_txn_count_1hr(self):
        # C1 txns at 10:00, 10:30, 12:00.
        # At 10:00 -> 1 (only itself).  10:30 -> 2 (10:00 + 10:30). 12:00 -> 1 (only itself, 10:30 is >1h ago).
        vals = self.result.filter(pl.col("crd_num") == "C1").sort("trans_dt")["txn_count_1hr"].to_list()
        assert vals == [1, 2, 1]

    def test_txn_count_6hr(self):
        # All 3 C1 txns are within 6 hours of each other.
        # At 10:00 -> 1. At 10:30 -> 2. At 12:00 -> 3.
        vals = self.result.filter(pl.col("crd_num") == "C1").sort("trans_dt")["txn_count_6hr"].to_list()
        assert vals == [1, 2, 3]

    def test_unique_merchants_24hr(self):
        # C1 merchants: Shop_A, Shop_B, Shop_A within 24h window.
        # At 10:00 -> 1 (Shop_A). 10:30 -> 2 (Shop_A, Shop_B). 12:00 -> 2 (Shop_A, Shop_B).
        vals = self.result.filter(pl.col("crd_num") == "C1").sort("trans_dt")["unique_merchants_24hr"].to_list()
        assert vals == [1, 2, 2]

    def test_amt_stddev_24hr_single_txn(self):
        # C2 has a single txn -> stddev is null, filled to 0.0
        val = self.result.filter(pl.col("trans_id") == 200)["amt_stddev_24hr"][0]
        assert val == 0.0

    def test_max_amt_ratio_24hr(self):
        # First C1 txn (100): max in 24hr window is 100 -> ratio ≈ 1.0
        val = self.result.filter(pl.col("trans_id") == 100)["max_amt_ratio_24hr"][0]
        assert abs(val - 1.0) < 1e-6

    # ---- Shift-based features ----

    def test_time_since_last_txn_first(self):
        # First txn on C1 has no predecessor -> 99999
        val = self.result.filter(pl.col("trans_id") == 100)["time_since_last_txn_minutes"][0]
        assert val == 99999.0

    def test_time_since_last_txn_gap(self):
        # Second C1 txn is 30 min after first
        val = self.result.filter(pl.col("trans_id") == 101)["time_since_last_txn_minutes"][0]
        assert val == 30.0

    def test_channel_switch_flag(self):
        # C1 txn0: entry 05, txn1: entry 07 -> switch=1
        vals = self.result.filter(pl.col("crd_num") == "C1").sort("trans_dt")["channel_switch_flag"].to_list()
        assert vals[0] == 0  # first txn, no predecessor
        assert vals[1] == 1  # 05 -> 07

    def test_declined_then_approved_flag(self):
        # C1: txn1 decision=D, txn2 decision=A, gap=90min (>60) -> 0
        # C1: txn0 decision=A, txn1 decision=D -> 0 (txn1 is not approved)
        vals = self.result.filter(pl.col("crd_num") == "C1").sort("trans_dt")["declined_then_approved_flag"].to_list()
        assert vals[0] == 0
        assert vals[1] == 0  # prev is A, current is D -> not "declined then approved"
        assert vals[2] == 0  # prev D, current A, but gap > 60 min

    # ---- Partition features ----

    def test_new_merchant_flag(self):
        # C1: Shop_A first visit -> 1, Shop_B first visit -> 1, Shop_A second visit -> 0
        vals = self.result.filter(pl.col("crd_num") == "C1").sort("trans_dt")["new_merchant_flag"].to_list()
        assert vals[0] == 1  # first ever Shop_A for C1
        assert vals[1] == 1  # first ever Shop_B for C1
        assert vals[2] == 0  # second visit to Shop_A

    def test_amt_zscore_vs_card_single_txn_is_null(self):
        # C2 has only 1 txn -> std() over partition of 1 is null -> zscore is null
        val = self.result.filter(pl.col("trans_id") == 200)["amt_zscore_vs_card"][0]
        assert val is None

    def test_amt_zscore_vs_card_multi_txn(self):
        # C1 has 3 txns with amounts [100, 500, 200]. Verify zscore is computed.
        vals = self.result.filter(pl.col("crd_num") == "C1")["amt_zscore_vs_card"].to_list()
        assert all(v is not None for v in vals)

    # ---- Spreadsheet derived ----

    def test_final_fraud_flag(self):
        # trans_id 100: apprd=0, dcln=0 -> 0
        # trans_id 101: apprd=0, dcln=1 -> 1
        # trans_id 102: apprd=1, dcln=0 -> 1
        # trans_id 200: apprd=0, dcln=0 -> 0
        vals = self.result["final_fraud_flag"].to_list()
        assert vals == [0, 1, 1, 0]

    def test_ref_date_non_fraud(self):
        # trans_id 100: non-fraud -> ref_date = msrmnt_prd_dt = 2025-03-15
        val = self.result.filter(pl.col("trans_id") == 100)["ref_date"][0]
        assert val == date(2025, 3, 15)

    def test_ref_date_fraud_with_report_date(self):
        # trans_id 101: fraud (dcln=1), sec_mstr_frd_rprt_dt="20250310"
        # -> report_date_parsed = 2025-03-10, coalesce picks report_date first
        val = self.result.filter(pl.col("trans_id") == 101)["ref_date"][0]
        assert val == date(2025, 3, 10)

    def test_ref_date_fraud_no_report_date(self):
        # trans_id 102: fraud (apprd=1), sec_mstr_frd_rprt_dt="" -> null
        # coalesce falls to msrmnt_prd_dt = 2025-03-15
        val = self.result.filter(pl.col("trans_id") == 102)["ref_date"][0]
        assert val == date(2025, 3, 15)

    # ---- Engineered: amounts ----

    def test_trans_amt_log(self):
        val = self.result.filter(pl.col("trans_id") == 100)["trans_amt_log"][0]
        assert abs(val - math.log1p(100.0)) < 1e-6

    def test_amt_to_24hr_mrch_ratio(self):
        # trans_id 100: amt=100, v24_hr_mrch_ctgy_trans_amt=1200 (asof joined to 2025-03-15 row)
        # ratio = 100 / (1200 + 1) = 0.08326...
        val = self.result.filter(pl.col("trans_id") == 100)["amt_to_24hr_mrch_ratio"][0]
        assert abs(val - 100.0 / 1201.0) < 1e-4

    def test_amt_to_cash_vel_ratio(self):
        # trans_id 100: amt=100, v48_hr_csh_auth_vlcty_amt=250 (joined)
        val = self.result.filter(pl.col("trans_id") == 100)["amt_to_cash_vel_ratio"][0]
        assert abs(val - 100.0 / 251.0) < 1e-4

    # ---- Engineered: risk scores ----

    def test_high_risk_score_flag(self):
        # trans_id 101: vaa=600>500 -> 1 ; trans_id 100: vaa=200,falcon=100 -> 0
        assert self.result.filter(pl.col("trans_id") == 101)["high_risk_score_flag"][0] == 1
        assert self.result.filter(pl.col("trans_id") == 100)["high_risk_score_flag"][0] == 0

    def test_risk_score_product(self):
        # trans_id 100: 200 * 100 / 1e6 = 0.02
        val = self.result.filter(pl.col("trans_id") == 100)["risk_score_product"][0]
        assert abs(val - 0.02) < 1e-6

    # ---- Engineered: verification ----

    def test_cvv_mismatch(self):
        # trans_id 101: cvv2="N" -> 1 ; trans_id 200: cvv_vrfcn="N" -> 1
        assert self.result.filter(pl.col("trans_id") == 101)["cvv_mismatch"][0] == 1
        assert self.result.filter(pl.col("trans_id") == 200)["cvv_mismatch"][0] == 1
        assert self.result.filter(pl.col("trans_id") == 100)["cvv_mismatch"][0] == 0

    # ---- Engineered: channel ----

    def test_is_ecommerce(self):
        # trans_id 101: ecom_code="05" (non-empty) -> 1
        assert self.result.filter(pl.col("trans_id") == 101)["is_ecommerce"][0] == 1
        assert self.result.filter(pl.col("trans_id") == 100)["is_ecommerce"][0] == 0

    def test_is_contactless_or_token(self):
        # entry_type "07" or "80" or "81" -> 1
        # trans_id 101: entry=07 -> 1 ; trans_id 200: entry=81 -> 1 ; trans_id 100: entry=05 -> 0
        assert self.result.filter(pl.col("trans_id") == 101)["is_contactless_or_token"][0] == 1
        assert self.result.filter(pl.col("trans_id") == 200)["is_contactless_or_token"][0] == 1
        assert self.result.filter(pl.col("trans_id") == 100)["is_contactless_or_token"][0] == 0

    # ---- Engineered: buckets ----

    def test_acct_age_bucket(self):
        # crd_acct_age: 30 -> bucket 0 (<90) ; 400 -> bucket 2 (365-1825)
        assert self.result.filter(pl.col("trans_id") == 100)["acct_age_bucket"][0] == 0
        assert self.result.filter(pl.col("trans_id") == 200)["acct_age_bucket"][0] == 2

    def test_plastic_age_bucket(self):
        # 10 days -> bucket 0 (<30) ; 200 days -> bucket 2 (180-730)
        assert self.result.filter(pl.col("trans_id") == 100)["plastic_age_bucket"][0] == 0
        assert self.result.filter(pl.col("trans_id") == 200)["plastic_age_bucket"][0] == 2

    def test_travel_distance_bucket(self):
        # 5 mi -> 0 (<10) ; 60 mi -> 2 (50-200) ; 250 mi -> 3 (>200)
        assert self.result.filter(pl.col("trans_id") == 100)["travel_distance_bucket"][0] == 0
        assert self.result.filter(pl.col("trans_id") == 101)["travel_distance_bucket"][0] == 2
        assert self.result.filter(pl.col("trans_id") == 200)["travel_distance_bucket"][0] == 3

    # ---- Engineered: flags ----

    def test_is_queued(self):
        # trans_id 101: queue_flg="Y" -> 1
        assert self.result.filter(pl.col("trans_id") == 101)["is_queued"][0] == 1
        assert self.result.filter(pl.col("trans_id") == 100)["is_queued"][0] == 0

    def test_is_domestic(self):
        # auth_rgn_id US -> 1, CA -> 0
        assert self.result.filter(pl.col("trans_id") == 100)["is_domestic"][0] == 1
        assert self.result.filter(pl.col("trans_id") == 101)["is_domestic"][0] == 0

    # ---- Engineered: time ----

    def test_hour_of_day(self):
        assert self.result.filter(pl.col("trans_id") == 100)["hour_of_day"][0] == 10
        assert self.result.filter(pl.col("trans_id") == 200)["hour_of_day"][0] == 3

    def test_day_of_week(self):
        # 2025-03-15 is a Saturday -> weekday=6 in Polars (1=Mon .. 7=Sun)
        # Polars weekday() returns 1..7 (Mon=1 .. Sun=7) then cast to Int32
        val = self.result.filter(pl.col("trans_id") == 100)["day_of_week"][0]
        assert val == 6  # Saturday

    def test_is_night_txn(self):
        # hour < 6 -> 1 ; C2 txn at 03:00 -> 1 ; C1 txns at 10:00+ -> 0
        assert self.result.filter(pl.col("trans_id") == 200)["is_night_txn"][0] == 1
        assert self.result.filter(pl.col("trans_id") == 100)["is_night_txn"][0] == 0

    # ---- Engineered: cross-table ratios ----

    def test_dispute_per_device(self):
        # trans_id 100: disputes=2, tkn_dvc_crd_cnt=2 -> 2/(2+1) = 0.666...
        val = self.result.filter(pl.col("trans_id") == 100)["dispute_per_device"][0]
        assert abs(val - 2.0 / 3.0) < 1e-4

    def test_queued_to_total_ratio(self):
        # trans_id 100: v24_hr_queued=1, v24_hr_trans_cnt=12 -> 1/(12+1)
        val = self.result.filter(pl.col("trans_id") == 100)["queued_to_total_ratio"][0]
        assert abs(val - 1.0 / 13.0) < 1e-4

    # ---- Cross-table interaction features ----

    def test_acct_age_x_amt(self):
        # trans_id 100: acct_age_bucket=0 * log1p(100) = 0
        val = self.result.filter(pl.col("trans_id") == 100)["acct_age_x_amt"][0]
        assert abs(val) < 1e-6

    def test_plastic_age_x_travel(self):
        # trans_id 200: plastic_age_bucket=2 * travel_distance_bucket=3 = 6
        val = self.result.filter(pl.col("trans_id") == 200)["plastic_age_x_travel"][0]
        assert val == 6

    def test_risk_velocity_interaction(self):
        # trans_id 101: high_risk=1 * txn_count_6hr=2 = 2
        val = self.result.filter(pl.col("trans_id") == 101)["risk_velocity_interaction"][0]
        assert val == 2

    def test_devices_per_card_ratio(self):
        # trans_id 100: tkn_dvc_crd_cnt=2, tot_tkn_dvc_cnt=5 -> 2/(5+1) = 0.333...
        val = self.result.filter(pl.col("trans_id") == 100)["devices_per_card_ratio"][0]
        assert abs(val - 2.0 / 6.0) < 1e-4

    # ---- Geographic anomaly ----

    def test_distinct_auth_regions_7d(self):
        # C1 has US, CA, US in 7d window -> 2 distinct regions
        vals = self.result.filter(pl.col("crd_num") == "C1").sort("trans_dt")["distinct_auth_regions_7d"].to_list()
        assert vals[0] == 1  # only US at first txn
        assert vals[1] == 2  # US + CA
        assert vals[2] == 2  # US + CA
