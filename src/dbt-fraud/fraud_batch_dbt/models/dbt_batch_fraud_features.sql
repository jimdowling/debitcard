with transactions as (
    select
        trans_id,
        crd_num,
        trans_dt,
        trans_amt,
        vaa_adv_auth_risk_scr,
        trans_curr_frd_falcon_scr,
        trans_mrch_num,
        auth_rgn_id,
        trans_auth_ntwrk_id,
        mrch_zip_cd_trvl_distance,
        v48_hr_csh_auth_vlcty_amt,
        cvv2_vldn_output_code,
        dcfm_drvd_trans_entry_typ_code,
        dfnse_edge_trans_decsn_typ_code,
        trnsnt_data_queue_flg
    from {{ source('debitcard', 'transactions') }}
),

transaction_labels as (
    select
        crd_num,
        trans_dt,
        max(drvd_trans_frd_ind) as fraud_flag
    from {{ source('debitcard', 'transaction_labels') }}
    group by crd_num, trans_dt
),

daily as (
    select
        t.crd_num,
        date(t.trans_dt) as feature_date,
        max(t.trans_dt) as feature_ts,
        cast(count(*) as bigint) as txn_count,
        sum(t.trans_amt) as total_amount,
        avg(t.trans_amt) as avg_amount,
        max(t.trans_amt) as max_amount,
        coalesce(stddev_pop(t.trans_amt), 0.0) as amount_stddev,
        cast(count_if(t.dfnse_edge_trans_decsn_typ_code = 'D') as bigint) as declined_count,
        cast(count_if(t.trnsnt_data_queue_flg = 'Y') as bigint) as review_count,
        cast(count_if(t.vaa_adv_auth_risk_scr > 500 or t.trans_curr_frd_falcon_scr > 500) as bigint) as high_risk_count,
        cast(count_if(t.cvv2_vldn_output_code = 'N') as bigint) as cvv_failure_count,
        cast(count_if(t.dcfm_drvd_trans_entry_typ_code in ('09', '80', '81')) as bigint) as ecommerce_or_token_count,
        cast(approx_distinct(t.trans_mrch_num) as bigint) as distinct_merchants,
        cast(approx_distinct(t.auth_rgn_id) as bigint) as distinct_regions,
        cast(approx_distinct(t.trans_auth_ntwrk_id) as bigint) as distinct_networks,
        avg(t.mrch_zip_cd_trvl_distance) as avg_travel_distance,
        max(t.mrch_zip_cd_trvl_distance) as max_travel_distance,
        max(t.v48_hr_csh_auth_vlcty_amt) as max_cash_velocity_amount,
        avg(t.vaa_adv_auth_risk_scr) as avg_vaa_risk_score,
        avg(cast(t.trans_curr_frd_falcon_scr as double)) as avg_falcon_risk_score,
        cast(count_if(coalesce(l.fraud_flag, 0) = 1) as bigint) as fraud_count,
        cast(max(coalesce(l.fraud_flag, 0)) as integer) as day_fraud_flag
    from transactions t
    left join transaction_labels l
        on t.crd_num = l.crd_num
       and t.trans_dt = l.trans_dt
    group by t.crd_num, date(t.trans_dt)
),

rolling as (
    select
        *,
        sum(txn_count) over card_7_active_days as txn_count_7_active_days,
        sum(total_amount) over card_7_active_days as total_amount_7_active_days,
        avg(total_amount) over card_30_active_days as avg_daily_amount_30_active_days,
        sum(fraud_count) over card_30_active_days as fraud_count_30_active_days,
        lead(day_fraud_flag) over (partition by crd_num order by feature_date) as fraud_next_active_day
    from daily
    window
        card_7_active_days as (
            partition by crd_num order by feature_date rows between 6 preceding and current row
        ),
        card_30_active_days as (
            partition by crd_num order by feature_date rows between 29 preceding and current row
        )
)

select
    concat(crd_num, '|', cast(feature_date as varchar)) as batch_feature_id,
    crd_num,
    feature_date,
    feature_ts,
    cast(day_of_week(feature_date) as integer) as day_of_week,
    cast(case when day_of_week(feature_date) in (6, 7) then 1 else 0 end as integer) as is_weekend,
    txn_count,
    total_amount,
    avg_amount,
    max_amount,
    amount_stddev,
    declined_count,
    cast(declined_count as double) / nullif(cast(txn_count as double), 0.0) as decline_ratio,
    review_count,
    high_risk_count,
    cast(high_risk_count as double) / nullif(cast(txn_count as double), 0.0) as high_risk_ratio,
    cvv_failure_count,
    ecommerce_or_token_count,
    distinct_merchants,
    distinct_regions,
    distinct_networks,
    avg_travel_distance,
    max_travel_distance,
    max_cash_velocity_amount,
    avg_vaa_risk_score,
    avg_falcon_risk_score,
    txn_count_7_active_days,
    total_amount_7_active_days,
    avg_daily_amount_30_active_days,
    total_amount / nullif(avg_daily_amount_30_active_days, 0.0) as amount_to_30_active_day_avg,
    fraud_count_30_active_days,
    fraud_next_active_day
from rolling
