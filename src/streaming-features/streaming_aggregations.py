"""
Real-time per-card windowed aggregations (PySpark Structured Streaming).

Reads the live debit-card authorization stream off the Kafka topic backing the
ONLINE feature group `trans_crd_authrztn_online` (written by stream_producer.py),
computes per-card windowed aggregations, and writes the latest aggregate per card
to a new online feature group `card_realtime_aggr_online` (primary key `crd_num`)
so an online inference pipeline can look up a card's current activity profile.

Runs 24x7 as a Hopsworks PYSPARK job. It must run as a deployed Spark job (Kafka
source + Structured Streaming are not supported in the terminal's Spark-Connect
session).

Pipeline
--------
1. `kafka_connector.read_stream(topic=fg._online_topic_name, message_format="avro",
   schema=fg._get_encoded_avro_schema())` -> decoded streaming DataFrame with the
   source FG's columns (this is exactly how hsfs reads online topics internally).
2. `withWatermark(trans_dt)` + tumbling `window(trans_dt, <W>)` grouped by `crd_num`,
   computing velocity / amount / diversity / decline / risk aggregates.
   A *tumbling* window means each card has exactly one active window at a time, so
   the upsert into the online store (keyed by `crd_num`) is deterministic.
3. `fg.insert_stream(out, output_mode="update")` -> avro-encodes and streams each
   updated per-card aggregate to the online store, which upserts by `crd_num`.

These aggregations are the real-time counterpart of the windowed columns in
`trans_card_authrzn_sig_tran_aggr` (queued/decline counts) and the rolling-window
derived features in `compute_fraud_derived_features` (velocity, amount stddev,
distinct merchants/regions). Slow-moving / full-population baselines stay batch
(see compute_batch_features.py).

Usage (as a Hopsworks PYSPARK job)
----------------------------------
    streaming_aggregations.py --window-minutes 60 --watermark-minutes 15

To compute several horizons (e.g. 1h, 6h, 24h), run multiple instances with
different --window-minutes writing to versioned/renamed output FGs.
"""

import argparse
import time

from pyspark.sql.avro.functions import from_avro
from pyspark.sql.functions import (
    avg,
    approx_count_distinct,
    coalesce,
    col,
    count,
    expr,
    lit,
    when,
    window,
)
from pyspark.sql.functions import max as smax
from pyspark.sql.functions import min as smin
from pyspark.sql.functions import stddev as sstddev
from pyspark.sql.functions import sum as ssum

import hopsworks
from hopsworks import build_spark
from hsfs.feature import Feature
from hsfs.core import kafka_engine

SOURCE_FG_NAME = "trans_crd_authrztn_online"
OUTPUT_FG_NAME = "card_realtime_aggr_online"


def output_fg_features():
    """Schema of the per-card real-time aggregation FG."""
    return [
        Feature("crd_num", "string", description="16-digit debit card number (primary key)"),
        Feature("window_end", "timestamp", description="End of the aggregation window (event time)"),
        Feature("window_seconds", "int", description="Length of the aggregation window in seconds"),
        # Velocity
        Feature("txn_cnt", "bigint", description="Transactions on this card in the window"),
        Feature("approved_cnt", "bigint", description="Approved transactions in the window"),
        Feature("declined_cnt", "bigint", description="Declined transactions in the window"),
        Feature("decline_ratio", "double", description="declined_cnt / txn_cnt in the window"),
        Feature("queued_cnt", "bigint", description="Transactions queued for fraud review (queue_flg=Y) in the window"),
        # Amounts
        Feature("amt_sum", "double", description="Total transaction amount in the window"),
        Feature("amt_avg", "double", description="Mean transaction amount in the window"),
        Feature("amt_stddev", "double", description="Std dev of transaction amount in the window (0 if <2 txns)"),
        Feature("amt_max", "double", description="Max transaction amount in the window"),
        Feature("amt_min", "double", description="Min transaction amount in the window"),
        Feature("declined_amt", "double", description="Total declined transaction amount in the window"),
        Feature("cash_vel_sum", "double", description="Sum of 48hr cash auth velocity amounts seen in the window"),
        # Diversity
        Feature("distinct_merchants", "bigint", description="Approx distinct merchants (trans_mrch_num) in the window"),
        Feature("distinct_regions", "bigint", description="Approx distinct auth regions in the window"),
        Feature("distinct_entry_modes", "bigint", description="Approx distinct card entry modes in the window"),
        Feature("max_travel_dist", "double", description="Max cardholder-to-merchant travel distance (mi) in the window"),
        # Risk
        Feature("high_risk_cnt", "bigint", description="Transactions with VAA or Falcon score > 500 in the window"),
        Feature("avg_falcon", "double", description="Mean Falcon fraud score in the window"),
        Feature("max_falcon", "double", description="Max Falcon fraud score in the window"),
        Feature("avg_vaa", "double", description="Mean VAA risk score in the window"),
        Feature("max_vaa", "double", description="Max VAA risk score in the window"),
    ]


def wait_for_source_fg(fs, timeout_s=180):
    """The source online FG is created by the producer. On a cold start the
    streaming job may come up first, so poll until it exists."""
    deadline = time.time() + timeout_s
    while True:
        fg = fs.get_feature_group(SOURCE_FG_NAME, version=1)
        if fg is not None:
            return fg
        if time.time() >= deadline:
            raise RuntimeError(
                f"Source FG '{SOURCE_FG_NAME}' not found after {timeout_s}s. "
                "Start the producer (debitcard_stream_producer) first.")
        print(f"  waiting for '{SOURCE_FG_NAME}' to be created by the producer...")
        time.sleep(10)


def build_stream(spark, fs, args):
    src_fg = wait_for_source_fg(fs)
    topic = src_fg._online_topic_name
    schema = src_fg._get_encoded_avro_schema()
    fg_id = src_fg.id
    print(f"Reading stream from online topic '{topic}', filtering featureGroupId={fg_id}")

    # All online FGs in a project share ONE Kafka topic (<project>_onlinefs); rows
    # are distinguished by the `featureGroupId` Kafka header. We must read raw with
    # headers, keep only this source FG's records, then Avro-decode them with this
    # FG's schema -- otherwise we'd decode other FGs' rows (including our own output)
    # with the wrong schema.
    kafka_cfg = kafka_engine._get_kafka_config(
        src_fg.feature_store_id, {"internal_kafka": True}, engine="spark"
    )
    raw = (
        spark.readStream.format("kafka")
        .options(**kafka_cfg)
        .option("subscribe", topic)
        .option("includeHeaders", "true")
        .load()
    )
    raw = raw.where(
        expr(f"exists(headers, h -> h.key = 'featureGroupId' AND string(h.value) = '{fg_id}')")
    )
    decoded = raw.select(from_avro(col("value"), schema).alias("r")).select("r.*")

    window_dur = f"{args.window_minutes} minutes"
    watermark = f"{args.watermark_minutes} minutes"
    window_seconds = args.window_minutes * 60

    agg = (
        decoded.withWatermark("trans_dt", watermark)
        .groupBy(window(col("trans_dt"), window_dur), col("crd_num"))
        .agg(
            count(lit(1)).alias("txn_cnt"),
            ssum(when(col("dfnse_edge_trans_decsn_typ_code") == "A", 1).otherwise(0)).alias("approved_cnt"),
            ssum(when(col("dfnse_edge_trans_decsn_typ_code") == "D", 1).otherwise(0)).alias("declined_cnt"),
            ssum(when(col("trnsnt_data_queue_flg") == "Y", 1).otherwise(0)).alias("queued_cnt"),
            ssum("trans_amt").alias("amt_sum"),
            avg("trans_amt").alias("amt_avg"),
            sstddev("trans_amt").alias("amt_stddev_raw"),
            smax("trans_amt").alias("amt_max"),
            smin("trans_amt").alias("amt_min"),
            ssum(when(col("dfnse_edge_trans_decsn_typ_code") == "D", col("trans_amt")).otherwise(0.0)).alias("declined_amt"),
            ssum("v48_hr_csh_auth_vlcty_amt").alias("cash_vel_sum"),
            approx_count_distinct("trans_mrch_num").alias("distinct_merchants"),
            approx_count_distinct("auth_rgn_id").alias("distinct_regions"),
            approx_count_distinct("dcfm_drvd_trans_entry_typ_code").alias("distinct_entry_modes"),
            smax("mrch_zip_cd_trvl_distance").alias("max_travel_dist"),
            ssum(when((col("trans_curr_frd_falcon_scr") > 500) | (col("vaa_adv_auth_risk_scr") > 500), 1).otherwise(0)).alias("high_risk_cnt"),
            avg("trans_curr_frd_falcon_scr").alias("avg_falcon"),
            smax("trans_curr_frd_falcon_scr").alias("max_falcon"),
            avg("vaa_adv_auth_risk_scr").alias("avg_vaa"),
            smax("vaa_adv_auth_risk_scr").alias("max_vaa"),
        )
    )

    out = agg.select(
        col("crd_num"),
        col("window.end").alias("window_end"),
        lit(window_seconds).cast("int").alias("window_seconds"),
        col("txn_cnt"),
        col("approved_cnt"),
        col("declined_cnt"),
        (col("declined_cnt") / col("txn_cnt")).alias("decline_ratio"),
        col("queued_cnt"),
        col("amt_sum"),
        col("amt_avg"),
        coalesce(col("amt_stddev_raw"), lit(0.0)).alias("amt_stddev"),
        col("amt_max"),
        col("amt_min"),
        col("declined_amt"),
        col("cash_vel_sum"),
        col("distinct_merchants"),
        col("distinct_regions"),
        col("distinct_entry_modes"),
        coalesce(col("max_travel_dist"), lit(0.0)).alias("max_travel_dist"),
        col("high_risk_cnt"),
        col("avg_falcon"),
        col("max_falcon").cast("double").alias("max_falcon"),
        col("avg_vaa"),
        col("max_vaa"),
    )
    return src_fg, out


def main():
    p = argparse.ArgumentParser(description="Real-time per-card windowed aggregations")
    p.add_argument("--window-minutes", type=int, default=60,
                   help="Tumbling window length in minutes. Default 60 (1 hour).")
    p.add_argument("--watermark-minutes", type=int, default=15,
                   help="Allowed lateness watermark in minutes. Default 15.")
    args = p.parse_args()

    spark = build_spark("debitcard_streaming_aggr")
    # This stream is low-volume (~10 rows/s). The Spark default of 200 shuffle
    # partitions creates ~200 near-empty tasks AND 200 state-store partitions that
    # are committed every micro-batch (~10s of commitTime), driving batch latency
    # to ~19s on a single executor core. Match partitions to the data volume / one
    # core so the stateful aggregation commits a handful of partitions instead.
    # NOTE: a stateful query pins this count in its checkpoint, so the checkpoint
    # dir below is versioned (_p4) to let the new value take effect on restart.
    spark.conf.set("spark.sql.shuffle.partitions", "4")
    project = hopsworks.login()
    fs = project.get_feature_store()
    print(f"Project: {project.name}  Feature store: {fs.name}  "
          f"shuffle.partitions={spark.conf.get('spark.sql.shuffle.partitions')}")

    src_fg, out = build_stream(spark, fs, args)

    out_fg = fs.get_or_create_feature_group(
        name=OUTPUT_FG_NAME,
        version=1,
        description="Real-time per-card windowed aggregations (velocity, amount, "
                    "diversity, decline, risk) computed by the Structured Streaming "
                    f"job over a {args.window_minutes}-minute tumbling window. Keyed by "
                    "crd_num for online lookup at inference time.",
        primary_key=["crd_num"],
        event_time="window_end",
        features=output_fg_features(),
        online_enabled=True,
        stream=True,
        statistics_config=False,
        parents=[src_fg],
    )

    # _p4 marks the 4-shuffle-partition layout; a fresh checkpoint is required
    # because the prior run committed state with 200 partitions.
    ckpt = f"/Projects/{project.name}/Resources/{OUTPUT_FG_NAME}_v1_p4_checkpoint"
    print(f"Starting streaming query (window={args.window_minutes}m, "
          f"watermark={args.watermark_minutes}m). Checkpoint: {ckpt}")

    query = out_fg.insert_stream(
        out,
        query_name="card_realtime_aggr",
        output_mode="update",
        checkpoint_dir=ckpt,
        await_termination=True,
    )
    # await_termination=True keeps the 24x7 job alive; query is returned for control.
    return query


if __name__ == "__main__":
    main()
