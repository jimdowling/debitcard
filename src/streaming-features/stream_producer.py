"""
Real-time transaction producer for debit card fraud detection.

Continuously generates ~`--rate` debit card authorizations per second and writes
them to the ONLINE feature group `trans_crd_authrztn_online` (a streaming/online
version of the batch `trans_crd_authrztn` FG). Designed to run 24x7 as a Hopsworks
PYTHON job.

Design notes
------------
* Reuses the existing synthetic generators in `synth_utils.py` and the exact
  `trans_crd_authrztn` schema declared in `generate_synth_data.get_feature_group_configs()`
  -- no schema is duplicated here.
* A *fixed* card/merchant universe is built once at startup so the same cards recur
  across ticks; this makes the downstream windowed (per-card) aggregations meaningful.
* `trans_id` is overridden with a globally-monotonic counter seeded from wall-clock
  time so ids never collide across ticks or process restarts (the generator itself
  restarts ids at 1 every call).
* `trans_dt` is stamped to "now" (jittered over the trailing second) rather than the
  generator's hard-coded historical 2026-03-31 reference, so event-time is current
  for the streaming watermark.
* Writes go through `fg.multi_part_insert()` -- efficient for many small batches and,
  by construction, never starts an offline materialization Spark job
  (see `FeatureGroupWriter.insert`, which forces `start_offline_materialization=False`).

Usage
-----
    python3 stream_producer.py                      # 5 tx/s forever
    python3 stream_producer.py --rate 20            # 20 tx/s
    python3 stream_producer.py --duration-secs 60   # run for 60s then stop
    python3 stream_producer.py --dry-run            # 3 ticks, print samples, no writes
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
import time

import numpy as np
import polars as pl

# Reuse the canonical schema (Feature list + pk/event_time) from the batch generator.
from generate_synth_data import get_feature_group_configs

# Reuse the entity-pool builders, sampler, transaction generator, and fraud overlay
# machinery from the batch pipeline.
from synth_utils import (
    _apply_amount_anomaly,
    _apply_card_testing,
    _apply_geo_inconsistency,
    _apply_high_decline_ratio,
    _apply_merchant_anomaly,
    _apply_odd_hour,
    _apply_universal_fraud_signature,
    _apply_velocity_spike,
    _make_empty_overlay,
    generate_card_pool,
    generate_merchant_names,
    generate_processor_ids,
    generate_token_requestor_ids,
    generate_trans_crd_authrztn,
    generate_wallet_ids,
    power_law_indices,
)

ONLINE_FG_NAME = "trans_crd_authrztn_online"

# Fraud schemes that work on a single card's block of rows within one tick.
_SCHEME_FNS = [
    _apply_velocity_spike,
    _apply_card_testing,
    _apply_geo_inconsistency,
    _apply_merchant_anomaly,
    _apply_amount_anomaly,
    _apply_odd_hour,
    _apply_high_decline_ratio,
]

# Mean fraud-burst size; used to convert the target fraud fraction into a per-tick
# burst probability.
_MEAN_BURST = 4.5


def build_universe(n_cards: int, rng: np.random.Generator) -> dict:
    """Build a fixed entity universe once. Cards recur across ticks so the
    per-card streaming aggregations accumulate real history."""
    return {
        "card_pool": generate_card_pool(n_cards, rng),
        "merchant_names": generate_merchant_names(min(5_000, n_cards), rng),
        "processor_ids": generate_processor_ids(50, rng),
        "wallet_ids": generate_wallet_ids(min(20_000, n_cards * 4)),
        "token_requestor_ids": generate_token_requestor_ids(30),
    }


def _now_timestamps(n: int, rng: np.random.Generator) -> np.ndarray:
    """n event-times stamped to ~now, jittered across the trailing second."""
    now_us = int(time.time() * 1_000_000)
    offsets = rng.integers(0, 1_000_000, size=n)
    return (now_us - offsets).astype("datetime64[us]")


def _maybe_fraud_overlay(crd_nums: np.ndarray, n: int, fraud_rate: float,
                         rng: np.random.Generator):
    """With probability calibrated to `fraud_rate`, turn the first K rows of this
    tick into a single-card fraud burst and return a populated overlay; else None.

    Forcing one card into a contiguous block of K>=3 rows satisfies the scheme
    appliers (which assume a multi-transaction sequence per card) and produces a
    real velocity burst that the streaming aggregator will see in one window.
    """
    burst_prob = float(np.clip(fraud_rate * n / _MEAN_BURST, 0.0, 1.0))
    if rng.random() >= burst_prob or n < 3:
        return None

    k = int(min(rng.integers(3, 7), n))
    # Pin the first k rows to one (randomly chosen) card.
    crd_nums[:k] = crd_nums[0]

    overlay = _make_empty_overlay(n)
    scheme_fn = _SCHEME_FNS[rng.integers(0, len(_SCHEME_FNS))]
    # Scheme appliers mutate a timestamp array for clustering; pass a throwaway one
    # so event-time (set later to "now") stays decoupled from the overlay.
    dummy_dts = _now_timestamps(n, rng)
    scheme_fn(np.arange(k), dummy_dts, overlay, rng)

    # All burst rows carry signal; layer the universal multi-dimensional signature.
    overlay["signal_mask"][:] = overlay["is_fraud"]
    _apply_universal_fraud_signature(overlay, rng)
    return overlay


def generate_tick(universe: dict, n: int, fraud_rate: float,
                  rng: np.random.Generator, trans_id_start: int) -> pl.DataFrame:
    """Generate one tick's worth (`n` rows) of transactions stamped to now."""
    cp = universe["card_pool"]
    crd_nums = cp[power_law_indices(rng, len(cp), n)].copy()

    overlay = _maybe_fraud_overlay(crd_nums, n, fraud_rate, rng)
    trans_dts = _now_timestamps(n, rng)

    df = generate_trans_crd_authrztn(
        n,
        universe["card_pool"],
        universe["merchant_names"],
        universe["processor_ids"],
        universe["wallet_ids"],
        universe["token_requestor_ids"],
        rng,
        shared_crd_nums=crd_nums,
        shared_trans_dts=trans_dts,
        fraud_overlay=overlay,
    )

    # Override the generator's per-call 1..n trans_id with a global monotonic range.
    df = df.with_columns(
        pl.Series("trans_id", np.arange(trans_id_start, trans_id_start + n, dtype=np.int64))
    )
    return df


def _connect():
    """(Re)login to Hopsworks and (re)acquire the online FG + a fresh multi-part
    writer. Used both on startup and to recover from transient Kafka/metadata
    failures or to proactively refresh a long-lived connection."""
    import hopsworks

    project = hopsworks.login()
    fs = project.get_feature_store()
    cfg = get_feature_group_configs()["trans_crd_authrztn"]
    fg = fs.get_or_create_feature_group(
        name=ONLINE_FG_NAME,
        version=1,
        description="Real-time debit card authorizations (online/streaming source). "
                    "Same schema as trans_crd_authrztn; fed ~5 tx/s by stream_producer.py.",
        primary_key=cfg["primary_key"],
        event_time=cfg["event_time"],
        features=cfg["features"],
        online_enabled=True,
        stream=True,
        statistics_config=False,
    )
    writer = fg.multi_part_insert()  # FeatureGroupWriter; never starts materialization
    return project, fs, fg, writer


def _reconnect(fg):
    """Best-effort finalize of the current multi-part writer, then a clean
    reconnect. Returns the new (project, fs, fg, writer)."""
    try:
        if fg is not None:
            fg.finalize_multi_part_insert()
    except Exception as fe:  # noqa: BLE001
        print(f"  (ignored finalize error during reconnect: {type(fe).__name__})")
    return _connect()


def run(args):
    rng = np.random.default_rng(args.seed)
    print(f"Building fixed entity universe ({args.cards:,} cards)...")
    universe = build_universe(args.cards, rng)

    # Globally-unique, monotonic trans_id seed (epoch-ms * 1000 leaves head-room).
    trans_id = int(time.time() * 1000) * 1000

    if args.dry_run:
        print("\n--dry-run: generating 3 ticks, no Hopsworks writes.\n")
        seen_ids = set()
        for t in range(3):
            df = generate_tick(universe, args.rate, args.fraud_rate, rng, trans_id)
            trans_id += args.rate
            ids = df["trans_id"].to_list()
            assert not (seen_ids & set(ids)), "trans_id collision across ticks!"
            seen_ids.update(ids)
            dts = df["trans_dt"]
            print(f"tick {t}: shape={df.shape} "
                  f"trans_id=[{min(ids)}..{max(ids)}] "
                  f"trans_dt=[{dts.min()} .. {dts.max()}]")
        print(f"\nUnique trans_id across 3 ticks: {len(seen_ids)} (expected {3 * args.rate})")
        print("\nSample rows (first tick, selected cols):")
        cols = ["trans_id", "crd_num", "trans_dt", "trans_amt",
                "vaa_adv_auth_risk_scr", "trans_curr_frd_falcon_scr", "auth_rgn_id"]
        print(df.select(cols).head(5))
        return

    print("Connecting to Hopsworks...")
    project, fs, fg, writer = _connect()
    print(f"  Project: {project.name}  Feature store: {fs.name}")
    print(f"  Feature group '{ONLINE_FG_NAME}' ready. Online topic: {fg._online_topic_name}")

    interval = 1.0  # one tick per second; each tick emits `rate` rows
    deadline = time.time() + args.duration_secs if args.duration_secs > 0 else None
    relogin_interval = args.relogin_mins * 60
    total_rows = 0
    total_ticks = 0
    dropped_ticks = 0
    started = time.time()
    last_log = started
    last_relogin = started

    print(f"Producing ~{args.rate} tx/s into '{ONLINE_FG_NAME}' "
          f"(fraud_rate={args.fraud_rate}, duration={'forever' if deadline is None else f'{args.duration_secs}s'}, "
          f"relogin every {args.relogin_mins}m, max_retries={args.max_retries})...")

    while deadline is None or time.time() < deadline:
        tick_start = time.time()

        # Proactive periodic reconnect to refresh a long-lived Kafka/API connection
        # before it goes stale (the root cause of the earlier ~1h transport failure).
        if time.time() - last_relogin >= relogin_interval:
            print(f"  [{time.time() - started:6.0f}s] proactive re-login (refresh connection)...")
            project, fs, fg, writer = _reconnect(fg)
            last_relogin = time.time()

        df = generate_tick(universe, args.rate, args.fraud_rate, rng, trans_id)
        trans_id += args.rate

        # Insert with retry + backoff; rebuild the connection/writer on failure so a
        # transient Kafka/metadata blip cannot kill a 24x7 producer.
        inserted = False
        for attempt in range(args.max_retries):
            try:
                writer.insert(df)
                inserted = True
                break
            except Exception as e:  # noqa: BLE001
                backoff = min(2 ** attempt, 30)
                print(f"  insert failed (attempt {attempt + 1}/{args.max_retries}): "
                      f"{type(e).__name__}: {str(e)[:120]} -> reconnecting in {backoff}s")
                time.sleep(backoff)
                try:
                    project, fs, fg, writer = _reconnect(fg)
                    last_relogin = time.time()
                except Exception as ce:  # noqa: BLE001
                    print(f"  reconnect failed: {type(ce).__name__}: {str(ce)[:120]}")

        if inserted:
            total_rows += args.rate
            total_ticks += 1
        else:
            # Give up on this tick's rows rather than crash; keep the job alive.
            dropped_ticks += 1
            print(f"  WARNING: dropped tick after {args.max_retries} failed attempts "
                  f"(total dropped: {dropped_ticks}).")

        now = time.time()
        if now - last_log >= 10.0:
            elapsed = now - started
            print(f"  [{elapsed:6.0f}s] ticks={total_ticks} rows={total_rows:,} "
                  f"avg={total_rows / elapsed:.1f} rows/s dropped={dropped_ticks}")
            last_log = now

        # Pace to hold ~1 tick/sec.
        sleep_for = interval - (time.time() - tick_start)
        if sleep_for > 0:
            time.sleep(sleep_for)

    try:
        fg.finalize_multi_part_insert()
    except Exception as fe:  # noqa: BLE001
        print(f"  (ignored finalize error during shutdown: {type(fe).__name__})")

    elapsed = time.time() - started
    print(f"\nDone. Wrote {total_rows:,} rows in {total_ticks} ticks "
          f"({total_rows / elapsed:.1f} rows/s, {dropped_ticks} dropped) to '{ONLINE_FG_NAME}'.")
    print("No materialization job was triggered (online-only by design).")


def main():
    p = argparse.ArgumentParser(description="Real-time debit card transaction producer")
    p.add_argument("--rate", type=int, default=5,
                   help="Transactions per second (rows per 1s tick). Default 5.")
    p.add_argument("--fraud-rate", type=float, default=0.02,
                   help="Target fraction of transactions that are fraud. Default 0.02.")
    p.add_argument("--duration-secs", type=int, default=0,
                   help="Stop after this many seconds. 0 = run forever (default).")
    p.add_argument("--cards", type=int, default=5_000,
                   help="Size of the fixed card universe. Default 5000.")
    p.add_argument("--seed", type=int, default=42, help="Random seed. Default 42.")
    p.add_argument("--relogin-mins", type=int, default=30,
                   help="Proactively re-login / refresh the connection every N minutes. Default 30.")
    p.add_argument("--max-retries", type=int, default=5,
                   help="Per-tick insert retries (with backoff + reconnect) before dropping the tick. Default 5.")
    p.add_argument("--dry-run", action="store_true",
                   help="Generate 3 ticks and print samples; no Hopsworks connection/writes.")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
