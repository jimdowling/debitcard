"""
Unit tests for the pure entity-pool / sampling helpers in synth_utils.

These functions underpin both the batch synthetic-data generator and the
real-time producer, so their invariants (shape, format, value ranges,
determinism under a fixed seed) are worth pinning down.

Run with:  pytest tests/test_synth_utils.py -v
"""

import datetime

import numpy as np
import pytest

from synth_utils import (
    generate_acct_pool,
    generate_card_pool,
    power_law_indices,
    random_timestamps,
    weighted_choice,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


def test_generate_card_pool_shape_and_format(rng):
    cards = generate_card_pool(1000, rng)
    assert len(cards) == 1000
    # All card numbers are 16 characters long...
    assert all(len(c) == 16 for c in cards)
    # ...all digits, and Visa-style (leading '4').
    assert all(c.isdigit() and c.startswith("4") for c in cards)


def test_generate_acct_pool_is_unique_and_formatted(rng):
    accts = generate_acct_pool(500, rng)
    assert len(accts) == 500
    assert len(set(accts)) == 500  # unique
    assert accts[0] == "ACCT00000001"
    assert accts[-1] == "ACCT00000500"


def test_power_law_indices_in_range_and_skewed(rng):
    pool_size, n = 100, 50_000
    idx = power_law_indices(rng, pool_size, n)
    assert idx.shape == (n,)
    assert idx.min() >= 0 and idx.max() < pool_size
    # Power law => low indices (popular items) drawn far more than high ones.
    assert (idx < 10).sum() > (idx >= 90).sum()


def test_weighted_choice_only_returns_known_choices(rng):
    choices = ["A", "P", "D"]
    out = weighted_choice(rng, choices, [0.95, 0.04, 0.01], 10_000)
    assert out.shape == (10_000,)
    assert set(np.unique(out)).issubset(set(choices))
    # The dominant weight should dominate the sample.
    assert (out == "A").mean() > 0.85


def test_random_timestamps_within_window(rng):
    n, days_back = 5_000, 365
    ts = random_timestamps(rng, n, days_back=days_back)
    assert ts.shape == (n,)
    assert ts.dtype == np.dtype("datetime64[us]")
    now = np.datetime64(datetime.datetime(2026, 3, 31), "us")
    start = now - np.timedelta64(days_back, "D")
    # Hour re-rolling can push a sample slightly past "now"; allow a 1-day pad.
    assert ts.min() >= start - np.timedelta64(1, "D")
    assert ts.max() <= now + np.timedelta64(1, "D")


def test_generators_are_deterministic_under_fixed_seed():
    a = generate_card_pool(100, np.random.default_rng(7))
    b = generate_card_pool(100, np.random.default_rng(7))
    assert np.array_equal(a, b)
