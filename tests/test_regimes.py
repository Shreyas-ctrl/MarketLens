"""Tests for the deterministic market-regime classifier."""

import numpy as np
import pandas as pd
import pytest

from marketlens.analysis.regimes import (
    BEARISH,
    BULLISH,
    HIGH_VOL,
    SIDEWAYS,
    classify_regime,
    regime_summary,
)
from tests._fixtures import make_prices, make_trend


def test_bullish_dominates_uptrend():
    frame = make_trend("up", n=250)
    labels = classify_regime(frame)
    assert BULLISH in set(labels.values)
    assert (labels == BULLISH).mean() > 0.7


def test_bearish_dominates_downtrend():
    frame = make_trend("down", n=250)
    labels = classify_regime(frame)
    assert BEARISH in set(labels.values)
    assert (labels == BEARISH).mean() > 0.7


def test_sideways_when_range_bound():
    rng = np.random.default_rng(3)
    closes = 100.0 + rng.normal(0, 0.3, 150)
    frame = pd.DataFrame(
        {"open": closes, "high": closes + 1, "low": closes - 1, "close": closes,
         "volume": rng.integers(1_000_000, 4_000_000, 150)}
    )
    labels = classify_regime(frame)
    assert (labels == SIDEWAYS).mean() > 0.4


def test_high_volatility_appears_on_spike():
    closes = np.concatenate([np.full(60, 100.0), np.array([100.0, 130.0, 96.0, 118.0, 99.0])])
    closes = np.concatenate([closes, np.full(35, 99.0)])
    frame = pd.DataFrame({"close": closes})
    labels = classify_regime(frame)
    assert HIGH_VOL in set(labels.values)


def test_zero_volatility_series_classifies_sideways():
    closes = np.full(120, 100.0)
    frame = pd.DataFrame({"close": closes})
    labels = classify_regime(frame)
    assert not labels.empty
    assert set(labels.unique()) <= {SIDEWAYS}


def test_regime_summary_sums_to_one():
    frame = make_trend("up", n=250)
    labels = classify_regime(frame)
    rets = pd.Series(frame["close"]).pct_change().dropna()
    summary = regime_summary(labels, rets)
    assert summary["pct_time"].sum() == pytest.approx(1.0)
    assert set(summary.columns) >= {"regime", "days", "pct_time", "ann_vol"}


def test_regime_summary_overlaps_index():
    frame = make_prices(n=120, seed=2)
    labels = classify_regime(frame)
    rets = frame["close"].pct_change().dropna()
    summary = regime_summary(labels, rets)
    total_days = int(summary["days"].sum())
    # labels only cover days where the slow MA is defined
    assert total_days <= len(labels)