"""Tests for the technical indicator implementations."""

import numpy as np
import pandas as pd
import pytest

from marketlens.analysis.indicators import (
    compute_indicators,
    ema,
    macd,
    rsi,
    sma,
    support_resistance,
)
from tests._fixtures import make_prices


def test_sma_matches_manual_mean():
    close = pd.Series(np.arange(1.0, 31.0))
    out = sma(close, window=10)
    manual = close.rolling(10).mean()
    pd.testing.assert_series_equal(out.dropna(), manual.dropna())


def test_sma_leads_to_nan_before_window():
    close = pd.Series(np.arange(1.0, 30.0))
    out = sma(close, window=20)
    assert out.iloc[:19].isna().all()
    assert out.iloc[19] == pytest.approx(close.iloc[:20].mean())


def test_ema_is_bounded_by_price_range():
    frame = make_prices(n=120, seed=11)
    e = ema(frame["close"], period=20)
    assert (e.dropna() >= frame["close"].min()).all()
    assert (e.dropna() <= frame["close"].max()).all()


def test_rsi_bounded_between_zero_and_100():
    frame = make_prices(n=150, seed=12)
    r = rsi(frame["close"], period=14)
    assert r.dropna().min() >= 0.0
    assert r.dropna().max() <= 100.0


def test_rsi_is_100_on_monotonic_up():
    close = pd.Series(np.cumsum(np.full(50, 1.0)) + 100.0)
    r = rsi(close, period=14)
    assert r.dropna().max() == pytest.approx(100.0)


def test_rsi_near_zero_on_monotonic_down():
    close = pd.Series(100.0 - np.cumsum(np.full(50, 1.0)))
    r = rsi(close, period=14)
    assert r.dropna().min() == pytest.approx(0.0)


def test_macd_is_zero_on_constant_prices():
    close = pd.Series(np.full(60, 100.0))
    m = macd(close)
    assert m["macd"].dropna().abs().max() == pytest.approx(0.0)
    assert m["macd_signal"].dropna().abs().max() == pytest.approx(0.0)


def test_macd_momentum_direction():
    # Rising prices -> short EMA above long EMA -> positive MACD line.
    close = pd.Series(np.cumsum(np.linspace(0, 2, 80)) + 100.0)
    m = macd(close)
    assert m["macd"].iloc[-1] > 0


def test_support_resistance_windows():
    frame = make_prices(n=100, seed=5)
    sr = support_resistance(frame["close"], window=20)
    valid = sr.dropna()
    assert len(valid) == 81
    assert (valid["support"] <= frame["close"].iloc[-81:].max()).all()
    assert (valid["resistance"] >= frame["close"].iloc[-81:].min()).all()


def test_compute_indicators_shape():
    frame = make_prices(n=120, seed=8)
    out = compute_indicators(frame)
    expected = {
        "sma_fast",
        "sma_slow",
        "ema_fast",
        "rsi",
        "macd",
        "macd_signal",
        "macd_hist",
        "rolling_vol",
        "support",
        "resistance",
    }
    assert expected <= set(out.columns)
    assert len(out) == len(frame)