"""Tests for the data loader using cache round-trips (no network)."""

from marketlens.data.loader import _normalise, slice_range
from tests._fixtures import make_prices


def test_normalise_lowercases_and_orders_columns():
    frame = make_prices(n=20, seed=1)
    out = _normalise(frame)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out["volume"].dtype == "int64"


def test_normalise_drops_missing_close():
    frame = make_prices(n=20, seed=2)
    frame.loc[frame.index[5], "close"] = None
    out = _normalise(frame)
    assert len(out) == len(frame) - 1


def test_slice_range_respects_dates():
    frame = make_prices(n=100, seed=3)
    mid = frame.index[50]
    sliced = slice_range(frame, str(mid.date()), None)
    assert sliced.index.min() >= mid
    assert len(sliced) <= len(frame)