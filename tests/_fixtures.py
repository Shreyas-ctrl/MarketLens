"""Shared fixtures: deterministic synthetic price data for the unit tests.

Using synthetic data keeps every test offline, fast, and reproducible. The
generator produces realistic OHLCV-ish series via geometric Brownian motion
with a fixed seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_prices(
    n: int = 300,
    start: float = 100.0,
    drift: float = 0.0002,
    vol: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """Synthetic daily close prices following a geometric random walk."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    shocks = rng.normal(drift, vol, size=n)
    closes = start * np.exp(np.cumsum(shocks))
    closes = np.clip(closes, 1.0, None)
    volume = rng.integers(1_000_000, 5_000_000, size=n)
    ohlc = pd.DataFrame(
        {
            "open": closes * (1 + rng.normal(0, 0.002, n)),
            "high": closes * (1 + np.abs(rng.normal(0, 0.003, n))),
            "low": closes * (1 - np.abs(rng.normal(0, 0.003, n))),
            "close": closes,
            "volume": volume,
        },
        index=dates,
    )
    return ohlc[["open", "high", "low", "close", "volume"]]


def make_trend(direction: str, n: int = 200, seed: int = 7) -> pd.DataFrame:
    """A strongly trending series (up/down) for regime tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    sign = 1.0 if direction == "up" else -1.0
    closes = 100.0 * np.exp(np.cumsum(rng.normal(sign * 0.003, 0.004, size=n)))
    return pd.DataFrame(
        {"open": closes, "high": closes * 1.01, "low": closes * 0.99, "close": closes,
         "volume": rng.integers(1_000_000, 4_000_000, size=n)},
        index=dates,
    )