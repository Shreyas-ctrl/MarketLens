"""Tests for the rule-based strategy signal generation."""

import numpy as np
import pandas as pd

from marketlens.analysis.strategies import (
    rsi_mean_reversion,
    sma_crossover,
    trend_following,
)


def _frame(closes):
    n = len(closes)
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": pd.Series(closes, dtype=float),
            "volume": np.full(n, 1_000_000),
        }
    )


def test_sma_crossover_buys_after_sustained_jump():
    # 60 flat days then a sustained ramp higher -> SMA20 climbs above SMA50.
    closes = np.concatenate([np.full(60, 100.0), np.linspace(100.0, 200.0, 100)])
    pos = sma_crossover(_frame(closes), sma_fast=20, sma_slow=50)
    assert pos.iloc[:60].sum() == 0  # flat before the ramp (MAs are equal)
    assert (pos == 1).any()
    assert pos.iloc[-1] == 1  # still long at the end of the up-move


def test_sma_crossover_exits_after_sustained_drop():
    # First an up-ramp (long), then a sustained down-ramp (exit).
    closes = np.concatenate([np.linspace(100.0, 140.0, 40), np.linspace(140.0, 100.0, 90)])
    pos = sma_crossover(_frame(closes), sma_fast=20, sma_slow=50)
    assert (pos == 1).any()
    assert pos.iloc[-1] == 0  # fast MA crossed back below the slow MA


def test_sma_crossover_flat_in_early_nan_zone():
    closes = np.full(40, 100.0)
    pos = sma_crossover(_frame(closes), sma_fast=20, sma_slow=50)
    assert (pos == 0).all()  # insufficient history -> flat


def test_rsi_reversion_enters_on_oversold_crash():
    closes = np.linspace(100.0, 60.0, 90)  # steady decline lowers RSI well below 30
    pos = rsi_mean_reversion(_frame(closes), rsi_buy_threshold=30.0, rsi_exit_threshold=55.0)
    assert (pos == 1).any()  # entered when RSI < 30


def test_rsi_reversion_stays_flat_on_strength():
    closes = np.linspace(60.0, 120.0, 90)  # steady climb drives RSI high
    pos = rsi_mean_reversion(_frame(closes), rsi_buy_threshold=30.0, rsi_exit_threshold=55.0)
    assert (pos == 0).all()


def test_rsi_reversion_cycle_buy_then_exit():
    closes = np.concatenate(
        [
            np.linspace(100.0, 55.0, 60),   # crash -> RSI below 30
            np.linspace(55.0, 160.0, 90),   # rebound -> RSI above 55
        ]
    )
    pos = rsi_mean_reversion(_frame(closes), rsi_buy_threshold=30.0, rsi_exit_threshold=55.0)
    assert pos.iloc[0] == 0
    assert (pos == 1).any()
    # RSI climbs back above the exit threshold on the long rebound.
    assert pos.iloc[-1] == 0


def test_trend_following_requires_confirmation():
    closes = np.concatenate([np.full(60, 100.0), np.linspace(100.0, 200.0, 100)])
    pos = trend_following(_frame(closes), sma_fast=20, sma_slow=50)
    assert (pos == 1).any()
    assert pos.iloc[-1] == 1


def test_trend_following_flat_in_downtrend():
    closes = np.linspace(120.0, 90.0, 120)
    pos = trend_following(_frame(closes), sma_fast=20, sma_slow=50)
    assert (pos == 0).all()