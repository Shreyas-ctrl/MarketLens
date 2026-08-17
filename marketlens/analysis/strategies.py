"""Rule-based educational trading strategies.

Each strategy returns a *target position* series (0 = flat, 1 = long) aligned
to the input frame's index. Signals are computed from data available **at the
close of day t**. The backtester deliberately shifts positions by one day so a
signal generated on day t is first applied to day t+1's return — this is the
mechanism that prevents look-ahead bias.

The strategies are intentionally simple and are labelled in the UI as
educational simulations, NOT recommendations.

* **sma_crossover**       - long while SMA(fast) > SMA(slow); flat otherwise.
* **rsi_mean_reversion**  - buy when RSI < buy threshold (oversold), exit when
  RSI > exit threshold.
* **trend_following**     - long only during a confirmed uptrend: close above
  the slow SMA AND fast SMA above the slow SMA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import ema, rsi, sma

STRATEGY_NAMES = {
    "sma_crossover": "A - SMA Crossover",
    "rsi_mean_reversion": "B - RSI Mean Reversion",
    "trend_following": "C - Trend Following",
}


def sma_crossover(
    frame: pd.DataFrame, *, sma_fast: int = 20, sma_slow: int = 50
) -> pd.Series:
    """Long while the fast SMA is above the slow SMA, flat otherwise."""
    fast = sma(frame["close"], sma_fast)
    slow = sma(frame["close"], sma_slow)
    position = (fast > slow).astype(int)
    position[np.isnan(fast) | np.isnan(slow)] = 0
    return position


def rsi_mean_reversion(
    frame: pd.DataFrame,
    *,
    rsi_period: int = 14,
    rsi_buy_threshold: float = 30.0,
    rsi_exit_threshold: float = 55.0,
) -> pd.Series:
    """Buy when RSI drops below the buy threshold, exit above the exit level.

    Implemented as an explicit state machine (vectorised versions are error
    prone for this "enter X, exit Y" behaviour).
    """
    rsi_series = rsi(frame["close"], rsi_period)
    pos = pd.Series(0, index=frame.index, dtype=int)
    holding = False
    for i, value in enumerate(rsi_series):
        if np.isnan(value):
            pos.iloc[i] = int(holding)
            continue
        if not holding and value < rsi_buy_threshold:
            holding = True
        elif holding and value > rsi_exit_threshold:
            holding = False
        pos.iloc[i] = int(holding)
    return pos


def trend_following(
    frame: pd.DataFrame, *, sma_fast: int = 20, sma_slow: int = 50
) -> pd.Series:
    """Long only during a confirmed uptrend: close > slow SMA and fast > slow."""
    fast = sma(frame["close"], sma_fast)
    slow = sma(frame["close"], sma_slow)
    position = ((frame["close"] > slow) & (fast > slow)).astype(int)
    position[np.isnan(fast) | np.isnan(slow)] = 0
    return position


STRATEGY_FUNCS = {
    "sma_crossover": sma_crossover,
    "rsi_mean_reversion": rsi_mean_reversion,
    "trend_following": trend_following,
}


def strategy_description(key: str) -> str:
    """One-line description of a strategy for the UI."""
    return {
        "sma_crossover": (
            "Long while SMA20 is above SMA50 (momentum continuation). "
            "Classic trend-crossover rule - simple and easy to interpret."
        ),
        "rsi_mean_reversion": (
            "Buy when RSI 14 drops below 30 (oversold) and exit when it climbs "
            "back above 55 - bets on short-term mean reversion."
        ),
        "trend_following": (
            "Enter only when price is above the 50-day SMA and the 20-day SMA "
            "is above it (confirmed uptrend), exit when the trend breaks. "
            "A higher-conviction momentum rule."
        ),
    }.get(key, "")