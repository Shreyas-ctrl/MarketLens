"""Technical indicators with brief, honest explanations.

These are classic, deterministic indicators. None of them *predict*; they are
transformations of past prices used to organise and describe price behaviour.
Every indicator below is implemented with pandas rolling/ewm operations so the
windows match trading-day (not calendar-day) conventions.

Indicators provided
-------------------
* SMA (simple moving average)  - average of the last N closes.
* EMA (exponential moving average) - SMA but weights recent prices more.
* RSI (relative strength index) - 0-100 oscillator measuring momentum.
* MACD - momentum from the gap between two EMAs (plus its signal line).
* Rolling volatility - trailing annualised vol of daily returns.
* Support / resistance - trailing window min/max as a level approximation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .returns import rolling_volatility


def sma(close: pd.Series, window: int) -> pd.Series:
    """Simple moving average: mean close over the trailing ``window`` days.

    Smooths noise; the slope/direction and crossings of two SMAs are commonly
    used to describe short vs. medium-term trend direction.
    """
    return close.rolling(window, min_periods=window).mean()


def ema(close: pd.Series, period: int) -> pd.Series:
    """Exponential moving average with ``adjust=False``.

    Each new value is ``current * k + previous * (1-k)`` with ``k = 2/(period+1)``,
    giving more weight to recent observations than the SMA does.
    """
    return close.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder smoothing).

    RSI = 100 - 100 / (1 + RS), where RS = average gain / average loss over the
    window. High values (>= 70) often accompany "overbought" conditions and low
    values (<= 30) "oversold" - but these are heuristics, not guaranteed levels.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    # When average loss is zero, RSI is 100 by convention.
    out = out.where(avg_loss != 0, 100.0)
    return out


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """Moving Average Convergence Divergence.

    * line = EMA(fast) - EMA(slow): how much short-term momentum leads long-term.
    * signal = EMA(line, signal): a smoothing of the line itself.
    * histogram = line - signal: MACD crossing above its signal is a classic
      bullish moment, below is bearish.
    Returns a DataFrame with columns ``macd``, ``macd_signal``, ``macd_hist``.
    """
    line = ema(close, fast) - ema(close, slow)
    signal_line = line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame(
        {
            "macd": line,
            "macd_signal": signal_line,
            "macd_hist": line - signal_line,
        }
    )


def support_resistance(close: pd.Series, window: int = 20) -> pd.DataFrame:
    """Trailing-window support/resistance approximation.

    Support = lowest low (here: lowest close) over the trailing window.
    Resistance = highest high over the same window. This is a Donchian-like
    level approximation - simple, deterministic, and easy to explain. Actual
    S/R in professional contexts uses volume, order flow and multiple timeframes.
    """
    low = close.rolling(window, min_periods=window).min()
    high = close.rolling(window, min_periods=window).max()
    return pd.DataFrame({"support": low, "resistance": high})


def compute_indicators(
    frame: pd.DataFrame,
    *,
    sma_fast: int = 20,
    sma_slow: int = 50,
    ema_fast: int = 20,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    vol_window: int = 20,
) -> pd.DataFrame:
    """Attach all indicators to a price frame as new columns.

    Input: OHLCV frame indexed by date. Output: the same frame plus
    ``sma_fast / sma_slow / ema_fast / rsi / macd / macd_signal / macd_hist /
    rolling_vol / support / resistance`` columns. Rows before enough history
    exists will have NaN for those indicators, which the UI drops for charts.
    """
    close = frame["close"]
    out = frame.copy()
    out["sma_fast"] = sma(close, sma_fast)
    out["sma_slow"] = sma(close, sma_slow)
    out["ema_fast"] = ema(close, ema_fast)
    out["rsi"] = rsi(close, rsi_period)
    macd_df = macd(close, macd_fast, macd_slow, macd_signal)
    out = pd.concat([out, macd_df], axis=1)
    out["rolling_vol"] = rolling_volatility(close, window=vol_window)
    sr = support_resistance(close, window=max(sma_fast, 20))
    out["support"] = sr["support"]
    out["resistance"] = sr["resistance"]
    return out


def descriptions() -> dict[str, str]:
    """Short, human explanations of each indicator for the UI."""
    return {
        "SMA fast/low": (
            "Simple moving average of the last N closes - smooths price noise "
            "and shows the average entry price of the recent N days."
        ),
        "EMA fast": (
            "Exponential moving average - like the SMA but weights the most "
            "recent prices more heavily, so it reacts faster to turns."
        ),
        "RSI 14": (
            "Relative Strength Index, 0-100 momentum oscillator. Below 30 "
            "'oversold' (potential bounce zone), above 70 'overbought' "
            "(potential pullback zone). Heuristic, not a guarantee."
        ),
        "MACD": (
            "Short EMA (12) minus long EMA (26); its 9-day signal line smooths "
            "it. The cross of MACD through its signal is a classic momentum "
            "cue. The histogram shows the gap size."
        ),
        "Rolling volatility": (
            "Annualised standard deviation of daily returns over a trailing "
            "window - how jumpy the instrument has been recently."
        ),
        "Support / resistance": (
            "Trailing window low (support) / high (resistance). Prices "
            "touching support after a fall may find buyers; resistance "
            "caps rallies. A simple approximation, not a guarantee."
        ),
    }