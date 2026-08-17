"""Statistical summaries and cross-instrument correlation.

Formulas (see returns.py for the shared implementations):
* mean/median/std of daily returns - describe the shape of the return
  distribution over the selected window.
* annualised volatility = std(daily) * sqrt(252)
* maximum drawdown = worst peak-to-trough decline of the price path
* Sharpe ratio = mean(daily excess) / std(daily) * sqrt(252), risk-free = 0
* win rate = fraction of trading days with a positive return
* correlation = Pearson correlation between instruments' aligned daily returns
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .returns import (
    annualised_volatility,
    cumulative_return,
    daily_returns,
    max_drawdown,
    sharpe_ratio,
)


def instrument_statistics(
    frame: pd.DataFrame, risk_free: float = 0.0, periods: int = 252
) -> dict[str, float | int]:
    """Compute the headline statistics for one instrument frame."""
    close = frame["close"].astype(float)
    rets = daily_returns(close)
    latest = close.iloc[-1]
    prev = close.iloc[-2] if len(close) > 1 else latest
    latest_daily = float(latest / prev - 1.0) if prev else 0.0
    avg_volume = float(frame["volume"].mean()) if "volume" in frame else 0.0

    return {
        "latest_price": float(latest),
        "latest_daily_return": latest_daily,
        "mean_daily_return": float(rets.mean()),
        "median_daily_return": float(rets.median()),
        "std_daily_return": float(rets.std(ddof=1)),
        "annualised_volatility": annualised_volatility(rets, periods),
        "max_drawdown": max_drawdown(close),
        "cumulative_return": cumulative_return(rets),
        "sharpe_ratio": sharpe_ratio(rets, risk_free, periods),
        "win_rate": float((rets > 0).mean()),
        "avg_volume": avg_volume,
        "n_days": int(len(rets)),
    }


def correlation_matrix(
    frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Pearson correlation of aligned daily returns across multiple instruments.

    Returns a square DataFrame with instrument names on both axes. Instruments
    are aligned on their common trading dates, so missing dates are excluded
    (an honest comparison requires the same trading calendar subset).
    """
    if not frames:
        return pd.DataFrame()
    returns = {}
    for name, frame in frames.items():
        returns[name] = daily_returns(frame["close"])
    aligned = pd.concat(returns, axis=1).dropna()
    if aligned.empty or aligned.shape[1] < 2:
        return pd.DataFrame()
    return aligned.corr()