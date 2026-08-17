"""Simple, honest, look-ahead-safe backtesting engine.

Key design decisions (all stated in the README):
1. **No look-ahead**: a target position computed from ``close[t]`` is applied to
   the return of ``t+1`` only (``position.shift(1)``). Future prices never
   influence a signal.
2. **Transparent costs**: a flat cost in basis points is subtracted from each
   day where the position changes (one charge per side). No overnight/slippage
   modelling - a deliberate simplification.
3. **Long-only, cash when flat**: position is 0 or 1; there is no shorting and
   unused cash earns 0%.
4. **Performance attribution**: the equity curve is ``cumprod(1 + r_t)`` so it
   is fully reproducible from the daily returns series.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .returns import (
    annualised_volatility,
    cumulative_return,
    daily_returns,
    max_drawdown,
    sharpe_ratio,
)


@dataclass
class BacktestResult:
    """Everything produced by one backtest run."""

    returns: pd.Series
    equity: pd.Series
    buy_hold_equity: pd.Series
    position: pd.Series
    metrics: dict[str, float | int]
    trades: list[dict] = field(default_factory=list)


def _extract_round_trips(
    applied_position: pd.Series, strategy_returns: pd.Series
) -> list[dict]:
    """Split strategy returns into per-trade chunks (one round trip each)."""
    trades: list[dict] = []
    mask = applied_position.astype(bool)
    if not mask.any():
        return trades

    # Each contiguous "in the market" segment is one trade.
    change = (mask != mask.shift(1, fill_value=False)).cumsum()
    for _, segment in strategy_returns.groupby(change):
        if not mask.loc[segment.index].all():
            continue
        trade_ret = float((1.0 + segment).prod() - 1.0)
        trades.append(
            {
                "enter_date": segment.index[0],
                "exit_date": segment.index[-1],
                "return": trade_ret,
                "holding_period_days": len(segment),
            }
        )
    return trades


def run_backtest(
    frame: pd.DataFrame,
    position: pd.Series,
    *,
    cost_bps: float = 5.0,
    risk_free: float = 0.0,
    periods: int = 252,
) -> BacktestResult:
    """Backtest a target-position series on historical daily prices.

    Parameters
    ----------
    frame : OHLCV DataFrame indexed by date.
    position : the strategy's target position (0/1), aligned with ``frame``.
    cost_bps : cost per side (basis points) charged when the position changes.
    """
    close = frame["close"].astype(float)
    rets = daily_returns(close)

    # The signal available at close[t] is first exploitable on day t+1's return.
    # Shift the *full* series first, then align to the returns index so that
    # applied[t] == position[t-1] exactly (no look-ahead).
    applied = position.shift(1).reindex(rets.index).fillna(0.0)

    turnover = applied.diff().abs().fillna(applied.abs().iloc[0])
    cost_frac = cost_bps / 10_000.0
    cost_impact = cost_frac * turnover

    strategy_returns = applied * rets - cost_impact
    strategy_returns = strategy_returns.fillna(0.0)

    equity = (1.0 + strategy_returns).cumprod()
    buy_hold_equity = close / close.iloc[0]

    trades = _extract_round_trips(applied, strategy_returns)
    trade_rets = pd.Series([t["return"] for t in trades])
    win_rate = float((trade_rets > 0).mean()) if not trade_rets.empty else 0.0

    mdd = max_drawdown(equity)
    metrics: dict[str, float | int] = {
        "cumulative_return": cumulative_return(strategy_returns),
        "buy_hold_return": cumulative_return(rets),
        "n_trades": len(trades),
        "win_rate": win_rate,
        "max_drawdown": mdd,
        "annualised_volatility": annualised_volatility(strategy_returns, periods),
        "sharpe_ratio": sharpe_ratio(strategy_returns, risk_free, periods),
        "avg_holding_days": (
            float(np.mean([t["holding_period_days"] for t in trades]))
            if trades
            else 0.0
        ),
        "exposure": float((applied != 0).mean()),
    }
    return BacktestResult(
        returns=strategy_returns,
        equity=equity,
        buy_hold_equity=buy_hold_equity,
        position=applied,
        metrics=metrics,
        trades=trades,
    )


def compare_strategies(
    results: dict[str, BacktestResult], frame: pd.DataFrame
) -> pd.DataFrame:
    """Build a tidy comparison table across strategies plus the buy & hold baseline."""
    rows = []
    for name, result in results.items():
        m = result.metrics
        rows.append(
            {
                "Strategy": name,
                "Cumulative Return": m["cumulative_return"],
                "Max Drawdown": m["max_drawdown"],
                "Sharpe Ratio": m["sharpe_ratio"],
                "Trades": m["n_trades"],
                "Win Rate": m["win_rate"],
                "Ann. Volatility": m["annualised_volatility"],
                "Avg Holding (days)": m["avg_holding_days"],
            }
        )
    if results:
        rets = daily_returns(frame["close"])
        rows.append(
            {
                "Strategy": "Buy & Hold (baseline)",
                "Cumulative Return": cumulative_return(rets),
                "Max Drawdown": max_drawdown(frame["close"]),
                "Sharpe Ratio": sharpe_ratio(rets),
                "Trades": 1,
                "Win Rate": float("nan"),
                "Ann. Volatility": annualised_volatility(rets),
                "Avg Holding (days)": len(rets),
            }
        )
    return pd.DataFrame(rows)