"""Core return-based mathematics.

Every function here works on plain Pandas/numpy arrays so it is easy to test
and reason about. Formulas are standard textbook versions:

* simple daily return:  r_t = P_t / P_{t-1} - 1
* annualised volatility: sigma_ann = std(r) * sqrt(252)
* rolling volatility:    rolling std over ``window`` days * sqrt(252)
* maximum drawdown:      largest peak-to-trough decline of a wealth curve
* Sharpe ratio:          (mean daily excess return / std of daily returns) * sqrt(252)

Assumption: the risk-free rate is treated as 0.0 by default and is stated in
the UI, because Indian/U.S. risk-free conventions vary and this is an
educational project.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_returns(close: pd.Series) -> pd.Series:
    """Simple percentage daily returns (pandas ``pct_change``)."""
    close = close.astype(float)
    return close.pct_change().dropna()


def cumulative_return(returns: pd.Series) -> float:
    """Total compounded return over the observed period:

    prod(1 + r_t) - 1
    """
    if returns.empty:
        return 0.0
    return float((1.0 + returns).prod() - 1.0)


def annualised_volatility(returns: pd.Series, periods: int = 252) -> float:
    """Annualised standard deviation of returns.

    sigma_annual = std(daily returns) * sqrt(periods per year)
    """
    if returns.empty:
        return 0.0
    return float(returns.std(ddof=1) * np.sqrt(periods))


def rolling_volatility(
    close: pd.Series, window: int = 20, periods: int = 252
) -> pd.Series:
    """Annualised rolling volatility over a trailing window.

    Units are percentage points? No - returns the annualised volatility as a
    decimal fraction (e.g. 0.20 meaning 20%). Multiply by 100 for display.
    """
    rets = daily_returns(close)
    return rets.rolling(window, min_periods=2).std(ddof=1) * np.sqrt(periods)


def max_drawdown(price_or_equity: pd.Series) -> float:
    """Maximum peak-to-trough drawdown of a price/equity series.

    MDD = min over t of (E_t / max_{s<=t} E_s - 1). Returns a non-positive
    number, e.g. -0.25 means the worst decline was 25%.
    """
    if price_or_equity.empty:
        return 0.0
    wealth = price_or_equity.astype(float)
    running_max = wealth.cummax()
    drawdown = wealth / running_max - 1.0
    return float(drawdown.min())


def sharpe_ratio(
    returns: pd.Series, risk_free: float = 0.0, periods: int = 252
) -> float:
    """Annualised Sharpe ratio (excess return per unit of risk).

    Sharpe = mean(r - rf) / std(r) * sqrt(periods)
    Uses a constant annualised risk-free rate spread evenly across days.
    """
    if returns.empty:
        return 0.0
    daily_rf = risk_free / periods
    excess = returns - daily_rf
    volatility = excess.std(ddof=1)
    if volatility == 0:
        return 0.0
    return float(excess.mean() / volatility * np.sqrt(periods))


def win_rate(trade_returns: pd.Series) -> float:
    """Fraction of non-zero trade returns that are positive.

    Trades with a zero return are excluded because a flat trade (e.g. no price
    change) carries no directional information.
    """
    if trade_returns.empty:
        return 0.0
    non_zero = trade_returns[trade_returns != 0]
    if non_zero.empty:
        return 0.0
    return float((non_zero > 0).mean())