"""analysis subpackage: returns, indicators, regimes, stats, strategies, backtest."""

from .indicators import compute_indicators
from .regimes import classify_regime, regime_summary
from .returns import (
    annualised_volatility,
    cumulative_return,
    daily_returns,
    max_drawdown,
    rolling_volatility,
    sharpe_ratio,
    win_rate,
)
from .statistics import correlation_matrix, instrument_statistics

__all__ = [
    "annualised_volatility",
    "classify_regime",
    "compute_indicators",
    "correlation_matrix",
    "cumulative_return",
    "daily_returns",
    "instrument_statistics",
    "max_drawdown",
    "regime_summary",
    "rolling_volatility",
    "sharpe_ratio",
    "win_rate",
]