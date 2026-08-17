"""Central configuration: instruments, indicator defaults, simulation assumptions.

Everything here is a constant or simple dataclass so the rest of the package
has a single source of truth for parameters used in analysis and backtests.
"""

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Instruments
# ---------------------------------------------------------------------------
# Liquid, widely-followed US-listed ETFs used as PROXIES for the markets they
# track. ETF prices are NOT identical to actual futures contracts (see README).
INSTRUMENTS = {
    "SPY": "S&P 500 ETF (US equities)",
    "QQQ": "Nasdaq-100 ETF (US tech equities)",
    "GLD": "Gold ETF (spot gold proxy)",
    "USO": "Crude Oil ETF (WTI proxy)",
}

# Default date range for a first run.
DEFAULT_START = "2020-01-01"
DEFAULT_END = None  # None -> most recent available trading day


# ---------------------------------------------------------------------------
# Technical indicators
# ---------------------------------------------------------------------------
@dataclass
class IndicatorParams:
    """Window lengths used by the technical-analysis indicators."""

    sma_fast: int = 20
    sma_slow: int = 50
    ema_fast: int = 20
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    vol_window: int = 20        # rolling volatility window (trading days)


INDICATOR_DEFAULTS = IndicatorParams()


# ---------------------------------------------------------------------------
# Market-regime classifier
# ---------------------------------------------------------------------------
@dataclass
class RegimeParams:
    """Thresholds for the deterministic, rule-based regime classifier.

    Notes
    -----
    ``vol_multiplier``: a day is "high volatility" when the rolling volatility is
    higher than this multiple of its own recent median. The regime rules are
    intentionally simple and transparent about what they measure.
    """

    vol_multiplier: float = 1.5
    vol_window: int = 20


REGIME_DEFAULTS = RegimeParams()


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------
@dataclass
class StrategyParams:
    """Tunable parameters shared across the rule-based strategies."""

    sma_fast: int = 20
    sma_slow: int = 50
    rsi_period: int = 14
    rsi_buy_threshold: float = 30.0    # RSI mean reversion: enter below this
    rsi_exit_threshold: float = 55.0   # RSI mean reversion: exit above this
    trend_sma: int = 50                # trend-following confirmation line


STRATEGY_DEFAULTS = StrategyParams()

STRATEGY_NAMES = {
    "sma_crossover": "A - SMA Crossover",
    "rsi_mean_reversion": "B - RSI Mean Reversion",
    "trend_following": "C - Trend Following",
}


# ---------------------------------------------------------------------------
# Backtester assumptions (stated explicitly; used everywhere)
# ---------------------------------------------------------------------------
@dataclass
class BacktestParams:
    """Execution assumptions for the simulation.

    These are deliberate, conservative simplifications:
      * signals are available at the CLOSE of day t and positions are taken at
        the close of day t+1 (no look-ahead bias),
      * a flat per-trade cost in basis points is charged every time the
        position changes (a round trip charges it twice: once per side),
      * no shorting, no intraday fills, no slippage beyond the flat cost,
        no borrowing/lending of cash.
    """

    cost_bps: float = 5.0       # per trade (per side), in basis points
    shares_per_trade: int = 1   # 1 share instrument, purely for the cost model
    risk_free_annual: float = 0.0
    trading_days_per_year: int = 252


BACKTEST_DEFAULTS = BacktestParams()


# ---------------------------------------------------------------------------
# Sentiment
# ---------------------------------------------------------------------------
@dataclass
class SentimentParams:
    """Settings for the news-sentiment component."""

    forward_return_days: int = 5     # window used for sentiment vs. return study
    # Optional, OFF by default: an LLM-based sentiment labeler. When the key is
    # empty the app stays fully offline and uses the lexicon classifier only.
    llm_provider: str = ""
    llm_api_key: str = field(repr=False, default="")
    llm_model: str = ""


SENTIMENT_DEFAULTS = SentimentParams()