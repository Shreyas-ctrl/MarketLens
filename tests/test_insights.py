"""Tests for the auto-generated research insights."""

import pandas as pd

from marketlens.insights import (
    correlation_insights,
    market_insights,
    regime_insights,
    sentiment_insights,
    strategy_insights,
)
from marketlens.analysis.regimes import BULLISH, BEARISH


def _make_regime_summary():
    return pd.DataFrame(
        [
            {"regime": BULLISH, "days": 60, "pct_time": 0.6, "ann_vol": 0.12,
             "avg_daily_return": 0.001, "cumulative_return": 0.08},
            {"regime": BEARISH, "days": 40, "pct_time": 0.4, "ann_vol": 0.16,
             "avg_daily_return": -0.0005, "cumulative_return": -0.03},
        ]
    )


def test_market_insights_use_real_numbers():
    stats = {"cumulative_return": 0.25, "annualised_volatility": 0.18, "max_drawdown": -0.10}
    indicators = pd.DataFrame({"rolling_vol": pd.Series([0.1, 0.2, 0.5], index=pd.date_range("2023-01-01", periods=3))})
    out = market_insights(stats, indicators)
    assert len(out) >= 2
    assert any("25.00%" in body for _, body in out)


def test_regime_insights_compress_to_text():
    out = regime_insights(_make_regime_summary())
    assert len(out) >= 2
    assert any(BULLISH in body for _, body in out)


def test_strategy_insights_empty_for_empty_table():
    assert strategy_insights(pd.DataFrame(), "A - SMA Crossover", 5.0) == []


def test_correlation_insights_single_instrument_warns():
    out = correlation_insights(pd.DataFrame({"SPY": [1.0]}, index=["SPY"]))
    assert out and out[0][1].startswith("Select two")


def test_sentiment_insights_empty_guards():
    out = sentiment_insights(pd.DataFrame(), 0.0, 0)
    assert len(out) >= 1