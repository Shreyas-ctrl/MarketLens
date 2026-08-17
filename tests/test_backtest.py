"""Tests for the backtester: correctness, costs, and look-ahead safety."""

import numpy as np
import pandas as pd
import pytest

from marketlens.analysis.backtest import compare_strategies, run_backtest
from marketlens.analysis.returns import cumulative_return
from tests._fixtures import make_prices


def _simple_frame(closes):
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


def test_all_long_approximates_buy_and_hold():
    frame = make_prices(n=120, seed=1)
    positions = pd.Series(1, index=frame.index)  # always long
    res = run_backtest(frame, positions, cost_bps=0.0)
    # Applied position starts 0 on the very first return day (no prior signal),
    # so the strategy captures every following daily return.
    assert res.metrics["cumulative_return"] == pytest.approx(
        cumulative_return(frame["close"].pct_change().dropna()), rel=1e-9
    )
    assert res.metrics["buy_hold_return"] == pytest.approx(
        cumulative_return(frame["close"].pct_change().dropna()), rel=1e-9
    )


def test_zero_cost_flat_position_no_trades():
    frame = make_prices(n=100, seed=9)
    positions = pd.Series(0, index=frame.index)
    res = run_backtest(frame, positions)
    assert res.metrics["cumulative_return"] == pytest.approx(0.0)
    assert res.metrics["n_trades"] == 0
    assert res.equity.iloc[-1] == pytest.approx(1.0)


def test_metrics_keys_present():
    frame = make_prices(n=120, seed=4)
    pos = ((frame["close"] > frame["close"].rolling(20).mean()).astype(int))
    pos = pos.fillna(0)
    res = run_backtest(frame, pos, cost_bps=5.0)
    expected = {
        "cumulative_return", "buy_hold_return", "n_trades", "win_rate",
        "max_drawdown", "annualised_volatility", "sharpe_ratio",
        "avg_holding_days", "exposure",
    }
    assert expected <= set(res.metrics.keys())
    assert 0.0 <= res.metrics["win_rate"] <= 1.0
    assert res.metrics["n_trades"] >= 0


def test_costs_are_charged_on_position_changes_only():
    frame = make_prices(n=120, seed=6)
    pos = pd.Series(1, index=frame.index)  # enters once, stays
    res = run_backtest(frame, pos, cost_bps=10.0)
    assert res.metrics["cumulative_return"] < res.metrics["buy_hold_return"]


def test_higher_cost_reduces_return():
    frame = make_prices(n=120, seed=13)
    pos = ((frame["close"].rolling(20).mean() > frame["close"].rolling(50).mean())).astype(int)
    pos = pos.fillna(0)
    cheap = run_backtest(frame, pos, cost_bps=0.0).metrics["cumulative_return"]
    dear = run_backtest(frame, pos, cost_bps=50.0).metrics["cumulative_return"]
    assert cheap >= dear


def test_no_look_ahead_on_single_spike():
    """A strategy that would be long *during* a one-day spike must not capture it.

    The cheater builds a position that is long on the spike day itself (i.e. it
    uses the spike day's own price move to "know" to be long that day). If the
    backtester applied positions on the same day they are generated this +20%
    spike would be captured. With the mandatory one-day shift, the spike day uses
    the previous day's position (0), so the spike return is missed - this
    validates the look-ahead guard.
    """
    closes = np.concatenate(
        [
            np.full(10, 100.0),
            [100.0, 100.0, 120.0, 100.0, 100.0],  # spike on index 12
            np.full(8, 100.0),
        ]
    )
    frame = _simple_frame(closes)
    spike_pos = pd.Series(0, index=frame.index)
    # Cheater: long on the spike day itself because "it already spiked".
    spike_pos.iloc[12] = 1
    res = run_backtest(frame, spike_pos, cost_bps=0.0)
    # Applying the position next day: spike day return is NOT captured.
    assert res.returns.loc[frame.index[12]] == pytest.approx(0.0)
    # The cheater would have earned +20% without the shift.
    naive_spike_return = spike_pos.loc[frame.index[12]] * (
        frame["close"].iloc[12] / frame["close"].iloc[11] - 1.0
    )
    assert naive_spike_return == pytest.approx(0.20)


def test_equity_curve_matches_compounded_returns():
    frame = make_prices(n=120, seed=7)
    pos = ((frame["close"] > frame["close"].rolling(20).mean())).astype(int).fillna(0)
    res = run_backtest(frame, pos, cost_bps=5.0)
    expected = (1.0 + res.returns).cumprod()
    pd.testing.assert_series_equal(res.equity, expected)


def test_compare_strategies_includes_buy_and_hold():
    from marketlens.analysis.strategies import sma_crossover

    frame = make_prices(n=150, seed=14)
    pos = sma_crossover(frame)
    res = run_backtest(frame, pos, cost_bps=5.0)
    table = compare_strategies({"SMA Crossover": res}, frame)
    assert "Buy & Hold (baseline)" in table["Strategy"].tolist()
    assert "SMA Crossover" in table["Strategy"].tolist()
    assert table.shape[1] == 8