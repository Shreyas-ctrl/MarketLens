"""Tests for return/volatility/drawdown mathematics."""

import numpy as np
import pandas as pd
import pytest

from marketlens.analysis import returns as R
from tests._fixtures import make_prices


def test_daily_returns_from_known_prices():
    close = pd.Series([100.0, 110.0, 99.0], index=range(3))
    out = R.daily_returns(close)
    np.testing.assert_allclose(out.values, [0.10, -0.10], atol=1e-12)


def test_cumulative_return_compounds():
    rets = pd.Series([0.10, 0.10, -0.10])
    assert R.cumulative_return(rets) == pytest.approx((1.1**2) * 0.9 - 1.0)


def test_cumulative_return_empty():
    assert R.cumulative_return(pd.Series(dtype="float64")) == 0.0


def test_annualised_volatility_constant_returns_is_zero():
    rets = pd.Series([0.01] * 100)
    assert R.annualised_volatility(rets, periods=252) == pytest.approx(0.0)


def test_annualised_volatility_scales_with_sqrt_periods():
    rng = np.random.default_rng(0)
    rets = pd.Series(rng.normal(0, 0.01, 500))
    daily_std = rets.std(ddof=1)
    assert R.annualised_volatility(rets, periods=252) == pytest.approx(
        daily_std * np.sqrt(252)
    )


def test_max_drawdown_known_peak_to_trough():
    prices = pd.Series([100.0, 120.0, 90.0, 110.0])
    assert R.max_drawdown(prices) == pytest.approx(90.0 / 120.0 - 1.0)


def test_max_drawdown_zero_for_uptrend():
    prices = pd.Series([100.0, 101.0, 103.0, 110.0])
    assert R.max_drawdown(prices) == pytest.approx(0.0)


def test_rolling_volatility_matches_manual():
    prices = make_prices(n=100, seed=3)
    rets = R.daily_returns(prices["close"])
    manual = rets.rolling(20, min_periods=2).std(ddof=1) * np.sqrt(252)
    pd.testing.assert_series_equal(
        R.rolling_volatility(prices["close"], window=20).dropna(),
        manual.dropna(),
        check_names=False,
    )


def test_sharpe_ratio_constant_is_zero():
    assert R.sharpe_ratio(pd.Series([0.001] * 50)) == pytest.approx(0.0)


def test_sharpe_ratio_formula():
    rng = np.random.default_rng(1)
    rets = pd.Series(rng.normal(0.0005, 0.01, 300))
    expected = rets.mean() / rets.std(ddof=1) * np.sqrt(252)
    assert R.sharpe_ratio(rets) == pytest.approx(expected)


def test_win_rate_ignores_zero_trades():
    r = pd.Series([0.01, 0.0, -0.02, 0.03, 0.0])
    assert R.win_rate(r) == pytest.approx(2 / 3)