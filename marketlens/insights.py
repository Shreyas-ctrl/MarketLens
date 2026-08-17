"""Auto-generated research insights.

Every observation below is derived from numbers the pipeline actually computed
(statistics, regime summary, correlations, backtest metrics, sentiment study).
Nothing is hard-coded - if the data changes, the wording changes with it.

Each insight is returned as a ``(heading, body)`` tuple so the UI can render
readable, honest observations with the values visibly attached.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _num(x: float) -> str:
    return f"{x:,.2f}"


def market_insights(stats: dict, indicators: pd.DataFrame) -> list[tuple[str, str]]:
    """Insights about the instrument's own behaviour over the range."""
    insights: list[tuple[str, str]] = []
    cum = float(stats.get("cumulative_return", 0.0))
    direction = "rose" if cum >= 0 else "fell"
    insights.append(
        (
            "Overall move",
            f"Over the selected window the instrument {direction} by "
            f"{_pct(abs(cum))} in total (compounded close-to-close returns).",
        )
    )
    insights.append(
        (
            "Risk/return profile",
            f"Annualised volatility was {_pct(float(stats.get('annualised_volatility', 0.0)))} "
            f"and the worst peak-to-trough decline (max drawdown) was "
            f"{_pct(abs(float(stats.get('max_drawdown', 0.0))))}.",
        )
    )
    rolling = indicators["rolling_vol"].dropna()
    if not rolling.empty:
        peak_date = rolling.idxmax()
        insights.append(
            (
                "Most volatile stretch",
                f"The most volatile trading day (by trailing 20-day annualised "
                f"volatility) was **{peak_date.date()}** at "
                f"{_pct(float(rolling.max()))}.",
            )
        )
    return insights


def regime_insights(summary: pd.DataFrame) -> list[tuple[str, str]]:
    """Insights from the regime-classification summary."""
    insights: list[tuple[str, str]] = []
    if summary.empty:
        return insights
    dominant = summary.loc[summary["pct_time"].idxmax()]
    insights.append(
        (
            "Dominant regime",
            f"The most common regime was **{dominant['regime']}**, accounting "
            f"for {_pct(float(dominant['pct_time']))} of the labelled trading days.",
        )
    )
    best = summary.loc[summary["cumulative_return"].idxmax()]
    insights.append(
        (
            "Best-return regime",
            f"The regime that accumulated the most while active was "
            f"**{best['regime']}** ({_pct(float(best['cumulative_return']))} "
            f"conditional cumulative return across its days).",
        )
    )
    insights.append(
        (
            "Regime diversity",
            f"The classifier detected {len(summary)} distinct regime(s), showing "
            f"how the market alternated between trending, range-bound and "
            f"high-volatility phases.",
        )
    )
    return insights


def strategy_insights(
    comparison: pd.DataFrame, chosen: str, cost_bps: float
) -> list[tuple[str, str]]:
    """Insights about the backtest comparison table."""
    insights: list[tuple[str, str]] = []
    if comparison.empty:
        return insights
    chosen_row = comparison[comparison["Strategy"] == chosen]
    if not chosen_row.empty:
        row = chosen_row.iloc[0]
        insights.append(
            (
                "Selected strategy",
                f"**{chosen}** generated {int(row['Trades'])} round-trip trade(s) "
                f"with a cumulative return of {_pct(float(row['Cumulative Return']))}, "
                f"a max drawdown of {_pct(abs(float(row['Max Drawdown'])))} and a "
                f"Sharpe ratio of {_num(float(row['Sharpe Ratio']))} - including a "
                f"{_num(cost_bps)} bps per-side cost assumption.",
            )
        )
    comparator = comparison.dropna(subset=["Sharpe Ratio"])
    if not comparator.empty:
        best = comparator.loc[comparator["Sharpe Ratio"].idxmax()]
        insights.append(
            (
                "Highest risk-adjusted result",
                f"On risk-adjusted terms, **{best['Strategy']}** led the backtest "
                f"with Sharpe {_num(float(best['Sharpe Ratio']))}. Historical "
                f"results never guarantee future performance.",
            )
        )
    return insights


def _upper_triangle(corr: pd.DataFrame) -> pd.DataFrame:
    """Mask the lower triangle (and diagonal) of a correlation matrix."""
    mask = np.triu(np.ones_like(corr.values, dtype=bool), k=1)
    return corr.where(mask)


def correlation_insights(corr: pd.DataFrame) -> list[tuple[str, str]]:
    """Insight about the strongest cross-instrument return correlation."""
    if corr.shape[0] < 2 or corr.columns.duplicated().any():
        return [("Correlation", "Select two or more instruments to compare.")]
    upper = _upper_triangle(corr)
    pairs = upper.stack().dropna()
    if pairs.empty:
        return []
    pairs_abs = pairs.abs().sort_values(ascending=False)
    best_idx = pairs_abs.index[0]
    value = float(pairs.loc[best_idx])
    insights = [
        (
            "Strongest relationship",
            f"The highest correlated pair of daily returns was "
            f"**{best_idx[0]}** vs **{best_idx[1]}** at {_num(value)} "
            f"(scale -1..+1).",
        )
    ]
    eq = {"SPY", "QQQ"}
    if best_idx[0] in eq and best_idx[1] in eq:
        insights.append(
            (
                "Equity cluster",
                "Both tickers track US equity indices, so their daily return "
                "correlation close to 1 is expected and economically sensible.",
            )
        )
    return insights


def sentiment_insights(
    relationship: pd.DataFrame, corr: float, n_headlines: int
) -> list[tuple[str, str]]:
    """Insights from the sentiment-vs-forward-return observation study."""
    insights: list[tuple[str, str]] = []
    if relationship.empty:
        return [
            (
                "Sentiment sample",
                "No headline had a usable forward-return window in this range.",
            )
        ]
    insights.append(
        (
            "Sample coverage",
            f"{n_headlines} headlines were scored with the lexicon classifier; "
            f"{int(relationship['count'].sum())} overlapped the instrument's "
            f"trading calendar and were used in the forward-return study.",
        )
    )
    pos = relationship.loc[relationship["label"] == "positive", "mean"]
    neg = relationship.loc[relationship["label"] == "negative", "mean"]
    pos_val = float(pos.iloc[0]) if not pos.empty and pd.notna(pos.iloc[0]) else 0.0
    neg_val = float(neg.iloc[0]) if not neg.empty and pd.notna(neg.iloc[0]) else 0.0
    insights.append(
        (
            "Sentiment vs. forward returns",
            f"Positive-language headlines were followed by an average "
            f"{_pct(pos_val)} forward return vs {_pct(neg_val)} for "
            f"negative-language ones. The Pearson correlation between sentiment "
            f"score and forward return was {_num(corr)}. This is an observed "
            f"pattern in this sample, not a causal or predictive claim.",
        )
    )
    return insights