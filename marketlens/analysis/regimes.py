"""Deterministic, interpretable market-regime classification.

The goal is *not* to claim a scientifically perfect regime model. It is to give
the analyst a reproducible, explainable way to segment the history into states
that are useful for describing behaviour:

* **Bullish Trend**  - price is above its slow MA and the fast MA is above the
  slow MA, while volatility is normal.
* **Bearish Trend**  - price is below its slow MA and the fast MA is below the
  slow MA, while volatility is normal.
* **Sideways**       - no clear MA alignment (range-bound price).
* **High Volatility** - rolling volatility is unusually high relative to its
  own recent median (the label that wins when uncertainty is extreme).

Rules reference only past/current data so a historical label never depends on
future prices (no look-ahead).
"""

from __future__ import annotations

import pandas as pd

from .indicators import sma
from .returns import daily_returns, rolling_volatility

BULLISH = "Bullish Trend"
BEARISH = "Bearish Trend"
SIDEWAYS = "Sideways"
HIGH_VOL = "High Volatility"

REGIME_ORDER = [BULLISH, BEARISH, SIDEWAYS, HIGH_VOL]


def classify_regime(
    frame: pd.DataFrame,
    *,
    sma_fast_window: int = 20,
    sma_slow_window: int = 50,
    vol_window: int = 20,
    vol_multiplier: float = 1.5,
) -> pd.Series:
    """Assign one regime label per trading day.

    ``frame`` needs ``close``. Returns a Series indexed like ``frame`` truncated
    to the days where the slow MA (and hence the labelling logic) is defined.
    """
    close = frame["close"]
    fast = sma(close, sma_fast_window)
    slow = sma(close, sma_slow_window)
    vol = rolling_volatility(close, window=vol_window)

    # Reference level: a *rolling* median of the volatility series (not the full
    # sample median). A spike in volatility pushes vol well above its recent
    # baseline even when the baseline sits near zero. The rolling median stays
    # robust to the spike itself.
    vol_baseline = vol.rolling(30, min_periods=5).median()
    vol_threshold = vol_baseline * vol_multiplier

    labels = pd.Series(index=close.index, dtype="object")
    valid = slow.notna()

    up_condition = (close > slow) & (fast > slow)
    down_condition = (close < slow) & (fast < slow)
    high_condition = vol > vol_threshold

    labels.loc[valid & high_condition] = HIGH_VOL
    up_zone = valid & ~high_condition & up_condition
    down_zone = valid & ~high_condition & down_condition
    labels.loc[up_zone] = BULLISH
    labels.loc[down_zone] = BEARISH
    labels.loc[valid & ~high_condition & ~up_condition & ~down_condition] = SIDEWAYS

    return labels.dropna()


def regime_summary(labels: pd.Series, returns: pd.Series) -> pd.DataFrame:
    """Summarise behaviour inside each regime.

    Returns a DataFrame with one row per regime present:
      * days - number of labelled days
      * pct_time - fraction of the labelled window spent in the regime
      * avg_daily_return - mean daily return while in the regime
      * ann_vol - annualised volatility of those days
      * cumulative_return - compounded return accumulated while in the regime

    ``labels`` and ``returns`` must share a (Datetime) index.
    """
    rows: list[dict] = []
    aligned = pd.concat({"label": labels, "ret": returns}, axis=1).dropna()
    if aligned.empty:
        return pd.DataFrame()
    for name, group in aligned.groupby("label", sort=False):
        rets = group["ret"]
        rows.append(
            {
                "regime": name,
                "days": int(len(group)),
                "pct_time": float(len(group) / len(aligned)),
                "avg_daily_return": float(rets.mean()),
                "ann_vol": float(rets.std(ddof=1) * (252 ** 0.5)),
                "cumulative_return": float((1.0 + rets).prod() - 1.0),
            }
        )
    summary = pd.DataFrame(rows)
    # Deterministic ordering: Bullish, Bearish, Sideways, High Volatility.
    summary["regime"] = pd.Categorical(
        summary["regime"], categories=REGIME_ORDER, ordered=True
    )
    return summary.sort_values("regime").reset_index(drop=True)