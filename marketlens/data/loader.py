"""Data loading and caching for historical market data.

Design goals
------------
* Load OHLCV data for a single instrument from a public API (yfinance).
* Cache every successful download to a local CSV so repeated runs are fast and
  the app still works (with a visible warning) when the network is down.
* Fail loudly and helpfully when there is neither network access nor a cache.
* Normalise columns to lowercase ``open/high/low/close/volume``.

Disclaimer
----------
yfinance delivers split/dividend-adjusted ETF prices. We use ETFs as *proxies*
for the markets they track; ETF prices are NOT identical to futures contracts.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

# yfinance occasionally returns rows for non-trading days or with NaN OHLC.
_COLUMN_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Volume": "volume",
}

# Where cache files live (repo-relative; created on demand).
CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"


class DataUnavailableError(RuntimeError):
    """Raised when neither the live API nor a cached copy can provide data."""


@dataclass
class DataLoadResult:
    """Outcome of a data-load attempt, carrying the source used."""

    frame: pd.DataFrame
    source: str  # "live" or "cache"


def _cache_path(symbol: str) -> Path:
    """Return the cache file path for a symbol (safe for arbitrary tickers)."""
    safe = "".join(ch for ch in symbol if ch.isalnum() or ch in "._-")
    return CACHE_DIR / f"{safe}.csv"


def _is_stale(cache_file: Path, max_age_days: int = 5) -> bool:
    """True when the cached file is older than ``max_age_days``."""
    try:
        mtime = datetime.fromtimestamp(cache_file.stat().st_mtime)
    except OSError:
        return True
    return mtime < datetime.now() - timedelta(days=max_age_days)


def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names, index, and clean missing OHLC values."""
    frame = frame.rename(columns=_COLUMN_MAP)
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.set_index("date")
    frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index()

    missing_close = frame["close"].isna()
    if missing_close.any():
        log.warning("Dropped %d rows with missing close prices.", int(missing_close.sum()))
        frame = frame.loc[~missing_close]

    if "volume" in frame.columns:
        frame["volume"] = frame["volume"].fillna(0).astype("int64")
    frame = frame[["open", "high", "low", "close", "volume"]]
    return frame


def _download(symbol: str, start: str, end: str | None) -> pd.DataFrame:
    """Fetch fresh data from yfinance (imported lazily so the core package
    works even when yfinance is not installed)."""
    import yfinance as yf

    kwargs: dict = {
        "start": start,
        "end": end,
        "auto_adjust": True,
        "progress": False,
        "threads": False,
    }
    raw = yf.download(tickers=symbol, **kwargs)
    if raw is None or raw.empty:
        raise DataUnavailableError(f"yfinance returned no rows for {symbol}.")
    return _normalise(raw)


def load_instrument(
    symbol: str,
    start: str,
    end: str | None = None,
    *,
    use_cache: bool = True,
) -> DataLoadResult:
    """Load adjusted OHLCV for ``symbol`` between ``start`` and ``end``.

    Tries the live API first, then falls back to a cached CSV. Raises
    ``DataUnavailableError`` when neither is possible.
    """
    cache_file = _cache_path(symbol)
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    # Skip the network for region-unbounded tiny ranges? No - always attempt.
    try:
        frame = _download(symbol, start, end)
        if frame.empty:
            raise DataUnavailableError(f"No rows for {symbol} in range {start}..{end}.")
        if use_cache:
            _write_cache(cache_file, frame, symbol)
        return DataLoadResult(frame=frame, source="live")
    except Exception as exc:  # network failure, data-source change, etc.
        log.warning("Live download failed for %s: %s", symbol, exc)
        if use_cache and cache_file.exists() and not _is_stale(cache_file):
            cached = _read_cache(cache_file)
            if cached is not None:
                log.warning("Falling back to cached data for %s.", symbol)
                return DataLoadResult(frame=cached, source="cache")
        raise DataUnavailableError(
            f"Could not load {symbol}: live download failed ({exc}) and no "
            "recent cached copy is available. Check your internet connection."
        ) from exc


def _write_cache(cache_file: Path, frame: pd.DataFrame, symbol: str) -> None:
    """Persist ``frame`` to CSV with a source marker column."""
    cache_file = Path(cache_file)
    out = frame.copy()
    out.insert(0, "symbol", symbol)
    out.to_csv(cache_file)


def _read_cache(cache_file: Path) -> pd.DataFrame | None:
    """Read a previously stored cache file back into a clean frame."""
    try:
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
    except Exception:
        return None
    if "symbol" in df.columns:
        df = df.drop(columns=["symbol"])
    return _normalise(df)


def available_dates(frame: pd.DataFrame) -> tuple[date, date]:
    """Return (first, last) trading dates present in a frame."""
    if frame.empty:
        raise DataUnavailableError("Cannot compute date range of empty data.")
    return frame.index.min().date(), frame.index.max().date()


def slice_range(frame: pd.DataFrame, start: str, end: str | None) -> pd.DataFrame:
    """Slice a loaded frame to the requested date range and re-sort."""
    sliced = frame.loc[(frame.index >= pd.Timestamp(start))]
    if end:
        sliced = sliced.loc[(sliced.index <= pd.Timestamp(end))]
    return sliced.sort_index()