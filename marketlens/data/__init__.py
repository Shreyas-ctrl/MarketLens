"""Data subpackage: historical price retrieval, caching, and sample news."""

from .loader import (
    CACHE_DIR,
    DataLoadResult,
    DataUnavailableError,
    available_dates,
    load_instrument,
    slice_range,
)

__all__ = [
    "CACHE_DIR",
    "DataLoadResult",
    "DataUnavailableError",
    "available_dates",
    "load_instrument",
    "slice_range",
]