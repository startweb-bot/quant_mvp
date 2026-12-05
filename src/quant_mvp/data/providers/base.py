from __future__ import annotations

import time
from collections.abc import Callable
from datetime import date
from typing import Protocol, TypeVar

import pandas as pd

from quant_mvp.config import FxPairConfig, InstrumentConfig

T = TypeVar("T")


class BarProvider(Protocol):
    name: str

    def fetch_bars(
        self,
        instrument: InstrumentConfig,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        """Fetch daily OHLCV bars matching BAR_COLUMNS schema."""
        ...


class FxProvider(Protocol):
    name: str

    def fetch_fx(
        self,
        pair: FxPairConfig,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        """Fetch daily FX rates matching FX_COLUMNS schema."""
        ...


def retry_call[T](
    fn: Callable[[], T],
    retries: int = 3,
    initial_delay: float = 1.0,
    backoff: float = 2.0,
) -> T:
    """Execute fn with exponential backoff retries."""
    delay = initial_delay
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt == retries - 1:
                break
            time.sleep(delay)
            delay *= backoff
    assert last_exc is not None
    raise last_exc
