from __future__ import annotations

from datetime import datetime
from typing import Protocol

from quant_mvp.config import InstrumentConfig
from quant_mvp.data.models import MarketPanel


class Strategy(Protocol):
    name: str

    def generate_weights(
        self,
        as_of_utc: datetime,
        panel: MarketPanel,
        universe: list[InstrumentConfig],
    ) -> dict[str, float]:
        """Return target risky-asset weights (sum <= 1.0) using only data closed <= as_of_utc."""
        ...
