from __future__ import annotations

from datetime import datetime

from quant_mvp.config import InstrumentConfig
from quant_mvp.data.models import MarketPanel


class EqualWeightBenchmark:
    """Equal-weight across all currently available non-cash instruments."""

    name = "benchmark_equal_weight"

    def generate_weights(
        self,
        as_of_utc: datetime,
        panel: MarketPanel,
        universe: list[InstrumentConfig],
    ) -> dict[str, float]:
        prices = panel.adj_close_base
        if prices.empty:
            return {}

        available = [
            inst.symbol
            for inst in universe
            if not inst.is_cash_proxy
            and inst.symbol in prices.columns
            and prices[inst.symbol].notna().any()
        ]
        if not available:
            return {}
        w = 1.0 / len(available)
        return {sym: w for sym in available}


class Classic6040Benchmark:
    """Classic 60/40 cross-market benchmark (60% Equity ETFs / 40% Bond ETFs)."""

    name = "benchmark_60_40"

    def __init__(
        self,
        equity_symbols: tuple[str, ...] = ("SPY", "510300.SH", "2800.HK"),
        bond_symbols: tuple[str, ...] = ("IEF", "511010.SH"),
    ) -> None:
        self.equity_symbols = equity_symbols
        self.bond_symbols = bond_symbols

    def generate_weights(
        self,
        as_of_utc: datetime,
        panel: MarketPanel,
        universe: list[InstrumentConfig],
    ) -> dict[str, float]:
        prices = panel.adj_close_base
        if prices.empty:
            return {}

        eq_avail = [s for s in self.equity_symbols if s in prices.columns and prices[s].notna().any()]
        bd_avail = [s for s in self.bond_symbols if s in prices.columns and prices[s].notna().any()]

        weights: dict[str, float] = {}
        if eq_avail and bd_avail:
            for s in eq_avail:
                weights[s] = 0.60 / len(eq_avail)
            for s in bd_avail:
                weights[s] = 0.40 / len(bd_avail)
        elif eq_avail:
            for s in eq_avail:
                weights[s] = 1.0 / len(eq_avail)
        elif bd_avail:
            for s in bd_avail:
                weights[s] = 1.0 / len(bd_avail)
        return weights
