from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from quant_mvp.backtest.engine import CrossMarketBacktester
from quant_mvp.config import InstrumentConfig, MarketCostConfig, SettingsConfig, UniverseConfig
from quant_mvp.data.models import MarketPanel
from tests.conftest import build_synthetic_panel


class StaticWeightStrategy:
    def __init__(self, weights: dict[str, float], name: str = "static") -> None:
        self._weights = weights
        self.name = name

    def generate_weights(
        self,
        as_of_utc: datetime,
        panel: MarketPanel,
        universe: list[InstrumentConfig],
    ) -> dict[str, float]:
        return dict(self._weights)


def test_exact_nav_and_transaction_cost_accounting(sample_universe: UniverseConfig) -> None:
    """Deterministic 10% price rise with 10 bps one-way cost should match closed-form NAV."""
    settings = SettingsConfig(
        base_currency="CNY",
        initial_capital=100_000.0,
        rebalance_frequency="ME",
        costs={"US": MarketCostConfig(commission_bps=5.0, slippage_bps=5.0)},
    )
    settings.risk.max_single_weight = 1.0
    settings.risk.max_market_weight = 1.0
    settings.risk.rebalance_deadband = 0.0

    panel = build_synthetic_panel(sample_universe, n_days=10, seed=1)
    # Set flat USD/CNY = 7.0 and exact deterministic SPY local prices: 100 -> 110 after day 1 open
    panel.fx_to_base["USD"] = 7.0
    panel.adj_open["SPY"] = 100.0
    panel.adj_close["SPY"] = 100.0
    panel.adj_close.iloc[1:, panel.adj_close.columns.get_loc("SPY")] = 110.0
    panel.adj_open.iloc[2:, panel.adj_open.columns.get_loc("SPY")] = 110.0
    panel.adj_open_base["SPY"] = panel.adj_open["SPY"] * 7.0
    panel.adj_close_base["SPY"] = panel.adj_close["SPY"] * 7.0

    bt = CrossMarketBacktester(settings=settings, universe=sample_universe, apply_risk_overlay=True)
    res = bt.run(panel, StaticWeightStrategy({"SPY": 1.0}))

    # Day 0: decision to buy 100% SPY. Day 1 open: buys notional = 100_000 / 1.001 at 700, cost = notional * 0.001
    cost_rate = 0.001
    notional = 100_000.0 / (1.0 + cost_rate)
    expected_final_nav = notional * (110.0 / 100.0)
    assert float(res.nav.iloc[-1]) == pytest.approx(expected_final_nav, rel=1e-6)


def test_fx_translation_reflected_in_base_nav(sample_universe: UniverseConfig) -> None:
    """When USD asset local price is flat but USDCNY rises 10%, CNY NAV must rise ~10% (net of cost)."""
    settings = SettingsConfig(
        base_currency="CNY",
        initial_capital=100_000.0,
        rebalance_frequency="ME",
        costs={"US": MarketCostConfig(commission_bps=0.0, slippage_bps=0.0)},
    )
    settings.risk.max_single_weight = 1.0
    settings.risk.max_market_weight = 1.0
    settings.risk.rebalance_deadband = 0.0

    fx_path = np.array([7.0, 7.0, 7.7, 7.7, 7.7, 7.7])
    panel = build_synthetic_panel(sample_universe, n_days=6, usdcny_series=fx_path, seed=2)
    panel.adj_open["SPY"] = 100.0
    panel.adj_close["SPY"] = 100.0
    panel.adj_open_base["SPY"] = panel.adj_open["SPY"] * panel.fx_to_base["USD"]
    panel.adj_close_base["SPY"] = panel.adj_close["SPY"] * panel.fx_to_base["USD"]

    bt = CrossMarketBacktester(settings=settings, universe=sample_universe)
    res = bt.run(panel, StaticWeightStrategy({"SPY": 1.0}))

    assert float(res.nav.iloc[-1]) == pytest.approx(110_000.0, rel=1e-6)
    assert res.fx_return_contrib > 0.08


def test_holiday_defers_execution_to_next_tradable_open(sample_universe: UniverseConfig) -> None:
    """If CN ETF is closed on T+1 (holiday), buy order must execute on T+2 open instead."""
    settings = SettingsConfig(base_currency="CNY", initial_capital=100_000.0, rebalance_frequency="ME")
    settings.risk.max_single_weight = 1.0
    settings.risk.max_market_weight = 1.0

    panel = build_synthetic_panel(
        sample_universe,
        n_days=10,
        holiday_mask={"510300.SH": {1}},  # Day index 1 is a CN holiday
        seed=3,
    )
    bt = CrossMarketBacktester(settings=settings, universe=sample_universe)
    res = bt.run(panel, StaticWeightStrategy({"510300.SH": 1.0}))

    buy_trades = res.trades[res.trades["symbol"] == "510300.SH"]
    assert not buy_trades.empty
    first_exec = buy_trades.iloc[0]["exec_date"]
    assert first_exec == panel.dates[2]


def test_rebalance_deadband_suppresses_small_trades(sample_universe: UniverseConfig) -> None:
    """With a 10% deadband and tiny price drift, weekly rebalance should not churn small trades."""
    settings = SettingsConfig(
        base_currency="CNY",
        initial_capital=100_000.0,
        rebalance_frequency="W-FRI",
    )
    settings.risk.max_single_weight = 1.0
    settings.risk.max_market_weight = 1.0
    settings.risk.rebalance_deadband = 0.10

    panel = build_synthetic_panel(sample_universe, n_days=40, seed=9)
    # Keep prices nearly flat so weight drift stays < 1%
    for sym in ["SPY", "510300.SH"]:
        panel.adj_open[sym] = 100.0
        panel.adj_close[sym] = 100.0
        panel.adj_open_base[sym] = 100.0 * panel.fx_to_base[panel.currencies[sym]]
        panel.adj_close_base[sym] = 100.0 * panel.fx_to_base[panel.currencies[sym]]

    bt = CrossMarketBacktester(settings=settings, universe=sample_universe)
    res = bt.run(panel, StaticWeightStrategy({"SPY": 0.5, "510300.SH": 0.5}))

    # Only the initial 2 buys should occur; subsequent weekly checks are inside deadband
    assert len(res.trades) == 2
