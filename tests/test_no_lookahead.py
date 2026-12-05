from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from quant_mvp.backtest.engine import CrossMarketBacktester
from quant_mvp.config import SettingsConfig, UniverseConfig
from quant_mvp.strategies import build_strategy
from tests.conftest import build_synthetic_panel


def test_cross_timezone_masking_blocks_unclosed_us_bar(sample_universe: UniverseConfig) -> None:
    """At 10:00 UTC on day T (after CN 07:00 UTC & HK 08:00 UTC close, before US 20:00/21:00 UTC),
    a massive price jump on US day T MUST NOT be visible in slice_as_of."""
    panel = build_synthetic_panel(sample_universe, n_days=180, seed=7)
    target_date = panel.dates[-1]

    # Inject a 5x shock into US SPY on target_date
    panel.adj_close.loc[target_date, "SPY"] *= 5.0
    panel.adj_close_base.loc[target_date, "SPY"] *= 5.0

    midday_utc = datetime(target_date.year, target_date.month, target_date.day, 10, 0, tzinfo=UTC)
    sliced = panel.slice_as_of(midday_utc)

    # CN and HK close on target_date should be visible
    assert bool(sliced.tradable.loc[target_date, "510300.SH"]) is True
    assert bool(sliced.tradable.loc[target_date, "2800.HK"]) is True

    # US SPY bar on target_date must be masked out and carried from previous day
    assert bool(sliced.tradable.loc[target_date, "SPY"]) is False
    prev_spy = float(panel.adj_close.loc[panel.dates[-2], "SPY"])
    assert float(sliced.adj_close.loc[target_date, "SPY"]) == pytest.approx(prev_spy, rel=1e-12)


@pytest.mark.parametrize("strategy_name", ["dual_momentum", "trend_risk_parity"])
def test_zero_lookahead_future_truncation_invariance(
    sample_universe: UniverseConfig,
    sample_settings: SettingsConfig,
    strategy_name: str,
) -> None:
    """Modifying all prices strictly after decision date T must produce bit-identical weights on T."""
    panel_full = build_synthetic_panel(sample_universe, n_days=260, seed=11)
    cutoff_idx = 210
    cutoff_date = panel_full.dates[cutoff_idx]
    as_of_utc = datetime(cutoff_date.year, cutoff_date.month, cutoff_date.day, 22, 0, tzinfo=UTC)

    # Create a mutated copy where all future prices (> cutoff_idx) explode 10x
    panel_mutated = build_synthetic_panel(sample_universe, n_days=260, seed=11)
    future_dates = panel_mutated.dates[cutoff_idx + 1 :]
    panel_mutated.adj_close.loc[future_dates] *= 10.0
    panel_mutated.adj_close_base.loc[future_dates] *= 10.0
    panel_mutated.adj_open_base.loc[future_dates] *= 10.0

    strat = build_strategy(strategy_name, sample_settings)
    w_full = strat.generate_weights(as_of_utc, panel_full.slice_as_of(as_of_utc), sample_universe.instruments)
    w_mut = strat.generate_weights(as_of_utc, panel_mutated.slice_as_of(as_of_utc), sample_universe.instruments)

    assert w_full.keys() == w_mut.keys()
    for sym in w_full:
        assert np.isclose(w_full[sym], w_mut[sym], rtol=0.0, atol=1e-15)


def test_backtest_executes_strictly_after_decision_date(
    sample_universe: UniverseConfig,
    sample_settings: SettingsConfig,
) -> None:
    """Every trade in the blotter must satisfy exec_date > decision_date."""
    panel = build_synthetic_panel(sample_universe, n_days=260, seed=21)
    bt = CrossMarketBacktester(settings=sample_settings, universe=sample_universe)
    strat = build_strategy("dual_momentum", sample_settings)
    res = bt.run(panel, strat)

    assert not res.trades.empty
    assert (res.trades["exec_date"] > res.trades["decision_date"]).all()
