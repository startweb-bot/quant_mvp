from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from quant_mvp.config import DataQualityConfig, UniverseConfig
from quant_mvp.data.models import BAR_COLUMNS, FX_COLUMNS
from quant_mvp.data.quality import run_quality_checks
from quant_mvp.data.store import DuckDBStore
from tests.conftest import build_synthetic_panel


def test_duckdb_store_upsert_deduplicates_and_loads_panel(
    tmp_path: Path,
    sample_universe: UniverseConfig,
) -> None:
    store = DuckDBStore(data_dir=tmp_path)
    dates = pd.bdate_range("2024-01-02", periods=5)

    for inst in sample_universe.instruments:
        df = pd.DataFrame(
            {
                "symbol": inst.symbol,
                "market": inst.market,
                "currency": inst.currency,
                "trade_date": dates,
                "close_utc": [pd.Timestamp(inst.close_utc_for_date(d.date())) for d in dates],
                "open": [100.0, 101.0, 102.0, 103.0, 104.0],
                "high": [101.0, 102.0, 103.0, 104.0, 105.0],
                "low": [99.0, 100.0, 101.0, 102.0, 103.0],
                "close": [100.5, 101.5, 102.5, 103.5, 104.5],
                "adj_close": [100.5, 101.5, 102.5, 103.5, 104.5],
                "adj_factor": [1.0] * 5,
                "volume": [1000.0] * 5,
                "source": "test",
            }
        )[BAR_COLUMNS]
        assert store.upsert_bars(inst.market, inst.symbol, df) == 5
        # Re-upsert overlapping last 2 rows with updated close -> total must remain 5
        overlap = df.tail(2).copy()
        overlap.loc[overlap.index[-1], "close"] = 109.0
        overlap.loc[overlap.index[-1], "adj_close"] = 109.0
        assert store.upsert_bars(inst.market, inst.symbol, overlap) == 5

    for pair in sample_universe.fx_pairs:
        fx_df = pd.DataFrame(
            {
                "symbol": pair.symbol,
                "base_currency": pair.base_currency,
                "quote_currency": pair.quote_currency,
                "trade_date": dates,
                "close_utc": [pd.Timestamp(pair.close_utc_for_date(d.date())) for d in dates],
                "rate": [7.2 if pair.symbol == "USDCNY" else 0.92] * 5,
                "source": "test",
            }
        )[FX_COLUMNS]
        assert store.upsert_fx(pair.symbol, fx_df) == 5

    store.refresh_views()
    panel = store.load_panel(sample_universe, base_currency="CNY")
    assert len(panel.dates) == 5
    assert float(panel.adj_close.iloc[-1]["SPY"]) == 109.0
    assert float(panel.adj_close_base.iloc[-1]["SPY"]) == 109.0 * 7.2


def test_quality_gate_catches_invalid_prices_and_warnings(sample_universe: UniverseConfig) -> None:
    panel = build_synthetic_panel(sample_universe, n_days=80, start=date(2024, 1, 2), seed=5)
    cfg = DataQualityConfig(max_daily_abs_return=0.25, max_staleness_days=7, min_history_days=60)

    # Clean panel should pass
    ok_report = run_quality_checks(panel, sample_universe, cfg, reference_date=panel.dates[-1].date())
    assert ok_report.passed is True
    assert len(ok_report.errors) == 0

    # Inject a 40% jump (warning) and a negative price (hard error)
    panel.adj_close.iloc[40, panel.adj_close.columns.get_loc("SPY")] *= 1.45
    panel.adj_close.iloc[50, panel.adj_close.columns.get_loc("GLD")] = -5.0

    bad_report = run_quality_checks(
        panel,
        sample_universe,
        cfg,
        reference_date=datetime(2025, 1, 1, tzinfo=UTC).date(),
    )
    assert bad_report.passed is False
    assert any("GLD" in e for e in bad_report.errors)
    assert any("SPY" in w for w in bad_report.warnings)
    assert any("stale" in w for w in bad_report.warnings)
