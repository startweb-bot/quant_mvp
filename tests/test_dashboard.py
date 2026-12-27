from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from quant_mvp.config import SettingsConfig, UniverseConfig, WatchItemConfig, WatchlistConfig
from quant_mvp.data.models import BAR_COLUMNS, FX_COLUMNS
from quant_mvp.data.store import DuckDBStore
from quant_mvp.reporting.dashboard import build_dashboard_report


def test_build_dashboard_report_generates_complete_html(
    tmp_path: Path,
    sample_universe: UniverseConfig,
    sample_settings: SettingsConfig,
) -> None:
    store = DuckDBStore(data_dir=tmp_path / "data")
    dates = pd.bdate_range("2023-01-02", periods=240)

    for idx, inst in enumerate(sample_universe.instruments):
        base = 100.0 + idx * 5.0
        closes = [base * (1.0 + 0.0005 * i) for i in range(len(dates))]
        df = pd.DataFrame(
            {
                "symbol": inst.symbol,
                "market": inst.market,
                "currency": inst.currency,
                "trade_date": dates,
                "close_utc": [pd.Timestamp(inst.close_utc_for_date(d.date())) for d in dates],
                "open": closes,
                "high": [c * 1.01 for c in closes],
                "low": [c * 0.99 for c in closes],
                "close": closes,
                "adj_close": closes,
                "adj_factor": [1.0] * len(dates),
                "volume": [100_000.0] * len(dates),
                "source": "test",
            }
        )[BAR_COLUMNS]
        store.upsert_bars(inst.market, inst.symbol, df)

    for pair in sample_universe.fx_pairs:
        fx_df = pd.DataFrame(
            {
                "symbol": pair.symbol,
                "base_currency": pair.base_currency,
                "quote_currency": pair.quote_currency,
                "trade_date": dates,
                "close_utc": [pd.Timestamp(pair.close_utc_for_date(d.date())) for d in dates],
                "rate": [7.1 if pair.symbol == "USDCNY" else 0.91] * len(dates),
                "source": "test",
            }
        )[FX_COLUMNS]
        store.upsert_fx(pair.symbol, fx_df)

    # Also seed minimal watchlist macro/index bars
    wl = WatchlistConfig(
        items=[
            WatchItemConfig(symbol="^GSPC", provider_symbol="^GSPC", name="S&P 500", market="US", currency="USD", category="index", close_tz="America/New_York"),
            WatchItemConfig(symbol="^VIX", provider_symbol="^VIX", name="VIX", market="US", currency="USD", category="macro", close_tz="America/New_York"),
            WatchItemConfig(symbol="^HSI", provider_symbol="^HSI", name="HSI", market="HK", currency="HKD", category="index", close_tz="Asia/Hong_Kong"),
        ]
    )
    for item in wl.items:
        vals = [18.0] * len(dates) if item.symbol == "^VIX" else [5000.0 + i * 2.0 for i in range(len(dates))]
        inst = item.to_instrument()
        wdf = pd.DataFrame(
            {
                "symbol": item.symbol,
                "market": item.market,
                "currency": item.currency,
                "trade_date": dates,
                "close_utc": [pd.Timestamp(inst.close_utc_for_date(d.date())) for d in dates],
                "open": vals,
                "high": vals,
                "low": vals,
                "close": vals,
                "adj_close": vals,
                "adj_factor": [1.0] * len(dates),
                "volume": [10_000.0] * len(dates),
                "source": "test",
            }
        )[BAR_COLUMNS]
        store.upsert_watchlist_bars(item.market, item.symbol, wdf)

    store.refresh_views()
    out_dir = tmp_path / "reports" / "dashboard"
    index_path = build_dashboard_report(
        store=store,
        settings=sample_settings,
        universe=sample_universe,
        watchlist=wl,
        start_date=date(2023, 1, 2),
        output_dir=out_dir,
        reports_root=tmp_path / "reports",
        state_path=tmp_path / "data" / "state" / "portfolio_state.json",
    )

    assert index_path.exists()
    content = index_path.read_text(encoding="utf-8")
    assert "Quant MVP" in content
    assert "trend_risk_parity" in content
    assert "tab-overview" in content
    assert "bt-health-section" in content
    assert "bt-frontier-section" in content
    assert "bt-calendar-section" in content
    assert "bt-attribution-section" in content
    assert "bt-drawdown-section" in content
    assert "bt-trades-section" in content
    assert "tab-watch" in content
    assert "tab-macro" in content
    assert "fomc-banner" in content
    assert "events-countdown-section" in content
    assert "high-vol-weeks-box" in content
    assert "global-events-section" in content
    assert "global-event-filters" in content
    assert "USDJPY" in content
    assert "earnings-seasons-section" in content
    assert "earnings-calendar-section" in content
    assert "guidance-section" in content
    assert "sec-disclosures-section" in content
    assert "risk-radar-2027-section" in content
    assert "tab-signals" in content
    assert "inst-13f-section" in content
    assert "bull-bear-short-section" in content
    assert "popular-etf-section" in content
    assert "strategy-matrix-table" in content
    assert "tab-factors" in content
    assert "factor-live-verdict" in content
    assert "factor-impact-section" in content
    assert "winrate-studio-section" in content
    assert "cond-cards" in content
    assert "tab-archives" in content
    assert "daily-briefing" in content
    assert "watch-search" in content
    assert "fund-xray-search" in content
    assert "data-health-section" in content
    assert "export-json-btn" in content
    assert "back-to-top" in content
    assert "sub-tabs" in content
    assert "ticker-strip" in content
    assert "activateSubTab" in content
    assert "us-hk-gain-watch" in content
    assert "sector-heatmap" in content
    assert "daily-movers" in content
    assert "^GSPC" in content
