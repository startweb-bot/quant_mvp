from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_mvp.backtest.engine import CrossMarketBacktester
from quant_mvp.config import (
    MacroRegimeConfig,
    SettingsConfig,
    UniverseConfig,
    WatchAlertConfig,
    WatchItemConfig,
    WatchlistConfig,
    load_watchlist,
)
from quant_mvp.data.models import BAR_COLUMNS
from quant_mvp.data.store import DuckDBStore
from quant_mvp.strategies import build_strategy
from quant_mvp.strategies.macro_regime import MacroPanel, MacroRegimeOverlay
from quant_mvp.watch.digest import build_market_watch_digest
from tests.conftest import build_synthetic_panel


def _make_watch_bars(
    symbol: str,
    market: str,
    currency: str,
    closes: list[float],
    volumes: list[float] | None = None,
    start: date = date(2025, 1, 2),
) -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=len(closes))
    vols = volumes or [1_000_000.0] * len(closes)
    close_utc = [
        pd.Timestamp(f"{d.date().isoformat()}T{'20:00:00Z' if market == 'US' else '08:00:00Z'}")
        for d in dates
    ]
    return pd.DataFrame(
        {
            "symbol": symbol,
            "market": market,
            "currency": currency,
            "trade_date": dates,
            "close_utc": close_utc,
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "adj_close": closes,
            "adj_factor": [1.0] * len(closes),
            "volume": vols,
            "source": "test",
        }
    )[BAR_COLUMNS]


def test_watchlist_config_and_duckdb_store_roundtrip(tmp_path: Path) -> None:
    wl = load_watchlist()
    syms = wl.by_symbol()
    assert "^VIX" in syms and "^GSPC" in syms and "^SOX" in syms and "^HSI" in syms and "NVDA" in syms and "0700.HK" in syms
    assert "XLV" in syms and "AVGO" in syms and "0981.HK" in syms and "1211.HK" in syms

    store = DuckDBStore(data_dir=tmp_path)
    df = _make_watch_bars("NVDA", "US", "USD", [100.0, 102.0, 104.0, 106.0])
    assert store.upsert_watchlist_bars("US", "NVDA", df) == 4
    # Re-upsert overlapping rows -> stays 4
    assert store.upsert_watchlist_bars("US", "NVDA", df.tail(2)) == 4
    store.refresh_views()
    loaded = store.read_watchlist_bars(symbols=["NVDA"])
    assert len(loaded) == 4


def test_market_watch_digest_detects_anomalies_and_macro_regime(tmp_path: Path) -> None:
    wl = WatchlistConfig(
        items=[
            WatchItemConfig(symbol="^GSPC", provider_symbol="^GSPC", name="S&P 500", market="US", currency="USD", category="index", close_tz="America/New_York"),
            WatchItemConfig(symbol="^VIX", provider_symbol="^VIX", name="VIX", market="US", currency="USD", category="macro", close_tz="America/New_York"),
            WatchItemConfig(symbol="^TNX", provider_symbol="^TNX", name="10Y Yield", market="US", currency="USD", category="macro", close_tz="America/New_York"),
            WatchItemConfig(symbol="HYG", provider_symbol="HYG", name="HYG", market="US", currency="USD", category="sector_etf", close_tz="America/New_York"),
            WatchItemConfig(symbol="IEF", provider_symbol="IEF", name="IEF", market="US", currency="USD", category="sector_etf", close_tz="America/New_York"),
            WatchItemConfig(symbol="0700.HK", provider_symbol="0700.HK", name="腾讯控股", market="HK", currency="HKD", category="leader", close_tz="Asia/Hong_Kong"),
        ]
    )

    n = 70
    # S&P drops 3.5% on last day (index alert >= 2% + crosses below MA60)
    sp = [100.0] * (n - 1) + [96.5]
    # VIX spikes from 20 -> 33 (both STRESS >= 30 and 1d jump >= 15%)
    vix = [18.0] * (n - 2) + [20.0, 33.0]
    # TNX jumps +60 bps over 20 days (4.00 -> 4.60)
    tnx = [4.00] * (n - 1) + [4.60]
    # HYG/IEF ratio drops below 60d MA -> RISK-OFF
    hyg = [80.0] * (n - 1) + [74.0]
    ief = [100.0] * n
    # Tencent surges +6.5% on 3x volume -> leader big move + volume surge + 52w high
    tencent = [350.0] * (n - 1) + [372.75]
    tencent_vol = [1_000_000.0] * (n - 1) + [3_500_000.0]

    bars = pd.concat(
        [
            _make_watch_bars("^GSPC", "US", "USD", sp),
            _make_watch_bars("^VIX", "US", "USD", vix),
            _make_watch_bars("^TNX", "US", "USD", tnx),
            _make_watch_bars("HYG", "US", "USD", hyg),
            _make_watch_bars("IEF", "US", "USD", ief),
            _make_watch_bars("0700.HK", "HK", "HKD", tencent, volumes=tencent_vol),
        ],
        ignore_index=True,
    )

    digest = build_market_watch_digest(
        bars_df=bars,
        watchlist=wl,
        alert_cfg=WatchAlertConfig(),
        session="all",
        archive_dir=tmp_path,
    )

    assert digest.macro.vix_state == "STRESS"
    assert digest.macro.credit_state == "RISK-OFF"
    assert digest.macro.tnx_change_20d_bps == pytest.approx(60.0)

    alert_msgs = "\n".join(a.message for a in digest.alerts)
    assert "VIX" in alert_msgs
    assert "0700.HK" in alert_msgs
    assert "放量异动" in alert_msgs
    assert "^GSPC" in alert_msgs
    assert "HYG/IEF" in alert_msgs
    # Focused US/HK single-day gain detection
    assert any(a.symbol == "0700.HK" and a.alert_type == "DAILY_GAIN" for a in digest.gain_alerts)
    assert digest.hk_top_gainers[0].symbol == "0700.HK"
    assert "美股 & 港股单日涨幅重点检测" in digest.gains_markdown
    assert len(list(tmp_path.glob("*.md"))) == 1
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_macro_regime_overlay_causality_and_scaling(sample_universe: UniverseConfig) -> None:
    """MacroRegimeOverlay must never see macro bars closed after as_of_utc, and must scale sleeves correctly."""
    n = 70
    vix = [16.0] * (n - 1) + [35.0]  # Last day VIX spikes to 35 at 20:00 UTC
    tnx = [4.00] * (n - 1) + [4.70]  # Last day TNX jumps +70bps at 20:00 UTC
    hyg = [80.0] * (n - 1) + [75.0]
    ief = [100.0] * n

    bars = pd.concat(
        [
            _make_watch_bars("^VIX", "US", "USD", vix),
            _make_watch_bars("^TNX", "US", "USD", tnx),
            _make_watch_bars("HYG", "US", "USD", hyg),
            _make_watch_bars("IEF", "US", "USD", ief),
        ],
        ignore_index=True,
    )
    mp = MacroPanel.from_bars(bars)
    last_dt = mp.close.index[-1].date()

    cfg = MacroRegimeConfig(
        enabled=True,
        vix_caution=25.0,
        vix_stress=32.0,
        vix_stress_scale=0.50,
        credit_ma_window=60,
        credit_risk_off_scale=0.80,
        tnx_lookback_days=20,
        tnx_shock_bps=50.0,
        tnx_bond_scale=0.50,
        min_risky_scale=0.35,
    )
    overlay = MacroRegimeOverlay(cfg)

    # 1. Before US close (10:00 UTC on last_dt): shock MUST NOT be visible -> scales remain 1.0
    midday_utc = datetime(last_dt.year, last_dt.month, last_dt.day, 10, 0, tzinfo=UTC)
    r_scale_pre, b_scale_pre, _ = overlay.evaluate_scales(midday_utc, mp)
    assert r_scale_pre == pytest.approx(1.0)
    assert b_scale_pre == pytest.approx(1.0)

    # 2. After US close (22:00 UTC on last_dt): VIX 35 (0.50) * Credit Risk-Off (0.80) = 0.40, TNX shock -> bond 0.50
    eod_utc = datetime(last_dt.year, last_dt.month, last_dt.day, 22, 0, tzinfo=UTC)
    r_scale_post, b_scale_post, _ = overlay.evaluate_scales(eod_utc, mp)
    assert r_scale_post == pytest.approx(0.40)
    assert b_scale_post == pytest.approx(0.50)

    # Apply to portfolio weights: equity scaled by 0.40, gold untouched
    by_sym = sample_universe.by_symbol()
    adj_w = overlay.apply({"SPY": 0.50, "GLD": 0.30}, by_sym, as_of_utc=eod_utc, macro_panel=mp)
    assert adj_w["SPY"] == pytest.approx(0.20)
    assert adj_w["GLD"] == pytest.approx(0.30)


def test_backtest_with_macro_overlay_end_to_end(
    sample_universe: UniverseConfig,
    sample_settings: SettingsConfig,
) -> None:
    panel = build_synthetic_panel(sample_universe, n_days=260, start=date(2023, 1, 2), seed=77)
    n = len(panel.dates)
    vix = list(np.linspace(15.0, 34.0, n))
    tnx = [4.0] * n
    hyg = list(np.linspace(82.0, 75.0, n))
    ief = [100.0] * n
    macro_bars = pd.concat(
        [
            _make_watch_bars("^VIX", "US", "USD", vix, start=date(2023, 1, 2)),
            _make_watch_bars("^TNX", "US", "USD", tnx, start=date(2023, 1, 2)),
            _make_watch_bars("HYG", "US", "USD", hyg, start=date(2023, 1, 2)),
            _make_watch_bars("IEF", "US", "USD", ief, start=date(2023, 1, 2)),
        ],
        ignore_index=True,
    )
    mp = MacroPanel.from_bars(macro_bars)

    sample_settings.macro_regime.enabled = True
    bt = CrossMarketBacktester(settings=sample_settings, universe=sample_universe)
    res = bt.run(
        panel,
        build_strategy("trend_risk_parity", sample_settings),
        macro_panel=mp,
        strategy_name_override="trend_risk_parity+macro",
    )
    assert res.strategy_name == "trend_risk_parity+macro"
    assert res.metadata["macro_overlay_enabled"] is True
    assert len(res.nav) == n
