from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from quant_mvp.config import load_risk_radar_2027
from quant_mvp.data.models import BAR_COLUMNS, FX_COLUMNS
from quant_mvp.data.providers.capex_provider import CAPEX_COLUMNS
from quant_mvp.data.providers.fred_provider import MACRO_COLUMNS
from quant_mvp.data.store import DuckDBStore
from quant_mvp.watch.risk_radar import build_risk_radar_2027_report


def test_risk_radar_2027_triggers_inflation_capex_and_policy_alerts(tmp_path: Path) -> None:
    store = DuckDBStore(data_dir=tmp_path / "data")
    now_ts = pd.Timestamp(datetime.now(UTC))

    # Seed FRED: oil $92, 5Y breakeven 2.85%, core services CPI +4.2% YoY, core PCE +3.3% YoY
    months = pd.date_range("2025-10-01", periods=14, freq="MS")
    svc_vals = [400.0 * (1.0 + 0.042 * (i / 12.0)) for i in range(len(months))]
    pce_vals = [120.0 * (1.0 + 0.033 * (i / 12.0)) for i in range(len(months))]
    store.upsert_macro_series("CUSR0000SASLE", pd.DataFrame({"series_id": "CUSR0000SASLE", "obs_date": months, "value": svc_vals, "source": "fred"})[MACRO_COLUMNS])
    store.upsert_macro_series("PCEPILFE", pd.DataFrame({"series_id": "PCEPILFE", "obs_date": months, "value": pce_vals, "source": "fred"})[MACRO_COLUMNS])
    days = pd.bdate_range("2026-11-01", periods=30)
    store.upsert_macro_series("DCOILWTICO", pd.DataFrame({"series_id": "DCOILWTICO", "obs_date": days, "value": [75.0 + i * 0.6 for i in range(len(days))], "source": "fred"})[MACRO_COLUMNS])
    store.upsert_macro_series("T5YIE", pd.DataFrame({"series_id": "T5YIE", "obs_date": days, "value": [2.85] * len(days), "source": "fred"})[MACRO_COLUMNS])

    # Seed Hyperscaler CapEx with MSFT QoQ contraction (-15%)
    msft_cap = pd.DataFrame(
        [
            {"symbol": "MSFT", "quarter_end": "2026-09-30", "capex_usd_b": 30.0, "revenue_usd_b": 80.0, "capex_to_rev": 0.375, "updated_at": now_ts},
            {"symbol": "MSFT", "quarter_end": "2026-06-30", "capex_usd_b": 35.5, "revenue_usd_b": 78.0, "capex_to_rev": 0.455, "updated_at": now_ts},
        ]
    )[CAPEX_COLUMNS]
    store.upsert_capex("MSFT", msft_cap)

    # Seed minimal watchlist & FX bars
    wdays = pd.bdate_range("2026-01-02", periods=220)
    for sym, vals in [
        ("^GSPC", [5500.0 + i for i in range(len(wdays))]),
        ("^TNX", [5.05] * len(wdays)),
        ("DX-Y.NYB", [106.5] * len(wdays)),
        ("^SOX", [5000.0 - i * 4.0 for i in range(len(wdays))]),
        ("XLV", [145.0 - i * 0.1 for i in range(len(wdays))]),
    ]:
        df = pd.DataFrame(
            {
                "symbol": sym,
                "market": "US",
                "currency": "USD",
                "trade_date": wdays,
                "close_utc": [pd.Timestamp(d, tz="UTC") for d in wdays],
                "open": vals,
                "high": vals,
                "low": vals,
                "close": vals,
                "adj_close": vals,
                "adj_factor": [1.0] * len(wdays),
                "volume": [100_000.0] * len(wdays),
                "source": "test",
            }
        )[BAR_COLUMNS]
        store.upsert_watchlist_bars("US", sym, df)

    fx_df = pd.DataFrame(
        {
            "symbol": "USDCNY",
            "base_currency": "USD",
            "quote_currency": "CNY",
            "trade_date": wdays,
            "close_utc": [pd.Timestamp(d, tz="UTC") for d in wdays],
            "rate": [7.32] * len(wdays),
            "source": "test",
        }
    )[FX_COLUMNS]
    store.upsert_fx("USDCNY", fx_df)
    store.refresh_views()

    cfg = load_risk_radar_2027()
    report = build_risk_radar_2027_report(
        cfg=cfg,
        macro_df=store.read_macro_series(),
        watch_df=store.read_watchlist_bars(),
        fx_df=store.read_all_fx(),
        capex_df=store.read_capex(),
        reference_date=date(2026, 12, 26),
    )

    assert len(report.pillars) == 3
    by_id = {p.pillar_id: p for p in report.pillars}
    assert by_id["inflation_rebound"].level == "HIGH"
    assert by_id["ai_capex_slowdown"].level == "HIGH"
    assert any(c.symbol == "MSFT" and c.status == "DECEL" for c in report.capex_rows)
    assert by_id["policy_geopolitics"].score >= 50
    assert report.milestones[0].event_date == "2027-01-03"
