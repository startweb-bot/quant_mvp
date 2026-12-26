from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from quant_mvp.config import FomcMeetingConfig, MacroCalendarConfig, load_macro_calendar
from quant_mvp.data.models import BAR_COLUMNS
from quant_mvp.data.providers.fred_provider import MACRO_COLUMNS, parse_fred_csv
from quant_mvp.data.store import DuckDBStore
from quant_mvp.watch.macro_monitor import build_macro_monitor_report


def _fred_rows(series_id: str, dates: pd.DatetimeIndex, values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series_id": series_id,
            "obs_date": dates,
            "value": values,
            "source": "fred",
        }
    )[MACRO_COLUMNS]


def _watch_rows(symbol: str, dates: pd.DatetimeIndex, closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": symbol,
            "market": "US",
            "currency": "USD",
            "trade_date": dates,
            "close_utc": [pd.Timestamp(f"{d.date().isoformat()}T20:00:00Z") for d in dates],
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "adj_close": closes,
            "adj_factor": [1.0] * len(closes),
            "volume": [0.0] * len(closes),
            "source": "test",
        }
    )[BAR_COLUMNS]


def test_fred_csv_parsing_and_duckdb_roundtrip(tmp_path: Path) -> None:
    csv_sample = "observation_date,CPIAUCSL\n2025-01-01,310.0\n2025-02-01,.\n2025-03-01,312.5\n"
    df = parse_fred_csv("CPIAUCSL", csv_sample)
    assert list(df.columns) == MACRO_COLUMNS
    assert len(df) == 2
    assert float(df.iloc[-1]["value"]) == pytest.approx(312.5)

    store = DuckDBStore(data_dir=tmp_path)
    assert store.upsert_macro_series("CPIAUCSL", df) == 2
    assert store.upsert_macro_series("CPIAUCSL", df.tail(1)) == 2
    store.refresh_views()
    loaded = store.read_macro_series(series_ids=["CPIAUCSL"])
    assert len(loaded) == 2


def test_macro_calendar_config_loads() -> None:
    cal = load_macro_calendar()
    assert len(cal.fomc_meetings) >= 12
    assert any(s.series_id == "PCEPILFE" for s in cal.fred_series)
    assert any(s.series_id == "T10Y2Y" for s in cal.fred_series)


def test_macro_monitor_computes_fomc_inflation_labor_and_alerts() -> None:
    cal = MacroCalendarConfig(
        fomc_meetings=[
            FomcMeetingConfig(start_date="2026-12-08", decision_date="2026-12-09", has_sep=True, note="Dec"),
            FomcMeetingConfig(start_date="2027-01-26", decision_date="2027-01-27", has_sep=True, note="Jan SEP"),
        ]
    )

    m_dates = pd.date_range("2025-01-01", periods=15, freq="MS")
    # Core PCE rises 3.2% YoY, CPI rises 3.1% YoY
    pce_vals = [100.0] * 14 + [103.2]
    cpi_vals = [300.0] * 13 + [308.0, 309.3]
    unrate_vals = [4.0] * 14 + [4.3]  # +0.3% single-month jump -> HIGH alert
    payems_vals = [158_000.0 + i * 180.0 for i in range(14)] + [158_000.0 + 13 * 180.0 + 75.0]  # +75k < 100k

    w_dates = pd.date_range("2026-11-01", periods=8, freq="W-SAT")
    icsa_vals = [220_000.0] * 7 + [265_000.0]  # 265k >= 250k alert

    d_dates = pd.bdate_range("2026-10-01", periods=65)
    macro_df = pd.concat(
        [
            _fred_rows("DFEDTARL", d_dates, [4.00] * 65),
            _fred_rows("DFEDTARU", d_dates, [4.25] * 65),
            _fred_rows("FEDFUNDS", m_dates, [4.12] * 15),
            _fred_rows("PCEPILFE", m_dates, pce_vals),
            _fred_rows("CPIAUCSL", m_dates, cpi_vals),
            _fred_rows("UNRATE", m_dates, unrate_vals),
            _fred_rows("PAYEMS", m_dates, payems_vals),
            _fred_rows("ICSA", w_dates, icsa_vals),
            _fred_rows("A191RL1Q225SBEA", pd.date_range("2026-01-01", periods=3, freq="QS"), [2.1, 2.4, 1.9]),
            _fred_rows("T10Y2Y", d_dates, [-0.15] * 65),  # Inverted yield curve
        ],
        ignore_index=True,
    )

    watch_df = pd.concat(
        [
            _watch_rows("^TNX", d_dates, [4.40] * 64 + [4.95]),       # +55bps jump & >= 4.75%
            _watch_rows("DX-Y.NYB", d_dates, [102.0] * 64 + [106.5]), # >= 105
            _watch_rows("^VIX", d_dates, [18.0] * 64 + [28.0]),       # ELEVATED + backwardation vs VIX3M=24
            _watch_rows("^VIX3M", d_dates, [22.0] * 64 + [24.0]),
        ],
        ignore_index=True,
    )

    report = build_macro_monitor_report(
        macro_df=macro_df,
        watch_df=watch_df,
        calendar=cal,
        reference_date=date(2027, 1, 24),  # 3 days before Jan 27 FOMC -> triggers countdown alert
    )

    assert report.fomc.days_until_next == 3
    assert report.fomc.fed_target_low == 4.00 and report.fomc.fed_target_high == 4.25
    assert report.inflation.core_pce_yoy == pytest.approx(3.2, abs=0.05)
    assert report.labor_economy.nfp_change_k == pytest.approx(75.0)
    assert report.labor_economy.initial_claims_k == pytest.approx(265.0)
    assert report.market_macro.yield_curve_state == "INVERTED"
    assert report.market_macro.vix_backwardation is True

    msgs = "\n".join(a.message for a in report.alerts)
    assert "FOMC" in msgs
    assert "核心 PCE" in msgs
    assert "失业率" in msgs
    assert "初请失业金" in msgs
    assert "新增非农" in msgs
    assert "10 年期美债" in msgs
    assert "倒挂" in msgs
    assert "美元指数" in msgs
    assert "VIX 期限结构倒挂" in msgs
