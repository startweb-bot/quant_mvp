from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from quant_mvp.config import (
    FomcMeetingConfig,
    MacroCalendarConfig,
    load_earnings_calendar,
)
from quant_mvp.data.providers.earnings_provider import EARNINGS_COLUMNS
from quant_mvp.data.store import DuckDBStore
from quant_mvp.watch.earnings_monitor import (
    build_events_and_earnings_report,
    compute_earnings_seasons_schedule,
    compute_fomc_window_status,
)


def _sample_fomc_cal() -> MacroCalendarConfig:
    return MacroCalendarConfig(
        fomc_meetings=[
            FomcMeetingConfig(start_date="2026-12-08", decision_date="2026-12-09", has_sep=True, note="Dec 2026"),
            FomcMeetingConfig(start_date="2027-01-26", decision_date="2027-01-27", has_sep=False, note="Jan 2027"),
            FomcMeetingConfig(start_date="2027-03-16", decision_date="2027-03-17", has_sep=True, note="Mar 2027"),
        ]
    )


def test_fomc_window_detects_gap_blackout_and_fomc_week() -> None:
    cal = _sample_fomc_cal()

    # Dec 26, 2026 -> 32 days before Jan 27, 2027 (blackout starts 2nd Sat before Jan 26 = Jan 16)
    gap = compute_fomc_window_status(cal, date(2026, 12, 26))
    assert gap.window_state == "WINDOW_GAP"
    assert gap.is_gap is True
    assert gap.is_blackout is False
    assert gap.days_until_decision == 32
    assert gap.blackout_start == "2027-01-16"
    assert gap.days_until_blackout == 21

    # Jan 18, 2027 -> inside official FOMC blackout period
    blk = compute_fomc_window_status(cal, date(2027, 1, 18))
    assert blk.window_state == "BLACKOUT"
    assert blk.is_blackout is True
    assert blk.is_gap is False

    # Jan 25, 2027 -> FOMC decision week (2 days away)
    wk = compute_fomc_window_status(cal, date(2027, 1, 25))
    assert wk.window_state == "FOMC_WEEK"
    assert wk.days_until_decision == 2


def test_earnings_seasons_detects_off_season_pre_season_and_in_season() -> None:
    cfg = load_earnings_calendar()
    assert len(cfg.seasons) == 4
    assert len(cfg.focus_stocks) >= 24

    # Dec 26, 2026 -> OFF_SEASON (gap between Q3 and Q4)
    off = compute_earnings_seasons_schedule(cfg, date(2026, 12, 26))
    assert off.phase == "OFF_SEASON"
    assert off.is_gap is True
    assert off.next_season_start == "2027-01-13"
    assert off.days_until_next_season == 18
    assert len(off.schedule) == 8  # 4 seasons + 4 gaps

    # Jan 8, 2027 -> PRE_SEASON (5 days before Jan 13)
    pre = compute_earnings_seasons_schedule(cfg, date(2027, 1, 8))
    assert pre.phase == "PRE_SEASON"
    assert pre.is_gap is True
    assert pre.days_until_next_season == 5

    # Jan 20, 2027 -> IN_SEASON (2026 Q4 peak)
    ins = compute_earnings_seasons_schedule(cfg, date(2027, 1, 20))
    assert ins.phase == "IN_SEASON"
    assert ins.is_gap is False
    assert "Q4" in ins.current_label


def test_events_and_earnings_report_and_duckdb_roundtrip(tmp_path: Path) -> None:
    store = DuckDBStore(data_dir=tmp_path / "data")
    now_ts = pd.Timestamp(datetime.now(UTC))
    df_jpm = pd.DataFrame(
        [
            {"symbol": "JPM", "earnings_date": "2027-01-14", "eps_estimate": 5.81, "reported_eps": None, "surprise_pct": None, "is_upcoming": True, "updated_at": now_ts},
            {"symbol": "JPM", "earnings_date": "2026-10-13", "eps_estimate": 5.94, "reported_eps": 5.75, "surprise_pct": -3.24, "is_upcoming": False, "updated_at": now_ts},
        ]
    )[EARNINGS_COLUMNS]
    df_nvda = pd.DataFrame(
        [
            {"symbol": "NVDA", "earnings_date": "2027-02-24", "eps_estimate": 2.87, "reported_eps": None, "surprise_pct": None, "is_upcoming": True, "updated_at": now_ts},
            {"symbol": "NVDA", "earnings_date": "2026-11-17", "eps_estimate": 2.48, "reported_eps": 2.68, "surprise_pct": 8.28, "is_upcoming": False, "updated_at": now_ts},
        ]
    )[EARNINGS_COLUMNS]
    store.upsert_earnings("JPM", df_jpm)
    store.upsert_earnings("NVDA", df_nvda)
    store.refresh_views()

    report = build_events_and_earnings_report(
        earnings_cfg=load_earnings_calendar(),
        earnings_df=store.read_earnings(),
        macro_calendar=_sample_fomc_cal(),
        reference_date=date(2026, 12, 26),
    )
    assert report.market_window_state == "DUAL_GAP"
    assert "空窗" in report.market_window_label
    assert report.upcoming_21d_count == 1  # JPM is 19 days away
    jpm = next(r for r in report.stocks if r.symbol == "JPM")
    assert jpm.days_until == 19
    assert jpm.countdown_status == "UPCOMING_21D"
    assert jpm.last_surprise_pct == -3.24
    # Upcoming events timeline starts with Q4 season start (18d), then JPM (19d), then FOMC blackout (21d), then FOMC (32d)
    assert report.upcoming_events[0].event_type == "EARNINGS_SEASON"
    assert report.upcoming_events[0].days_until == 18
    assert any(ev.event_type == "FOMC" and ev.days_until == 32 for ev in report.upcoming_events)


def test_global_events_7_categories_clash_weeks_and_usdjpy_carry_alert(tmp_path: Path) -> None:
    from quant_mvp.config import (
        WatchAlertConfig,
        WatchItemConfig,
        WatchlistConfig,
        load_global_events,
        load_macro_calendar,
    )
    from quant_mvp.data.models import BAR_COLUMNS
    from quant_mvp.watch.digest import build_market_watch_digest
    from quant_mvp.watch.macro_monitor import build_macro_monitor_report

    ge = load_global_events()
    cats = {e.category for e in ge.events}
    assert cats == {
        "us_macro_release",
        "cn_hk_policy",
        "global_cb",
        "market_structure",
        "tech_ai_event",
        "sec_13f_deadline",
        "opec_energy",
    }

    report = build_events_and_earnings_report(
        earnings_cfg=load_earnings_calendar(),
        earnings_df=pd.DataFrame(),
        macro_calendar=load_macro_calendar(),
        reference_date=date(2026, 12, 26),
        global_events_cfg=ge,
    )
    assert len(report.global_events) >= 60
    assert report.global_events_30d_count >= 5
    # Verify high-vol clash weeks detected (including Mar 2027 super week: GTC + FOMC SEP + BOJ + Quadruple Witching)
    assert len(report.high_vol_weeks) >= 4
    mar_super = next((w for w in report.high_vol_weeks if w.week_start == "2027-03-15"), None)
    assert mar_super is not None
    assert mar_super.risk_level == "EXTREME"
    assert mar_super.catalyst_count >= 3

    # Test USDJPY sharp drop triggers Yen Carry-Trade unwind ALERT across digest & macro_monitor
    days = pd.bdate_range("2026-11-01", periods=30)
    jpy_vals = [155.0] * 28 + [154.0, 150.5]  # -2.27% 1D drop -> ALERT
    df_jpy = pd.DataFrame(
        {
            "symbol": "USDJPY",
            "market": "US",
            "currency": "USD",
            "trade_date": days,
            "close_utc": [pd.Timestamp(d, tz="UTC") for d in days],
            "open": jpy_vals,
            "high": jpy_vals,
            "low": jpy_vals,
            "close": jpy_vals,
            "adj_close": jpy_vals,
            "adj_factor": [1.0] * len(days),
            "volume": [0.0] * len(days),
            "source": "test",
        }
    )[BAR_COLUMNS]
    wl = WatchlistConfig(
        items=[
            WatchItemConfig(
                symbol="USDJPY",
                provider_symbol="JPY=X",
                name="USD/JPY",
                market="US",
                currency="USD",
                category="macro",
                close_tz="UTC",
            )
        ]
    )
    digest = build_market_watch_digest(
        bars_df=df_jpy,
        watchlist=wl,
        alert_cfg=WatchAlertConfig(),
        archive_dir=tmp_path / "watch",
    )
    assert digest.macro.carry_unwind_state == "ALERT"
    assert any(a.alert_type == "CARRY_UNWIND" and a.severity == "HIGH" for a in digest.alerts)

    macro_rep = build_macro_monitor_report(
        macro_df=pd.DataFrame(),
        watch_df=df_jpy,
        calendar=load_macro_calendar(),
        alert_cfg=WatchAlertConfig(),
        reference_date=date(2026, 12, 26),
    )
    assert macro_rep.market_macro.carry_unwind_state == "ALERT"
    assert any(a.alert_type == "CARRY_UNWIND" for a in macro_rep.alerts)
