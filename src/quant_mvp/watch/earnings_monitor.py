from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant_mvp.config import EarningsCalendarConfig, GlobalEventsConfig, MacroCalendarConfig

GLOBAL_EVENT_CATEGORY_LABELS: dict[str, str] = {
    "us_macro_release": "📊 美国宏观数据",
    "cn_hk_policy": "🇨🇳 中国港股政策",
    "global_cb": "🇯🇵 BOJ 与全球央行",
    "market_structure": "⚡ 四巫日与指数调仓",
    "tech_ai_event": "🚀 AI 科技大会",
    "sec_13f_deadline": "🏛️ 13F 披露截止日",
    "opec_energy": "🛢️ OPEC+ 能源产量",
}


class FomcWindowStatus(BaseModel):
    window_state: str  # FOMC_WEEK | BLACKOUT | PRE_BLACKOUT | WINDOW_GAP
    window_label: str
    is_blackout: bool = False
    is_gap: bool = False
    next_start_date: str | None = None
    next_decision_date: str | None = None
    next_has_sep: bool = False
    days_until_decision: int | None = None
    blackout_start: str | None = None
    blackout_end: str | None = None
    days_until_blackout: int | None = None
    gap_start: str | None = None
    gap_end: str | None = None
    note: str = ""
    upcoming_meetings: list[dict[str, object]] = Field(default_factory=list)


class SeasonWindowItem(BaseModel):
    kind: str  # SEASON | GAP
    quarter: str
    label: str
    start_date: str
    end_date: str
    is_current: bool = False
    days_until_start: int | None = None
    days_until_end: int | None = None
    duration_days: int = 0
    note: str = ""


class EarningsSeasonStatus(BaseModel):
    phase: str  # IN_SEASON | PRE_SEASON | OFF_SEASON
    phase_label: str
    is_gap: bool = False
    current_label: str = ""
    current_start: str | None = None
    current_end: str | None = None
    days_elapsed: int | None = None
    days_remaining: int | None = None
    next_season_label: str | None = None
    next_season_start: str | None = None
    days_until_next_season: int | None = None
    note: str = ""
    schedule: list[SeasonWindowItem] = Field(default_factory=list)


class StockEarningsRow(BaseModel):
    symbol: str
    name: str
    market: str
    sector: str
    priority: int = 1
    next_earnings_date: str | None = None
    days_until: int | None = None
    countdown_status: str  # THIS_WEEK | UPCOMING_21D | SCHEDULED | TBD
    countdown_label: str
    season_tag: str = ""
    eps_estimate: float | None = None
    last_report_date: str | None = None
    last_eps_actual: float | None = None
    last_surprise_pct: float | None = None
    ret_5d: float | None = None
    ret_20d: float | None = None


class CountdownEvent(BaseModel):
    event_date: str
    days_until: int
    event_type: str  # FOMC | FOMC_BLACKOUT | EARNINGS_SEASON | STOCK_EARNINGS | GLOBAL_EVENT
    category: str = ""
    severity: str  # HIGH | MEDIUM | INFO
    title: str
    detail: str


class GlobalEventRow(BaseModel):
    event_date: str
    end_date: str | None = None
    days_until: int
    is_ongoing: bool = False
    category: str
    category_label: str
    severity: str
    market_impact: str
    title: str
    detail: str


class HighVolWeekAlert(BaseModel):
    week_id: str  # e.g. 2027-W11
    week_start: str
    week_end: str
    days_until: int
    risk_level: str  # EXTREME | HIGH
    risk_label: str
    catalyst_count: int
    events: list[str] = Field(default_factory=list)
    summary: str = ""


class EventsAndEarningsReport(BaseModel):
    as_of_date: str
    market_window_state: str  # DUAL_GAP | EARNINGS_ACTIVE | FOMC_ACTIVE | DUAL_ACTIVE
    market_window_label: str
    market_window_note: str
    fomc_window: FomcWindowStatus
    earnings_season: EarningsSeasonStatus
    stocks: list[StockEarningsRow] = Field(default_factory=list)
    upcoming_events: list[CountdownEvent] = Field(default_factory=list)
    global_events: list[GlobalEventRow] = Field(default_factory=list)
    high_vol_weeks: list[HighVolWeekAlert] = Field(default_factory=list)
    upcoming_7d_count: int = 0
    upcoming_21d_count: int = 0
    global_events_30d_count: int = 0
    markdown_summary: str = ""


def _fomc_blackout_bounds(start_dt: date, decision_dt: date) -> tuple[date, date]:
    """Official Federal Reserve FOMC blackout rule: 2nd Saturday before meeting start through Thursday after."""
    days_to_prev_sat = (start_dt.weekday() - 5) % 7
    if days_to_prev_sat == 0:
        days_to_prev_sat = 7
    blackout_start = start_dt - timedelta(days=days_to_prev_sat + 7)
    blackout_end = decision_dt + timedelta(days=1)
    return blackout_start, blackout_end


def compute_fomc_window_status(
    calendar: MacroCalendarConfig,
    reference_date: date,
) -> FomcWindowStatus:
    """Compute FOMC decision countdown, official blackout period, and inter-meeting gap status."""
    parsed: list[tuple[date, date, bool, str]] = []
    for m in calendar.fomc_meetings:
        parsed.append(
            (
                date.fromisoformat(m.start_date),
                date.fromisoformat(m.decision_date),
                bool(m.has_sep),
                m.note,
            )
        )
    parsed.sort(key=lambda x: x[1])

    prev_decision: date | None = None
    upcoming_rows: list[dict[str, object]] = []
    next_tuple: tuple[date, date, bool, str] | None = None

    for s_dt, d_dt, has_sep, note in parsed:
        b_start, b_end = _fomc_blackout_bounds(s_dt, d_dt)
        if d_dt < reference_date:
            prev_decision = d_dt
            continue
        if next_tuple is None:
            next_tuple = (s_dt, d_dt, has_sep, note)
        days_away = (d_dt - reference_date).days
        if days_away <= 7:
            st = "🔥 议息周"
        elif b_start <= reference_date <= b_end:
            st = "🔇 静默期"
        elif 0 < (b_start - reference_date).days <= 7:
            st = "⏰ 临近静默"
        else:
            st = "📭 议息空窗"
        upcoming_rows.append(
            {
                "start_date": s_dt.isoformat(),
                "decision_date": d_dt.isoformat(),
                "days_away": days_away,
                "blackout_start": b_start.isoformat(),
                "blackout_end": b_end.isoformat(),
                "has_sep": has_sep,
                "status_label": st,
                "note": note,
            }
        )

    if next_tuple is None:
        return FomcWindowStatus(
            window_state="WINDOW_GAP",
            window_label="📭 议息空窗期（待更新排期）",
            is_gap=True,
            upcoming_meetings=[],
        )

    s_dt, d_dt, has_sep, _ = next_tuple
    b_start, b_end = _fomc_blackout_bounds(s_dt, d_dt)
    days_dec = (d_dt - reference_date).days
    days_blk = (b_start - reference_date).days
    gap_start = (prev_decision + timedelta(days=2)).isoformat() if prev_decision else None
    gap_end = (b_start - timedelta(days=1)).isoformat()

    if days_dec <= 7:
        state = "FOMC_WEEK"
        label = f"🔥 FOMC 议息周（倒计时 {days_dec} 天）"
        is_blk = True
        is_gap = False
        note = f"美联储正处于议息决议窗口（{d_dt.isoformat()} 美东 14:00 公布决议），利率与纳指波动显著放大。"
    elif b_start <= reference_date <= b_end:
        state = "BLACKOUT"
        label = f"🔇 美联储静默期（距决议 {days_dec} 天）"
        is_blk = True
        is_gap = False
        note = f"官员禁言静默期（{b_start.isoformat()} → {b_end.isoformat()}），市场完全聚焦通胀/就业数据与点阵图预期。"
    elif 0 < days_blk <= 7:
        state = "PRE_BLACKOUT"
        label = f"⏰ 临近 FOMC 静默期（{days_blk} 天后禁言）"
        is_blk = False
        is_gap = False
        note = f"距美联储进入静默期仅剩 {days_blk} 天（{b_start.isoformat()}），官员密集放风窗口。"
    else:
        state = "WINDOW_GAP"
        label = f"📭 议息空窗期（距决议 {days_dec} 天 · 距静默期 {days_blk} 天）"
        is_blk = False
        is_gap = True
        note = f"处于两次议息之间的政策空窗期（至 {gap_end}），短期受联储决议扰动较小，重点盯通胀与就业数据。"

    return FomcWindowStatus(
        window_state=state,
        window_label=label,
        is_blackout=is_blk,
        is_gap=is_gap,
        next_start_date=s_dt.isoformat(),
        next_decision_date=d_dt.isoformat(),
        next_has_sep=has_sep,
        days_until_decision=days_dec,
        blackout_start=b_start.isoformat(),
        blackout_end=b_end.isoformat(),
        days_until_blackout=max(0, days_blk),
        gap_start=gap_start,
        gap_end=gap_end,
        note=note,
        upcoming_meetings=upcoming_rows[:8],
    )


def _season_dates(year: int, mmdd: str) -> date:
    m, d = [int(x) for x in mmdd.split("-")]
    # Handle leap-year Feb 28 cleanly
    return date(year, m, d)


def compute_earnings_seasons_schedule(
    cfg: EarningsCalendarConfig,
    reference_date: date,
) -> EarningsSeasonStatus:
    """Build rolling 4-season earnings + 4 blackout/off-season windows and detect current phase."""
    raw_seasons: list[tuple[date, date, str, str, str]] = []
    for yr in (reference_date.year - 1, reference_date.year, reference_date.year + 1):
        for rule in cfg.seasons:
            s_dt = _season_dates(yr, rule.start_mmdd)
            e_dt = _season_dates(yr, rule.end_mmdd)
            # Q4 season reported in Jan-Feb of year `yr` corresponds to fiscal year `yr - 1`
            fiscal_yr = yr - 1 if rule.quarter == "Q4" else yr
            full_label = f"{fiscal_yr} {rule.label}"
            raw_seasons.append((s_dt, e_dt, rule.quarter, full_label, rule.note))

    raw_seasons.sort(key=lambda x: x[0])

    # Interleave seasons and off-season gaps (空窗期)
    all_windows: list[SeasonWindowItem] = []
    for idx, (s_dt, e_dt, qtr, label, note) in enumerate(raw_seasons):
        is_curr = s_dt <= reference_date <= e_dt
        all_windows.append(
            SeasonWindowItem(
                kind="SEASON",
                quarter=qtr,
                label=label,
                start_date=s_dt.isoformat(),
                end_date=e_dt.isoformat(),
                is_current=is_curr,
                days_until_start=(s_dt - reference_date).days,
                days_until_end=(e_dt - reference_date).days,
                duration_days=(e_dt - s_dt).days + 1,
                note=note,
            )
        )
        if idx + 1 < len(raw_seasons):
            next_s, _, next_q, next_lbl, _ = raw_seasons[idx + 1]
            g_start = e_dt + timedelta(days=1)
            g_end = next_s - timedelta(days=1)
            if g_start <= g_end:
                g_curr = g_start <= reference_date <= g_end
                all_windows.append(
                    SeasonWindowItem(
                        kind="GAP",
                        quarter=f"{qtr}→{next_q}",
                        label=f"📭 财报空窗期（{qtr} 结束 → {next_lbl} 前）",
                        start_date=g_start.isoformat(),
                        end_date=g_end.isoformat(),
                        is_current=g_curr,
                        days_until_start=(g_start - reference_date).days,
                        days_until_end=(g_end - reference_date).days,
                        duration_days=(g_end - g_start).days + 1,
                        note="美股大盘业绩真空期，基本面催化偏少，行情多由宏观利率、流动性与板块轮动主导（部分港股/中概年报或季报仍零星披露）。",
                    )
                )

    # Keep a clean rolling 12-month slice (current window + next 7 windows = full 4 seasons + 4 gaps)
    curr_idx = next((i for i, w in enumerate(all_windows) if w.is_current), None)
    if curr_idx is None:
        curr_idx = next((i for i, w in enumerate(all_windows) if (w.days_until_end or -1) >= 0), 0)
    rolling = all_windows[curr_idx : curr_idx + 8]

    curr_win = all_windows[curr_idx] if all_windows else None
    next_season = next(
        (w for w in all_windows[curr_idx + 1 :] if w.kind == "SEASON"),
        None,
    )

    if curr_win is None:
        return EarningsSeasonStatus(
            phase="OFF_SEASON",
            phase_label="📭 财报空窗期",
            is_gap=True,
            schedule=rolling,
        )

    s_dt = date.fromisoformat(curr_win.start_date)
    e_dt = date.fromisoformat(curr_win.end_date)
    elapsed = max(0, (reference_date - s_dt).days + 1)
    remaining = max(0, (e_dt - reference_date).days)

    if curr_win.kind == "SEASON":
        phase = "IN_SEASON"
        phase_label = f"🔥 {curr_win.label}高峰期（剩 {remaining} 天）"
        is_gap = False
        note = f"当前处于 {curr_win.label}（{curr_win.start_date} → {curr_win.end_date}），已进行 {elapsed} 天，距本季高峰结束还有 {remaining} 天。"
        next_lbl = next_season.label if next_season else None
        next_start = next_season.start_date if next_season else None
        days_next = next_season.days_until_start if next_season else None
    else:
        days_next = next_season.days_until_start if next_season else remaining + 1
        next_lbl = next_season.label if next_season else "下一财报季"
        next_start = next_season.start_date if next_season else None
        if days_next is not None and days_next <= 10:
            phase = "PRE_SEASON"
            phase_label = f"⏳ 财报季临近（距 {next_lbl} 开启 {days_next} 天）"
            is_gap = True
            note = f"财报空窗期尾声（{curr_win.start_date} → {curr_win.end_date}），{days_next} 天后进入 {next_lbl}，资金开始博弈业绩前瞻。"
        else:
            phase = "OFF_SEASON"
            phase_label = f"📭 财报空窗期（距 {next_lbl} 开启 {days_next} 天）"
            is_gap = True
            note = f"当前处于业绩空窗期（{curr_win.start_date} → {curr_win.end_date}，已持续 {elapsed} 天），距 {next_lbl} 开启还有 {days_next} 天。"

    return EarningsSeasonStatus(
        phase=phase,
        phase_label=phase_label,
        is_gap=is_gap,
        current_label=curr_win.label,
        current_start=curr_win.start_date,
        current_end=curr_win.end_date,
        days_elapsed=elapsed,
        days_remaining=remaining,
        next_season_label=next_lbl,
        next_season_start=next_start,
        days_until_next_season=days_next,
        note=note,
        schedule=rolling,
    )


def _season_tag_for_date(dt: date) -> str:
    m = dt.month
    if m in (1, 2, 3):
        return f"{dt.year - 1}-Q4/年报"
    if m in (4, 5, 6):
        return f"{dt.year}-Q1"
    if m in (7, 8, 9):
        return f"{dt.year}-Q2/中报"
    return f"{dt.year}-Q3"


def _recent_returns_map(price_df: pd.DataFrame) -> dict[str, tuple[float | None, float | None]]:
    out: dict[str, tuple[float | None, float | None]] = {}
    if price_df.empty:
        return out
    for sym, grp in price_df.groupby("symbol"):
        s = (
            grp.sort_values("trade_date")
            .drop_duplicates("trade_date", keep="last")["adj_close"]
            .astype(float)
            .dropna()
        )
        r5 = float(s.iloc[-1] / s.iloc[-6] - 1.0) if len(s) > 5 and s.iloc[-6] > 0 else None
        r20 = float(s.iloc[-1] / s.iloc[-21] - 1.0) if len(s) > 20 and s.iloc[-21] > 0 else None
        out[str(sym).upper()] = (r5, r20)
    return out


def _compute_global_events_and_clash_weeks(
    global_events_cfg: GlobalEventsConfig | None,
    fomc_win: FomcWindowStatus,
    season_st: EarningsSeasonStatus,
    stock_rows: list[StockEarningsRow],
    ref_dt: date,
) -> tuple[list[GlobalEventRow], list[HighVolWeekAlert]]:
    """Build sorted 7-category global events list and detect multi-catalyst High-Volatility Event Weeks."""
    global_rows: list[GlobalEventRow] = []
    if global_events_cfg is not None:
        for ev in global_events_cfg.events:
            s_dt = date.fromisoformat(ev.event_date)
            e_dt = date.fromisoformat(ev.end_date) if ev.end_date else s_dt
            if e_dt < ref_dt:
                continue
            is_ongoing = s_dt <= ref_dt <= e_dt
            days_until = 0 if is_ongoing else (s_dt - ref_dt).days
            global_rows.append(
                GlobalEventRow(
                    event_date=ev.event_date,
                    end_date=ev.end_date,
                    days_until=days_until,
                    is_ongoing=is_ongoing,
                    category=ev.category,
                    category_label=GLOBAL_EVENT_CATEGORY_LABELS.get(ev.category, ev.category),
                    severity=ev.severity,
                    market_impact=ev.market_impact,
                    title=ev.title,
                    detail=ev.detail,
                )
            )
    global_rows.sort(key=lambda r: (r.days_until, 0 if r.severity == "HIGH" else 1, r.title))

    # Collect HIGH-impact catalysts across FOMC, 7 Global Categories, Earnings Season starts, and P1 Earnings
    # Group by ISO calendar week (Mon..Sun) to detect "高波动事件共振周"
    week_buckets: dict[tuple[int, int], list[tuple[date, str]]] = {}

    def _add_catalyst(dt_str: str, label: str) -> None:
        dt = date.fromisoformat(dt_str)
        if dt < ref_dt or (dt - ref_dt).days > 365:
            return
        iso = dt.isocalendar()
        key = (int(iso.year), int(iso.week))
        bucket = week_buckets.setdefault(key, [])
        if all(existing_lbl != label for _, existing_lbl in bucket):
            bucket.append((dt, label))

    for m in fomc_win.upcoming_meetings:
        d_str = str(m.get("decision_date") or "")
        if d_str:
            sep_tag = " (含SEP)" if m.get("has_sep") else ""
            _add_catalyst(d_str, f"🏛️ FOMC 利率决议{sep_tag} ({d_str[5:]})")

    for w in season_st.schedule:
        if w.kind == "SEASON" and w.days_until_start is not None and w.days_until_start >= 0:
            _add_catalyst(w.start_date, f"📊 {w.label}开启 ({w.start_date[5:]})")

    for r in stock_rows:
        if r.next_earnings_date and r.priority == 1 and r.days_until is not None and r.days_until >= 0:
            _add_catalyst(r.next_earnings_date, f"📈 {r.symbol} 财报 ({r.next_earnings_date[5:]})")

    for g in global_rows:
        if g.severity == "HIGH":
            short_title = g.title.split("（")[0].split("(")[0].strip()
            _add_catalyst(g.event_date, f"{short_title} ({g.event_date[5:]})")

    clash_weeks: list[HighVolWeekAlert] = []
    for (iso_yr, iso_wk), items in sorted(week_buckets.items()):
        if len(items) < 2:
            continue
        items.sort(key=lambda x: x[0])
        wk_mon = date.fromisocalendar(iso_yr, iso_wk, 1)
        wk_sun = date.fromisocalendar(iso_yr, iso_wk, 7)
        d_away = max(0, (wk_mon - ref_dt).days)
        cnt = len(items)
        if cnt >= 3:
            r_lvl = "EXTREME"
            r_lbl = f"🔴 超级核爆周 ({cnt} 大催化共振)"
            summ = "单周内 3 个及以上一级宏观/央行/科技或四巫日事件集中撞车，波动率极易脉冲放大，注意控制仓位与杠杆。"
        else:
            r_lvl = "HIGH"
            r_lbl = f"🟠 高波动共振周 ({cnt} 大催化叠加)"
            summ = "多项重磅数据/议息/财报集中于同一交易周，跨资产联动加剧，防范跳空缺口风险。"
        clash_weeks.append(
            HighVolWeekAlert(
                week_id=f"{iso_yr}-W{iso_wk:02d}",
                week_start=wk_mon.isoformat(),
                week_end=wk_sun.isoformat(),
                days_until=d_away,
                risk_level=r_lvl,
                risk_label=r_lbl,
                catalyst_count=cnt,
                events=[lbl for _, lbl in items],
                summary=summ,
            )
        )
    clash_weeks.sort(key=lambda w: w.days_until)
    return global_rows, clash_weeks


def build_events_and_earnings_report(
    earnings_cfg: EarningsCalendarConfig,
    earnings_df: pd.DataFrame,
    macro_calendar: MacroCalendarConfig,
    price_df: pd.DataFrame | None = None,
    reference_date: date | None = None,
    global_events_cfg: GlobalEventsConfig | None = None,
) -> EventsAndEarningsReport:
    """Build unified Four Earnings Seasons + FOMC Blackout/Gap + 7-Category Global Events + Clash Weeks report."""
    ref_dt = reference_date or datetime.now(UTC).date()
    fomc_win = compute_fomc_window_status(macro_calendar, ref_dt)
    season_st = compute_earnings_seasons_schedule(earnings_cfg, ref_dt)
    rets_map = _recent_returns_map(price_df if price_df is not None else pd.DataFrame())

    # Process 24 priority stocks
    stock_rows: list[StockEarningsRow] = []
    for st in earnings_cfg.focus_stocks:
        sub = (
            earnings_df[earnings_df["symbol"] == st.symbol].copy()
            if not earnings_df.empty
            else pd.DataFrame()
        )
        next_dt: date | None = None
        eps_est: float | None = None
        last_dt: date | None = None
        last_eps: float | None = None
        last_surp: float | None = None

        if not sub.empty:
            sub["earnings_date"] = pd.to_datetime(sub["earnings_date"]).dt.date
            # Upcoming rows: earnings_date >= ref_dt and reported_eps is NaN
            future = sub[sub["earnings_date"] >= ref_dt].sort_values("earnings_date", ascending=True)
            if not future.empty:
                f_row = future.iloc[0]
                next_dt = f_row["earnings_date"]
                if pd.notna(f_row.get("eps_estimate")):
                    eps_est = round(float(f_row["eps_estimate"]), 3)

            # Most recent reported row (< ref_dt with reported_eps present)
            past = sub[(sub["earnings_date"] < ref_dt) & (sub["reported_eps"].notna())].sort_values(
                "earnings_date", ascending=False
            )
            if not past.empty:
                p_row = past.iloc[0]
                last_dt = p_row["earnings_date"]
                last_eps = round(float(p_row["reported_eps"]), 3)
                if pd.notna(p_row.get("surprise_pct")) and np.isfinite(float(p_row["surprise_pct"])):
                    last_surp = round(float(p_row["surprise_pct"]), 2)

        days_until = (next_dt - ref_dt).days if next_dt is not None else None
        if days_until is None:
            cd_status = "TBD"
            cd_label = "📭 空窗待定"
        elif days_until == 0:
            cd_status = "THIS_WEEK"
            cd_label = "🔥 今日发布"
        elif days_until <= 7:
            cd_status = "THIS_WEEK"
            cd_label = f"🔥 倒计时 {days_until} 天"
        elif days_until <= 21:
            cd_status = "UPCOMING_21D"
            cd_label = f"⏰ 倒计时 {days_until} 天"
        else:
            cd_status = "SCHEDULED"
            cd_label = f"📅 倒计时 {days_until} 天"

        r5, r20 = rets_map.get(st.symbol.upper(), (None, None))
        stock_rows.append(
            StockEarningsRow(
                symbol=st.symbol,
                name=st.name,
                market=st.market,
                sector=st.sector,
                priority=st.priority,
                next_earnings_date=next_dt.isoformat() if next_dt else None,
                days_until=days_until,
                countdown_status=cd_status,
                countdown_label=cd_label,
                season_tag=_season_tag_for_date(next_dt) if next_dt else "",
                eps_estimate=eps_est,
                last_report_date=last_dt.isoformat() if last_dt else None,
                last_eps_actual=last_eps,
                last_surprise_pct=last_surp,
                ret_5d=round(r5, 4) if r5 is not None else None,
                ret_20d=round(r20, 4) if r20 is not None else None,
            )
        )

    stock_rows.sort(
        key=lambda r: (
            r.days_until if r.days_until is not None else 9999,
            r.priority,
            r.symbol,
        )
    )

    up_7d = sum(1 for r in stock_rows if r.days_until is not None and r.days_until <= 7)
    up_21d = sum(1 for r in stock_rows if r.days_until is not None and r.days_until <= 21)

    # Build unified chronological countdown timeline (FOMC + Blackout + Earnings Season + Key Stocks <= 75d)
    events: list[CountdownEvent] = []
    if fomc_win.next_decision_date and fomc_win.days_until_decision is not None:
        sep_note = "（含点阵图 SEP）" if fomc_win.next_has_sep else ""
        events.append(
            CountdownEvent(
                event_date=fomc_win.next_decision_date,
                days_until=fomc_win.days_until_decision,
                event_type="FOMC",
                severity="HIGH",
                title=f"🏛️ 美联储 FOMC 利率决议{sep_note}",
                detail=f"美东 14:00 公布利率决议 · 静默期 {fomc_win.blackout_start} → {fomc_win.blackout_end}",
            )
        )
    if fomc_win.blackout_start and fomc_win.days_until_blackout is not None and fomc_win.days_until_blackout > 0:
        events.append(
            CountdownEvent(
                event_date=fomc_win.blackout_start,
                days_until=fomc_win.days_until_blackout,
                event_type="FOMC_BLACKOUT",
                severity="MEDIUM",
                title="🔇 美联储进入议息前静默期",
                detail=f"官员禁止公开发表政策讲话，持续至 {fomc_win.blackout_end}",
            )
        )
    if season_st.is_gap and season_st.next_season_start and season_st.days_until_next_season is not None:
        events.append(
            CountdownEvent(
                event_date=season_st.next_season_start,
                days_until=season_st.days_until_next_season,
                event_type="EARNINGS_SEASON",
                severity="HIGH",
                title=f"📊 {season_st.next_season_label}开启（空窗期结束）",
                detail="银行股与半导体龙头率先披露，市场切换回业绩基本面定价",
            )
        )
    for r in stock_rows:
        if r.next_earnings_date and r.days_until is not None and r.days_until <= 75:
            eps_txt = f"预期 EPS {r.eps_estimate:.2f}" if r.eps_estimate is not None else "EPS 待定"
            surp_txt = (
                f" · 上期 {r.last_surprise_pct:+.1f}%"
                if r.last_surprise_pct is not None
                else ""
            )
            events.append(
                CountdownEvent(
                    event_date=r.next_earnings_date,
                    days_until=r.days_until,
                    event_type="STOCK_EARNINGS",
                    severity="HIGH" if (r.priority == 1 or r.days_until <= 7) else "INFO",
                    title=f"📈 {r.symbol} {r.name} 财报发布",
                    detail=f"{r.season_tag} · {eps_txt}{surp_txt}",
                )
            )
    global_rows, clash_weeks = _compute_global_events_and_clash_weeks(
        global_events_cfg=global_events_cfg,
        fomc_win=fomc_win,
        season_st=season_st,
        stock_rows=stock_rows,
        ref_dt=ref_dt,
    )
    global_30d = sum(1 for g in global_rows if g.days_until <= 30)

    for g in global_rows:
        if g.days_until <= 90 and g.severity in {"HIGH", "MEDIUM"}:
            events.append(
                CountdownEvent(
                    event_date=g.event_date,
                    days_until=g.days_until,
                    event_type="GLOBAL_EVENT",
                    category=g.category,
                    severity=g.severity,
                    title=g.title,
                    detail=f"{g.category_label} · {g.detail}",
                )
            )
    events.sort(key=lambda e: (e.days_until, 0 if e.severity == "HIGH" else 1, e.title))

    # Overall composite window state (combining Earnings Season + FOMC Window)
    next_catalyst = events[0] if events else None
    next_cat_str = (
        f"下一个打破空窗的重磅节点：{next_catalyst.title}（{next_catalyst.event_date}，倒计时 {next_catalyst.days_until} 天）"
        if next_catalyst
        else ""
    )

    if season_st.is_gap and fomc_win.is_gap:
        mw_state = "DUAL_GAP"
        mw_label = "📭 双重空窗期（财报空窗 + 议息空窗）"
        mw_note = f"当前同时处于业绩真空期与美联储政策空窗期，盘面易受估值/流动性与板块轮动主导。{next_cat_str}"
    elif (not season_st.is_gap) and (not fomc_win.is_gap):
        mw_state = "DUAL_ACTIVE"
        mw_label = "🔥 财报季 + 议息窗口双重共振"
        mw_note = f"{season_st.phase_label} 且 {fomc_win.window_label}，事件密集，注意控制仓位与隐含波动率风险。"
    elif not season_st.is_gap:
        mw_state = "EARNINGS_ACTIVE"
        mw_label = f"🔥 {season_st.current_label}进行中 · 议息空窗"
        mw_note = f"{season_st.note} {fomc_win.window_label}。"
    else:
        mw_state = "FOMC_ACTIVE"
        mw_label = f"🏛️ {fomc_win.window_label} · 财报空窗"
        mw_note = f"{fomc_win.note} {season_st.phase_label}。"

    # Build Markdown summary for CLI & webhook notifications
    md_lines = [
        "### ⏰ 四大财报季 · 重点股票财报 & FOMC 议息倒计时 / 空窗期监测",
        f"- **监测日期**: `{ref_dt.isoformat()}`",
        f"- **综合事件窗口状态**: **{mw_label}**",
        f"  - {mw_note}",
        "",
        "#### 1. 窗口状态与空窗期标注",
        f"- **四大财报季**: **{season_st.phase_label}** — {season_st.note}",
        f"- **美联储 FOMC**: **{fomc_win.window_label}** — {fomc_win.note}",
        "",
        "#### 2. 最近重磅事件发布倒计时（Top 10）",
    ]
    for ev in events[:10]:
        md_lines.append(
            f"- **倒计时 {ev.days_until} 天** (`{ev.event_date}`) ｜ {ev.title} — {ev.detail}"
        )

    md_lines.extend(
        [
            "",
            "#### 3. 重点股票财报排期（按发布倒计时排序）",
            "| 倒计时 | 日期 | 代码 | 名称 | 市场 | 预期 EPS | 上期超预期 | 近20日 |",
            "| :---: | :---: | :--- | :--- | :---: | ---: | ---: | ---: |",
        ]
    )
    for r in stock_rows[:16]:
        eps_s = f"{r.eps_estimate:.2f}" if r.eps_estimate is not None else "—"
        surp_s = f"{r.last_surprise_pct:+.1f}%" if r.last_surprise_pct is not None else "—"
        r20_s = f"{r.ret_20d * 100:+.2f}%" if r.ret_20d is not None else "—"
        md_lines.append(
            f"| {r.countdown_label} | `{r.next_earnings_date or 'TBD'}` | `{r.symbol}` | {r.name} | "
            f"{r.market} | {eps_s} | {surp_s} | {r20_s} |"
        )

    if clash_weeks:
        md_lines.extend(["", "#### 4. 🔥 未来高波动事件共振周预警 (Top 5)"])
        for cw in clash_weeks[:5]:
            md_lines.append(
                f"- **{cw.risk_label}** (`{cw.week_start} ~ {cw.week_end}` · 倒计时 {cw.days_until} 天): "
                + " + ".join(cw.events)
            )

    return EventsAndEarningsReport(
        as_of_date=ref_dt.isoformat(),
        market_window_state=mw_state,
        market_window_label=mw_label,
        market_window_note=mw_note,
        fomc_window=fomc_win,
        earnings_season=season_st,
        stocks=stock_rows,
        upcoming_events=events[:25],
        global_events=global_rows,
        high_vol_weeks=clash_weeks[:10],
        upcoming_7d_count=up_7d,
        upcoming_21d_count=up_21d,
        global_events_30d_count=global_30d,
        markdown_summary="\n".join(md_lines),
    )
