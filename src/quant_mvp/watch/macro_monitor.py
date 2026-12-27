from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant_mvp.config import MacroCalendarConfig, WatchAlertConfig
from quant_mvp.watch.digest import MarketAlert


class FomcStatus(BaseModel):
    next_decision_date: str | None = None
    next_start_date: str | None = None
    days_until_next: int | None = None
    next_has_sep: bool = False
    next_note: str = ""
    last_decision_date: str | None = None
    fed_target_low: float | None = None
    fed_target_high: float | None = None
    fed_funds_eff: float | None = None
    fed_rate_date: str | None = None
    upcoming_meetings: list[dict[str, object]] = Field(default_factory=list)


class InflationMetrics(BaseModel):
    cpi_yoy: float | None = None
    cpi_mom: float | None = None
    cpi_prev_yoy: float | None = None
    cpi_date: str | None = None
    core_cpi_yoy: float | None = None
    core_cpi_mom: float | None = None
    core_cpi_date: str | None = None
    core_pce_yoy: float | None = None
    core_pce_mom: float | None = None
    core_pce_prev_yoy: float | None = None
    core_pce_date: str | None = None
    status: Literal["ON_TARGET", "STICKY", "ELEVATED", "UNKNOWN"] = "UNKNOWN"


class LaborEconomyMetrics(BaseModel):
    unemployment_rate: float | None = None
    unemployment_change_1m: float | None = None
    unemployment_date: str | None = None
    nfp_change_k: float | None = None
    nfp_prev_k: float | None = None
    nfp_date: str | None = None
    initial_claims_k: float | None = None
    initial_claims_4w_avg_k: float | None = None
    initial_claims_date: str | None = None
    gdp_qoq_saar: float | None = None
    gdp_date: str | None = None
    status: Literal["RESILIENT", "COOLING", "WEAK", "UNKNOWN"] = "UNKNOWN"


class MarketMacroMetrics(BaseModel):
    tnx_yield: float | None = None
    tnx_1d_bps: float | None = None
    tnx_20d_bps: float | None = None
    tnx_date: str | None = None
    yield_spread_10y2y: float | None = None
    yield_spread_date: str | None = None
    yield_curve_state: Literal["NORMAL", "FLAT", "INVERTED", "UNKNOWN"] = "UNKNOWN"
    dxy_level: float | None = None
    dxy_1d_pct: float | None = None
    dxy_20d_pct: float | None = None
    dxy_trend: Literal["STRONG", "NEUTRAL", "WEAK", "UNKNOWN"] = "UNKNOWN"
    dxy_date: str | None = None
    usdjpy_level: float | None = None
    usdjpy_1d_pct: float | None = None
    usdjpy_5d_pct: float | None = None
    usdjpy_20d_pct: float | None = None
    usdjpy_date: str | None = None
    carry_unwind_state: Literal["CALM", "CAUTION", "ALERT", "UNKNOWN"] = "UNKNOWN"
    vix_level: float | None = None
    vix_1d_pct: float | None = None
    vix3m_level: float | None = None
    vix_term_ratio: float | None = None
    vix_backwardation: bool = False
    vix_state: Literal["CALM", "NORMAL", "ELEVATED", "STRESS", "UNKNOWN"] = "UNKNOWN"
    vix_date: str | None = None


class MacroMonitorReport(BaseModel):
    generated_at_utc: str
    reference_date: str
    fomc: FomcStatus = Field(default_factory=FomcStatus)
    inflation: InflationMetrics = Field(default_factory=InflationMetrics)
    labor_economy: LaborEconomyMetrics = Field(default_factory=LaborEconomyMetrics)
    market_macro: MarketMacroMetrics = Field(default_factory=MarketMacroMetrics)
    alerts: list[MarketAlert] = Field(default_factory=list)
    markdown_summary: str = ""


def _series_map(macro_df: pd.DataFrame) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    if macro_df.empty:
        return out
    for sid, grp in macro_df.groupby("series_id"):
        g = grp.sort_values("obs_date").drop_duplicates("obs_date", keep="last")
        s = pd.Series(pd.to_numeric(g["value"], errors="coerce").values, index=pd.to_datetime(g["obs_date"])).dropna()
        if not s.empty:
            out[str(sid)] = s
    return out


def _watch_close_map(watch_df: pd.DataFrame) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    if watch_df.empty:
        return out
    for sym, grp in watch_df.groupby("symbol"):
        g = grp.sort_values("trade_date").drop_duplicates("trade_date", keep="last")
        s = pd.Series(pd.to_numeric(g["close"], errors="coerce").values, index=pd.to_datetime(g["trade_date"])).dropna()
        if not s.empty:
            out[str(sym)] = s
    return out


def _monthly_yoy_mom(s: pd.Series | None) -> tuple[float | None, float | None, float | None, str | None]:
    if s is None or s.empty:
        return None, None, None, None
    last_dt = s.index[-1].strftime("%Y-%m-%d")
    mom = float((s.iloc[-1] / s.iloc[-2] - 1.0) * 100.0) if len(s) >= 2 and s.iloc[-2] > 0 else None
    yoy = float((s.iloc[-1] / s.iloc[-13] - 1.0) * 100.0) if len(s) >= 13 and s.iloc[-13] > 0 else None
    prev_yoy = float((s.iloc[-2] / s.iloc[-14] - 1.0) * 100.0) if len(s) >= 14 and s.iloc[-14] > 0 else None
    return yoy, mom, prev_yoy, last_dt


def build_macro_monitor_report(
    macro_df: pd.DataFrame,
    watch_df: pd.DataFrame,
    calendar: MacroCalendarConfig,
    alert_cfg: WatchAlertConfig | None = None,
    reference_date: date | None = None,
) -> MacroMonitorReport:
    """Compute FOMC countdown, US inflation, labor/GDP, Treasury yields, DXY, and VIX monitoring."""
    now_utc = datetime.now(UTC)
    ref_dt = reference_date or now_utc.date()
    cfg = alert_cfg or WatchAlertConfig()
    fred = _series_map(macro_df)
    wmap = _watch_close_map(watch_df)
    alerts: list[MarketAlert] = []

    # --- 1. FOMC Calendar & Fed Policy Rate ---
    fomc = FomcStatus()
    past_dates: list[date] = []
    upcoming: list[dict[str, object]] = []
    for m in sorted(calendar.fomc_meetings, key=lambda x: x.decision_date):
        d_date = date.fromisoformat(m.decision_date)
        if d_date < ref_dt:
            past_dates.append(d_date)
        else:
            days_left = (d_date - ref_dt).days
            upcoming.append(
                {
                    "start_date": m.start_date,
                    "decision_date": m.decision_date,
                    "days_away": days_left,
                    "has_sep": m.has_sep,
                    "note": m.note,
                }
            )
    if past_dates:
        fomc.last_decision_date = past_dates[-1].isoformat()
    if upcoming:
        nxt = upcoming[0]
        fomc.next_start_date = str(nxt["start_date"])
        fomc.next_decision_date = str(nxt["decision_date"])
        fomc.days_until_next = int(nxt["days_away"])  # type: ignore[arg-type]
        fomc.next_has_sep = bool(nxt["has_sep"])
        fomc.next_note = str(nxt["note"])
        fomc.upcoming_meetings = upcoming[:4]
        if fomc.days_until_next <= 5:
            sep_tag = "（含季度点阵图 SEP，市场波动通常显著放大）" if fomc.next_has_sep else ""
            alerts.append(
                MarketAlert(
                    severity="HIGH" if fomc.next_has_sep or fomc.days_until_next <= 2 else "MEDIUM",
                    symbol="FOMC",
                    market="US",
                    category="macro",
                    alert_type="MACRO",
                    message=f"美联储 FOMC 议息决议倒计时 {fomc.days_until_next} 天（{fomc.next_decision_date}）{sep_tag}",
                )
            )

    if "DFEDTARL" in fred:
        fomc.fed_target_low = round(float(fred["DFEDTARL"].iloc[-1]), 2)
        fomc.fed_rate_date = fred["DFEDTARL"].index[-1].strftime("%Y-%m-%d")
    if "DFEDTARU" in fred:
        fomc.fed_target_high = round(float(fred["DFEDTARU"].iloc[-1]), 2)
        fomc.fed_rate_date = fred["DFEDTARU"].index[-1].strftime("%Y-%m-%d")
    if "FEDFUNDS" in fred:
        fomc.fed_funds_eff = round(float(fred["FEDFUNDS"].iloc[-1]), 2)

    # --- 2. Inflation (CPI, Core CPI, Core PCE) ---
    cpi_yoy, cpi_mom, cpi_prev, cpi_dt = _monthly_yoy_mom(fred.get("CPIAUCSL"))
    ccpi_yoy, ccpi_mom, _, ccpi_dt = _monthly_yoy_mom(fred.get("CPILFESL"))
    pce_yoy, pce_mom, pce_prev, pce_dt = _monthly_yoy_mom(fred.get("PCEPILFE"))

    inf_status: Literal["ON_TARGET", "STICKY", "ELEVATED", "UNKNOWN"] = "UNKNOWN"
    anchor = pce_yoy if pce_yoy is not None else cpi_yoy
    if anchor is not None:
        if anchor >= 3.0:
            inf_status = "ELEVATED"
        elif anchor >= 2.3:
            inf_status = "STICKY"
        else:
            inf_status = "ON_TARGET"

    inflation = InflationMetrics(
        cpi_yoy=round(cpi_yoy, 2) if cpi_yoy is not None else None,
        cpi_mom=round(cpi_mom, 2) if cpi_mom is not None else None,
        cpi_prev_yoy=round(cpi_prev, 2) if cpi_prev is not None else None,
        cpi_date=cpi_dt,
        core_cpi_yoy=round(ccpi_yoy, 2) if ccpi_yoy is not None else None,
        core_cpi_mom=round(ccpi_mom, 2) if ccpi_mom is not None else None,
        core_cpi_date=ccpi_dt,
        core_pce_yoy=round(pce_yoy, 2) if pce_yoy is not None else None,
        core_pce_mom=round(pce_mom, 2) if pce_mom is not None else None,
        core_pce_prev_yoy=round(pce_prev, 2) if pce_prev is not None else None,
        core_pce_date=pce_dt,
        status=inf_status,
    )
    if pce_yoy is not None and pce_yoy >= 2.5:
        alerts.append(
            MarketAlert(
                severity="HIGH" if pce_yoy >= 3.0 else "MEDIUM",
                symbol="CORE_PCE",
                market="US",
                category="macro",
                alert_type="MACRO",
                message=f"美国核心 PCE 同比 {pce_yoy:.2f}%（高于美联储 2.0% 目标，高利率预期偏鹰）",
            )
        )
    if cpi_yoy is not None and cpi_prev is not None and cpi_yoy >= 2.8 and cpi_yoy > cpi_prev + 0.1:
        alerts.append(
            MarketAlert(
                severity="MEDIUM",
                symbol="CPI",
                market="US",
                category="macro",
                alert_type="MACRO",
                message=f"美国 CPI 同比回升至 {cpi_yoy:.2f}%（前值 {cpi_prev:.2f}%），通胀存在二次粘性",
            )
        )

    # --- 3. Employment & Economy ---
    labor = LaborEconomyMetrics()
    if "UNRATE" in fred:
        u = fred["UNRATE"]
        labor.unemployment_rate = round(float(u.iloc[-1]), 2)
        labor.unemployment_date = u.index[-1].strftime("%Y-%m-%d")
        if len(u) >= 2:
            labor.unemployment_change_1m = round(float(u.iloc[-1] - u.iloc[-2]), 2)
    if "PAYEMS" in fred and len(fred["PAYEMS"]) >= 2:
        p = fred["PAYEMS"]
        labor.nfp_change_k = round(float(p.iloc[-1] - p.iloc[-2]), 1)
        labor.nfp_date = p.index[-1].strftime("%Y-%m-%d")
        if len(p) >= 3:
            labor.nfp_prev_k = round(float(p.iloc[-2] - p.iloc[-3]), 1)
    if "ICSA" in fred:
        ic = fred["ICSA"]
        labor.initial_claims_k = round(float(ic.iloc[-1]) / 1000.0, 1)
        labor.initial_claims_date = ic.index[-1].strftime("%Y-%m-%d")
        if len(ic) >= 4:
            labor.initial_claims_4w_avg_k = round(float(ic.tail(4).mean()) / 1000.0, 1)
    if "A191RL1Q225SBEA" in fred:
        g = fred["A191RL1Q225SBEA"]
        labor.gdp_qoq_saar = round(float(g.iloc[-1]), 2)
        labor.gdp_date = g.index[-1].strftime("%Y-%m-%d")

    if labor.unemployment_rate is not None:
        if labor.unemployment_rate >= 4.6 or (labor.nfp_change_k is not None and labor.nfp_change_k < 80):
            labor.status = "WEAK"
        elif labor.unemployment_rate >= 4.2 or (labor.initial_claims_k is not None and labor.initial_claims_k >= 240):
            labor.status = "COOLING"
        else:
            labor.status = "RESILIENT"

    if labor.unemployment_change_1m is not None and labor.unemployment_change_1m >= 0.2:
        alerts.append(
            MarketAlert(
                severity="HIGH",
                symbol="UNRATE",
                market="US",
                category="macro",
                alert_type="MACRO",
                message=f"美国失业率单月跳升 {labor.unemployment_change_1m:+.1f}% 至 {labor.unemployment_rate:.1f}%，关注衰退交易风险",
            )
        )
    if labor.initial_claims_k is not None and labor.initial_claims_k >= 250.0:
        alerts.append(
            MarketAlert(
                severity="MEDIUM",
                symbol="ICSA",
                market="US",
                category="macro",
                alert_type="MACRO",
                message=f"当周初请失业金升至 {labor.initial_claims_k:.1f}k（≥ 250k 警戒线），劳动力市场边际走弱",
            )
        )
    if labor.nfp_change_k is not None and labor.nfp_change_k < 100.0:
        alerts.append(
            MarketAlert(
                severity="MEDIUM",
                symbol="NFP",
                market="US",
                category="macro",
                alert_type="MACRO",
                message=f"美国月度新增非农就业降至 {labor.nfp_change_k:+.0f}k（< 100k），就业动能明显放缓",
            )
        )

    # --- 4. 10Y Treasury Yield, Yield Curve (10Y-2Y), DXY, VIX & VIX Term Structure ---
    mm = MarketMacroMetrics()
    tnx_s = wmap.get("^TNX") if "^TNX" in wmap else fred.get("DGS10")
    if tnx_s is not None and not tnx_s.empty:
        mm.tnx_yield = round(float(tnx_s.iloc[-1]), 2)
        mm.tnx_date = tnx_s.index[-1].strftime("%Y-%m-%d")
        if len(tnx_s) >= 2:
            mm.tnx_1d_bps = round(float((tnx_s.iloc[-1] - tnx_s.iloc[-2]) * 100.0), 1)
        if len(tnx_s) > 20:
            mm.tnx_20d_bps = round(float((tnx_s.iloc[-1] - tnx_s.iloc[-21]) * 100.0), 1)
        if mm.tnx_yield >= 4.75:
            alerts.append(
                MarketAlert(
                    severity="HIGH" if mm.tnx_yield >= 5.0 else "MEDIUM",
                    symbol="^TNX",
                    market="US",
                    category="macro",
                    alert_type="MACRO",
                    message=f"10 年期美债收益率处于高位 {mm.tnx_yield:.2f}%（持续压制成长股与港股分母端估值）",
                )
            )
        if mm.tnx_20d_bps is not None and mm.tnx_20d_bps >= 40.0:
            alerts.append(
                MarketAlert(
                    severity="HIGH",
                    symbol="^TNX",
                    market="US",
                    category="macro",
                    alert_type="MACRO",
                    message=f"10 年期美债 20 日快速跳升 {mm.tnx_20d_bps:+.0f} bps，警惕长久期债与科技股杀估值",
                )
            )

    if "T10Y2Y" in fred:
        sp = fred["T10Y2Y"]
        mm.yield_spread_10y2y = round(float(sp.iloc[-1]), 2)
        mm.yield_spread_date = sp.index[-1].strftime("%Y-%m-%d")
        if mm.yield_spread_10y2y < 0:
            mm.yield_curve_state = "INVERTED"
            alerts.append(
                MarketAlert(
                    severity="MEDIUM",
                    symbol="T10Y2Y",
                    market="US",
                    category="macro",
                    alert_type="MACRO",
                    message=f"美债 10Y-2Y 收益率曲线倒挂 ({mm.yield_spread_10y2y:+.2f}%)",
                )
            )
        elif mm.yield_spread_10y2y < 0.25:
            mm.yield_curve_state = "FLAT"
        else:
            mm.yield_curve_state = "NORMAL"

    dxy_s = wmap.get("DX-Y.NYB")
    if dxy_s is not None and not dxy_s.empty:
        mm.dxy_level = round(float(dxy_s.iloc[-1]), 2)
        mm.dxy_date = dxy_s.index[-1].strftime("%Y-%m-%d")
        if len(dxy_s) >= 2 and dxy_s.iloc[-2] > 0:
            mm.dxy_1d_pct = round(float(dxy_s.iloc[-1] / dxy_s.iloc[-2] - 1.0), 4)
        if len(dxy_s) > 20 and dxy_s.iloc[-21] > 0:
            mm.dxy_20d_pct = round(float(dxy_s.iloc[-1] / dxy_s.iloc[-21] - 1.0), 4)
        if len(dxy_s) >= 60:
            ma60 = float(dxy_s.tail(60).mean())
            mm.dxy_trend = "STRONG" if mm.dxy_level > ma60 * 1.005 else ("WEAK" if mm.dxy_level < ma60 * 0.995 else "NEUTRAL")
        if mm.dxy_level >= 105.0:
            alerts.append(
                MarketAlert(
                    severity="MEDIUM",
                    symbol="DXY",
                    market="US",
                    category="macro",
                    alert_type="MACRO",
                    message=f"美元指数处于高位 {mm.dxy_level:.2f}（≥ 105，强美元对港股与新兴市场流动性形成抽水压力）",
                )
            )
        elif mm.dxy_20d_pct is not None and mm.dxy_20d_pct >= 0.025:
            alerts.append(
                MarketAlert(
                    severity="MEDIUM",
                    symbol="DXY",
                    market="US",
                    category="macro",
                    alert_type="MACRO",
                    message=f"美元指数 20 日快速走强 {mm.dxy_20d_pct * 100:+.2f}% 至 {mm.dxy_level:.2f}",
                )
            )

    jpy_s = wmap.get("USDJPY")
    if jpy_s is not None and not jpy_s.empty:
        mm.usdjpy_level = round(float(jpy_s.iloc[-1]), 3)
        mm.usdjpy_date = jpy_s.index[-1].strftime("%Y-%m-%d")
        if len(jpy_s) >= 2 and jpy_s.iloc[-2] > 0:
            mm.usdjpy_1d_pct = round(float(jpy_s.iloc[-1] / jpy_s.iloc[-2] - 1.0), 4)
        if len(jpy_s) > 5 and jpy_s.iloc[-6] > 0:
            mm.usdjpy_5d_pct = round(float(jpy_s.iloc[-1] / jpy_s.iloc[-6] - 1.0), 4)
        if len(jpy_s) > 20 and jpy_s.iloc[-21] > 0:
            mm.usdjpy_20d_pct = round(float(jpy_s.iloc[-1] / jpy_s.iloc[-21] - 1.0), 4)

        if (
            (mm.usdjpy_1d_pct is not None and mm.usdjpy_1d_pct <= cfg.usdjpy_1d_drop_pct)
            or (mm.usdjpy_5d_pct is not None and mm.usdjpy_5d_pct <= cfg.usdjpy_5d_drop_pct)
            or (mm.usdjpy_20d_pct is not None and mm.usdjpy_20d_pct <= cfg.usdjpy_20d_drop_pct)
        ):
            mm.carry_unwind_state = "ALERT"
            alerts.append(
                MarketAlert(
                    severity="HIGH",
                    symbol="USDJPY",
                    market="US",
                    category="macro",
                    alert_type="CARRY_UNWIND",
                    message=(
                        f"日元套息平仓预警：USDJPY 跌至 {mm.usdjpy_level:.2f} "
                        f"(1日 {_fmt(mm.usdjpy_1d_pct * 100 if mm.usdjpy_1d_pct is not None else None, '%', signed=True)} · "
                        f"5日 {_fmt(mm.usdjpy_5d_pct * 100 if mm.usdjpy_5d_pct is not None else None, '%', signed=True)} · "
                        f"20日 {_fmt(mm.usdjpy_20d_pct * 100 if mm.usdjpy_20d_pct is not None else None, '%', signed=True)})"
                    ),
                )
            )
        elif (mm.usdjpy_5d_pct is not None and mm.usdjpy_5d_pct <= -0.015) or (
            mm.usdjpy_20d_pct is not None and mm.usdjpy_20d_pct <= -0.025
        ):
            mm.carry_unwind_state = "CAUTION"
            alerts.append(
                MarketAlert(
                    severity="MEDIUM",
                    symbol="USDJPY",
                    market="US",
                    category="macro",
                    alert_type="CARRY_UNWIND",
                    message=f"USDJPY 回落至 {mm.usdjpy_level:.2f}（日元走强，留意日本央行 BOJ 政策与套息资金波动）",
                )
            )
        else:
            mm.carry_unwind_state = "CALM"

    vix_s = wmap.get("^VIX")
    vix3m_s = wmap.get("^VIX3M")
    if vix_s is not None and not vix_s.empty:
        mm.vix_level = round(float(vix_s.iloc[-1]), 2)
        mm.vix_date = vix_s.index[-1].strftime("%Y-%m-%d")
        if len(vix_s) >= 2 and vix_s.iloc[-2] > 0:
            mm.vix_1d_pct = round(float(vix_s.iloc[-1] / vix_s.iloc[-2] - 1.0), 4)
        if mm.vix_level >= cfg.vix_stress:
            mm.vix_state = "STRESS"
        elif mm.vix_level >= cfg.vix_elevated:
            mm.vix_state = "ELEVATED"
        elif mm.vix_level < 15.0:
            mm.vix_state = "CALM"
        else:
            mm.vix_state = "NORMAL"

        if vix3m_s is not None and not vix3m_s.empty and float(vix3m_s.iloc[-1]) > 0:
            mm.vix3m_level = round(float(vix3m_s.iloc[-1]), 2)
            mm.vix_term_ratio = round(mm.vix_level / mm.vix3m_level, 3)
            mm.vix_backwardation = mm.vix_term_ratio > 1.0
            if mm.vix_backwardation:
                alerts.append(
                    MarketAlert(
                        severity="HIGH",
                        symbol="VIX/VIX3M",
                        market="US",
                        category="macro",
                        alert_type="MACRO",
                        message=f"VIX 期限结构倒挂 (VIX/VIX3M = {mm.vix_term_ratio:.3f} > 1.0)，短期市场处于恐慌避险模式",
                    )
                )

    md = _render_macro_markdown(ref_dt, fomc, inflation, labor, mm, alerts)
    return MacroMonitorReport(
        generated_at_utc=now_utc.isoformat(),
        reference_date=ref_dt.isoformat(),
        fomc=fomc,
        inflation=inflation,
        labor_economy=labor,
        market_macro=mm,
        alerts=alerts,
        markdown_summary=md,
    )


def _fmt(v: float | None, suffix: str = "", signed: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return "N/A"
    return f"{v:+.2f}{suffix}" if signed else f"{v:.2f}{suffix}"


def _render_macro_markdown(
    ref_dt: date,
    fomc: FomcStatus,
    inf: InflationMetrics,
    labor: LaborEconomyMetrics,
    mm: MarketMacroMetrics,
    alerts: list[MarketAlert],
) -> str:
    rate_rng = (
        f"{fomc.fed_target_low:.2f}% – {fomc.fed_target_high:.2f}%"
        if fomc.fed_target_low is not None and fomc.fed_target_high is not None
        else "N/A"
    )
    lines = [
        "### 🏛️ 美联储 FOMC 与美国核心宏观监测",
        f"- **监测日期**: `{ref_dt.isoformat()}`",
        "",
        "#### 1. 美联储 FOMC 议息会议与政策利率",
        f"- **当前联邦基金目标利率**: `{rate_rng}`（有效利率: `{_fmt(fomc.fed_funds_eff, '%')}`，截至 `{fomc.fed_rate_date or 'N/A'}`）",
        (
            f"- **下一次 FOMC 决议日**: `{fomc.next_decision_date or 'N/A'}` "
            f"（倒计时 **{fomc.days_until_next} 天**"
            f"{' · 含点阵图 SEP' if fomc.next_has_sep else ''}）"
            if fomc.days_until_next is not None
            else "- **下一次 FOMC 决议日**: N/A"
        ),
        "",
        "#### 2. 美国通胀监测（对比美联储 2.0% 目标）",
        f"- **状态**: **{inf.status}** ｜ **总体 CPI 同比**: `{_fmt(inf.cpi_yoy, '%')}`（环比 `{_fmt(inf.cpi_mom, '%', signed=True)}`，`{inf.cpi_date or 'N/A'}`）",
        f"- **核心 CPI 同比**: `{_fmt(inf.core_cpi_yoy, '%')}`（环比 `{_fmt(inf.core_cpi_mom, '%', signed=True)}`）｜ **核心 PCE 同比**: `{_fmt(inf.core_pce_yoy, '%')}`（`{inf.core_pce_date or 'N/A'}`）",
        "",
        "#### 3. 就业与经济增长",
        f"- **状态**: **{labor.status}** ｜ **失业率**: `{_fmt(labor.unemployment_rate, '%')}`（月变动 `{_fmt(labor.unemployment_change_1m, '%', signed=True)}`，`{labor.unemployment_date or 'N/A'}`）",
        f"- **月度新增非农 (NFP)**: `{f'{labor.nfp_change_k:+.0f}k' if labor.nfp_change_k is not None else 'N/A'}`（前值 `{f'{labor.nfp_prev_k:+.0f}k' if labor.nfp_prev_k is not None else 'N/A'}`）｜ **当周初请失业金**: `{f'{labor.initial_claims_k:.1f}k' if labor.initial_claims_k is not None else 'N/A'}`（4周均值 `{f'{labor.initial_claims_4w_avg_k:.1f}k' if labor.initial_claims_4w_avg_k is not None else 'N/A'}`）",
        f"- **实际 GDP 季调年化环比**: `{_fmt(labor.gdp_qoq_saar, '%', signed=True)}`（`{labor.gdp_date or 'N/A'}`）",
        "",
        "#### 4. 10 年期美债 · 美元指数 · VIX 恐慌指数",
        f"- **10Y 美债收益率**: `{_fmt(mm.tnx_yield, '%')}`（20日 `{f'{mm.tnx_20d_bps:+.0f} bps' if mm.tnx_20d_bps is not None else 'N/A'}`）｜ **10Y-2Y 利差**: `{_fmt(mm.yield_spread_10y2y, '%', signed=True)}`（**{mm.yield_curve_state}**）",
        f"- **美元指数 (DXY)**: `{_fmt(mm.dxy_level)}`（20日 `{_fmt(mm.dxy_20d_pct * 100 if mm.dxy_20d_pct is not None else None, '%', signed=True)}` · **{mm.dxy_trend}**）",
        f"- **美元兑日元 (USDJPY · 套息监测)**: `{_fmt(mm.usdjpy_level)}`（5日 `{_fmt(mm.usdjpy_5d_pct * 100 if mm.usdjpy_5d_pct is not None else None, '%', signed=True)}` · 20日 `{_fmt(mm.usdjpy_20d_pct * 100 if mm.usdjpy_20d_pct is not None else None, '%', signed=True)}` · **{mm.carry_unwind_state}**）",
        f"- **VIX 恐慌指数**: `{_fmt(mm.vix_level)}`（**{mm.vix_state}**）｜ **VIX / VIX3M**: `{f'{mm.vix_term_ratio:.3f}' if mm.vix_term_ratio is not None else 'N/A'}`（{'⚠️ 期限倒挂' if mm.vix_backwardation else '正常升水'}）",
    ]
    if alerts:
        lines.extend(["", f"#### 5. 宏观重点警报 ({len(alerts)} 条)"])
        for a in alerts:
            icon = "🔴" if a.severity == "HIGH" else "🟠"
            lines.append(f"- {icon} `{a.symbol}` {a.message}")
    return "\n".join(lines) + "\n"
