from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant_mvp.config import RiskRadar2027Config


class RiskMetricItem(BaseModel):
    label: str
    value: str
    status: str  # HIGH | ELEVATED | LOW
    note: str = ""


class RiskPillarAssessment(BaseModel):
    pillar_id: str  # inflation_rebound | ai_capex_slowdown | policy_geopolitics
    title: str
    level: str  # HIGH | ELEVATED | LOW
    level_label: str
    score: int  # 0..100
    headline: str
    metrics: list[RiskMetricItem] = Field(default_factory=list)
    triggers: list[str] = Field(default_factory=list)
    watch_focus: str = ""


class HyperscalerCapExRow(BaseModel):
    symbol: str
    name: str
    latest_quarter: str
    latest_capex_b: float
    prior_capex_b: float | None = None
    qoq_pct: float | None = None
    yoy_pct: float | None = None
    capex_to_rev: float | None = None
    status: str  # ACCEL | STEADY | DECEL
    status_label: str


class ChipChainRow(BaseModel):
    symbol: str
    last_close: float | None = None
    ret_5d: float | None = None
    ret_20d: float | None = None
    rel_sp500_20d: float | None = None
    above_ma60: bool | None = None
    above_ma200: bool | None = None


class PolicyMilestoneRow(BaseModel):
    event_date: str
    days_until: int
    pillar: str
    pillar_label: str
    title: str
    detail: str


class RiskRadar2027Report(BaseModel):
    as_of_date: str
    overall_level: str  # HIGH | ELEVATED | LOW
    overall_label: str
    overall_score: int
    pillars: list[RiskPillarAssessment] = Field(default_factory=list)
    capex_rows: list[HyperscalerCapExRow] = Field(default_factory=list)
    total_latest_capex_b: float = 0.0
    annualized_capex_b: float = 0.0
    chip_chain: list[ChipChainRow] = Field(default_factory=list)
    milestones: list[PolicyMilestoneRow] = Field(default_factory=list)
    markdown_summary: str = ""


def _fred_series(macro_df: pd.DataFrame, sid: str) -> pd.Series:
    if macro_df.empty:
        return pd.Series(dtype=float)
    sub = macro_df[macro_df["series_id"] == sid].sort_values("obs_date").drop_duplicates("obs_date", keep="last")
    if sub.empty:
        return pd.Series(dtype=float)
    return sub.set_index("obs_date")["value"].astype(float).dropna()


def _market_series(watch_df: pd.DataFrame, symbol: str, col: str = "adj_close") -> pd.Series:
    if watch_df.empty:
        return pd.Series(dtype=float)
    sub = watch_df[watch_df["symbol"] == symbol].sort_values("trade_date").drop_duplicates("trade_date", keep="last")
    if sub.empty or col not in sub.columns:
        return pd.Series(dtype=float)
    return sub.set_index("trade_date")[col].astype(float).dropna()


def _fx_series(fx_df: pd.DataFrame, symbol: str) -> pd.Series:
    if fx_df.empty:
        return pd.Series(dtype=float)
    sub = fx_df[fx_df["symbol"] == symbol].sort_values("trade_date").drop_duplicates("trade_date", keep="last")
    if sub.empty:
        return pd.Series(dtype=float)
    return sub.set_index("trade_date")["rate"].astype(float).dropna()


def _ret(s: pd.Series, n: int) -> float | None:
    if len(s) <= n or float(s.iloc[-1 - n]) <= 0:
        return None
    return float(s.iloc[-1] / s.iloc[-1 - n] - 1.0)


def _yoy_monthly(s: pd.Series) -> float | None:
    if len(s) <= 12 or float(s.iloc[-13]) <= 0:
        return None
    return float((s.iloc[-1] / s.iloc[-13] - 1.0) * 100.0)


def _level_from_score(score: int) -> tuple[str, str]:
    if score >= 65:
        return ("HIGH", "🔴 高危警戒")
    if score >= 38:
        return ("ELEVATED", "🟠 升温关注")
    return ("LOW", "🟢 暂处可控")


def build_risk_radar_2027_report(
    cfg: RiskRadar2027Config,
    macro_df: pd.DataFrame,
    watch_df: pd.DataFrame,
    fx_df: pd.DataFrame,
    capex_df: pd.DataFrame,
    guidance_df: pd.DataFrame | None = None,
    filings_df: pd.DataFrame | None = None,
    reference_date: date | None = None,
) -> RiskRadar2027Report:
    """Build quantitative 2027 Top-3 Market Risk Radar (Inflation Rebound, AI CapEx, Policy/Geopolitics)."""
    ref_dt = reference_date or datetime.now(UTC).date()
    sp500 = _market_series(watch_df, "^GSPC")
    sp_r20 = _ret(sp500, 20)

    # =========================================================================
    # Pillar 1: 通胀超预期反弹（油价 / 服务通胀 / 通胀预期 / 高估值成长承压）
    # =========================================================================
    wti_s = _fred_series(macro_df, "DCOILWTICO")
    svc_s = _fred_series(macro_df, "CUSR0000SASLE")
    pce_s = _fred_series(macro_df, "PCEPILFE")
    be5_s = _fred_series(macro_df, "T5YIE")
    tnx_s = _market_series(watch_df, "^TNX", col="close")
    qqq_s = _market_series(watch_df, "QQQ")
    xle_s = _market_series(watch_df, "XLE")

    wti_val = float(wti_s.iloc[-1]) if not wti_s.empty else None
    wti_r20 = _ret(wti_s, 20) if not wti_s.empty else None
    svc_yoy = _yoy_monthly(svc_s)
    pce_yoy = _yoy_monthly(pce_s)
    be5_val = float(be5_s.iloc[-1]) if not be5_s.empty else None
    tnx_val = float(tnx_s.iloc[-1]) if not tnx_s.empty else None
    qqq_vs_xle_20d = (
        (_ret(qqq_s, 20) - _ret(xle_s, 20))
        if (_ret(qqq_s, 20) is not None and _ret(xle_s, 20) is not None)
        else None
    )

    inf_score = 15
    inf_triggers: list[str] = []
    inf_metrics: list[RiskMetricItem] = []

    if wti_val is not None:
        wti_st = "HIGH" if wti_val >= 90 else ("ELEVATED" if wti_val >= 80 else "LOW")
        if wti_val >= 90:
            inf_score += 28
            inf_triggers.append(f"WTI 原油突破高位 ${wti_val:.2f}/桶（能源通胀向整体 CPI 传导风险加剧）")
        elif wti_val >= 80:
            inf_score += 18
            inf_triggers.append(f"WTI 原油处于警戒区 ${wti_val:.2f}/桶（≥ $80，需防范二次通胀）")
        if wti_r20 is not None and wti_r20 >= 0.12:
            inf_score += 12
            inf_triggers.append(f"油价 20 日急涨 {wti_r20 * 100:+.1f}%，短期输入性通胀冲击明显")
        inf_metrics.append(
            RiskMetricItem(
                label="WTI 原油现货",
                value=f"${wti_val:.2f}/桶" + (f" (20日 {wti_r20 * 100:+.1f}%)" if wti_r20 is not None else ""),
                status=wti_st,
                note="≥ $80 警戒 / ≥ $90 高危",
            )
        )

    if svc_yoy is not None:
        svc_st = "HIGH" if svc_yoy >= 4.0 else ("ELEVATED" if svc_yoy >= 3.2 else "LOW")
        if svc_yoy >= 4.0:
            inf_score += 25
            inf_triggers.append(f"美国核心服务业通胀同比高达 {svc_yoy:.2f}%（粘性极强，制约降息）")
        elif svc_yoy >= 3.2:
            inf_score += 14
            inf_triggers.append(f"美国核心服务业通胀同比 {svc_yoy:.2f}%（高于合意区间）")
        inf_metrics.append(
            RiskMetricItem(
                label="核心服务业 CPI 同比",
                value=f"{svc_yoy:.2f}%",
                status=svc_st,
                note="美联储最关注的服务通胀粘性",
            )
        )

    if pce_yoy is not None:
        pce_st = "HIGH" if pce_yoy >= 3.0 else ("ELEVATED" if pce_yoy >= 2.5 else "LOW")
        if pce_yoy >= 3.0:
            inf_score += 20
            inf_triggers.append(f"核心 PCE 同比 {pce_yoy:.2f}%（显著高于 2.0% 目标，鹰派风险升温）")
        elif pce_yoy >= 2.5:
            inf_score += 10
        inf_metrics.append(
            RiskMetricItem(
                label="核心 PCE 同比",
                value=f"{pce_yoy:.2f}%",
                status=pce_st,
                note="美联储官方 2.0% 目标锚",
            )
        )

    if be5_val is not None:
        be_st = "HIGH" if be5_val >= 2.75 else ("ELEVATED" if be5_val >= 2.45 else "LOW")
        if be5_val >= 2.75:
            inf_score += 15
            inf_triggers.append(f"5Y 盈亏平衡通胀预期升至 {be5_val:.2f}%（市场计价再通胀）")
        elif be5_val >= 2.45:
            inf_score += 8
        inf_metrics.append(
            RiskMetricItem(
                label="5Y 通胀预期 (T5YIE)",
                value=f"{be5_val:.2f}%",
                status=be_st,
                note="债市隐含未来 5 年通胀预期",
            )
        )

    if tnx_val is not None:
        tnx_st = "HIGH" if tnx_val >= 4.8 else ("ELEVATED" if tnx_val >= 4.4 else "LOW")
        if tnx_val >= 4.8:
            inf_score += 15
            inf_triggers.append(f"10Y 美债收益率高达 {tnx_val:.2f}%，直接压制高估值成长股分母端")
        elif tnx_val >= 4.4:
            inf_score += 7
        inf_metrics.append(
            RiskMetricItem(
                label="10Y 美债收益率 (^TNX)",
                value=f"{tnx_val:.2f}%",
                status=tnx_st,
                note="高估值成长股核心折现率",
            )
        )

    if qqq_vs_xle_20d is not None:
        rel_st = "ELEVATED" if qqq_vs_xle_20d <= -0.05 else "LOW"
        inf_metrics.append(
            RiskMetricItem(
                label="成长 vs 能源 20日强弱",
                value=f"QQQ-XLE {qqq_vs_xle_20d * 100:+.1f}%",
                status=rel_st,
                note="负值扩大说明能源跑赢、成长股受压",
            )
        )

    inf_score = min(100, inf_score)
    inf_lvl, inf_lbl = _level_from_score(inf_score)
    inf_headline = (
        inf_triggers[0]
        if inf_triggers
        else "油价、核心服务通胀与债市通胀预期暂处温和区间，未触发再通胀加息冲击。"
    )
    pillar_inflation = RiskPillarAssessment(
        pillar_id="inflation_rebound",
        title="1. 🔥 通胀超预期反弹（油价 · 服务通胀 · 利率冲击）",
        level=inf_lvl,
        level_label=inf_lbl,
        score=inf_score,
        headline=inf_headline,
        metrics=inf_metrics,
        triggers=inf_triggers,
        watch_focus="重点盯防 WTI > $85、核心服务 CPI > 3.5% 与 10Y 美债破 5% 共振；若触发则高估值纳指/软件股首当其冲。",
    )

    # =========================================================================
    # Pillar 2: AI 资本开支（CapEx）减速信号（云大厂季度 CapEx + 芯片/存储链条）
    # =========================================================================
    capex_rows: list[HyperscalerCapExRow] = []
    decel_firms: list[str] = []
    total_capex_b = 0.0
    for hs in cfg.hyperscalers:
        sub = (
            capex_df[capex_df["symbol"] == hs.symbol].sort_values("quarter_end", ascending=False)
            if not capex_df.empty
            else pd.DataFrame()
        )
        if sub.empty:
            continue
        latest_r = sub.iloc[0]
        lat_q = pd.Timestamp(latest_r["quarter_end"]).strftime("%Y-%m-%d")
        lat_v = float(latest_r["capex_usd_b"])
        total_capex_b += lat_v
        prior_v = float(sub.iloc[1]["capex_usd_b"]) if len(sub) >= 2 else None
        qoq = ((lat_v / prior_v - 1.0) if (prior_v is not None and prior_v > 0) else None)
        # Find YoY quarter (~300..420 days earlier)
        yoy: float | None = None
        lat_ts = pd.Timestamp(latest_r["quarter_end"])
        for _, cand in sub.iloc[1:].iterrows():
            gap = (lat_ts - pd.Timestamp(cand["quarter_end"])).days
            if 300 <= gap <= 420 and float(cand["capex_usd_b"]) > 0:
                yoy = lat_v / float(cand["capex_usd_b"]) - 1.0
                break
        c2r = (
            float(latest_r["capex_to_rev"])
            if pd.notna(latest_r.get("capex_to_rev")) and np.isfinite(float(latest_r["capex_to_rev"]))
            else None
        )

        if qoq is not None and qoq < -0.05:
            st_c, st_lbl = "DECEL", "🔴 环比收缩"
            decel_firms.append(f"{hs.symbol}({qoq * 100:+.1f}%)")
        elif qoq is not None and qoq >= 0.08:
            st_c, st_lbl = "ACCEL", "🟢 加速扩张"
        else:
            st_c, st_lbl = "STEADY", "🟡 温和扩张"

        capex_rows.append(
            HyperscalerCapExRow(
                symbol=hs.symbol,
                name=hs.name,
                latest_quarter=lat_q,
                latest_capex_b=round(lat_v, 2),
                prior_capex_b=round(prior_v, 2) if prior_v is not None else None,
                qoq_pct=round(qoq, 4) if qoq is not None else None,
                yoy_pct=round(yoy, 4) if yoy is not None else None,
                capex_to_rev=round(c2r, 4) if c2r is not None else None,
                status=st_c,
                status_label=st_lbl,
            )
        )

    chip_rows: list[ChipChainRow] = []
    below_ma200_cnt = 0
    for sym in cfg.chip_memory_chain:
        s = _market_series(watch_df, sym)
        if s.empty:
            continue
        r5 = _ret(s, 5)
        r20 = _ret(s, 20)
        rel20 = (r20 - sp_r20) if (r20 is not None and sp_r20 is not None) else None
        ab60 = bool(s.iloc[-1] >= s.tail(60).mean()) if len(s) >= 60 else None
        ab200 = bool(s.iloc[-1] >= s.tail(200).mean()) if len(s) >= 200 else None
        if ab200 is False:
            below_ma200_cnt += 1
        chip_rows.append(
            ChipChainRow(
                symbol=sym,
                last_close=round(float(s.iloc[-1]), 2),
                ret_5d=round(r5, 4) if r5 is not None else None,
                ret_20d=round(r20, 4) if r20 is not None else None,
                rel_sp500_20d=round(rel20, 4) if rel20 is not None else None,
                above_ma60=ab60,
                above_ma200=ab200,
            )
        )

    ai_score = 18
    ai_triggers: list[str] = []
    ai_metrics: list[RiskMetricItem] = []

    if decel_firms:
        ai_score += 35
        ai_triggers.append(f"云大厂单季 CapEx 出现环比收缩：{', '.join(decel_firms)}")
    if total_capex_b > 0:
        ai_metrics.append(
            RiskMetricItem(
                label="5 大云厂单季 CapEx 合计",
                value=f"${total_capex_b:.1f}B (年化 ${total_capex_b * 4:.0f}B)",
                status="HIGH" if decel_firms else "LOW",
                note="MSFT / AMZN / GOOGL / META / ORCL",
            )
        )

    sox_row = next((r for r in chip_rows if r.symbol == "^SOX"), None)
    nvda_row = next((r for r in chip_rows if r.symbol == "NVDA"), None)
    mu_row = next((r for r in chip_rows if r.symbol == "MU"), None)

    if sox_row is not None:
        sox_weak = (sox_row.above_ma200 is False) or ((sox_row.rel_sp500_20d or 0) <= -0.05)
        if sox_row.above_ma200 is False:
            ai_score += 22
            ai_triggers.append("费城半导体 (^SOX) 跌破 MA200，市场提前担忧算力周期放缓")
        elif (sox_row.rel_sp500_20d or 0) <= -0.05:
            ai_score += 12
            ai_triggers.append(f"^SOX 20日跑输标普 {(sox_row.rel_sp500_20d or 0) * 100:+.1f}%")
        ai_metrics.append(
            RiskMetricItem(
                label="费城半导体 (^SOX)",
                value=f"20日 {(sox_row.ret_20d or 0) * 100:+.1f}% · {'MA200上' if sox_row.above_ma200 else '破MA200'}",
                status="HIGH" if sox_row.above_ma200 is False else ("ELEVATED" if sox_weak else "LOW"),
                note=f"相对标普 {(sox_row.rel_sp500_20d or 0) * 100:+.1f}%",
            )
        )

    if nvda_row is not None and mu_row is not None:
        if nvda_row.above_ma200 is False or mu_row.above_ma200 is False:
            ai_score += 12
        ai_metrics.append(
            RiskMetricItem(
                label="算力(NVDA) / 存储(MU) 20日",
                value=f"NVDA {(nvda_row.ret_20d or 0) * 100:+.1f}% · MU {(mu_row.ret_20d or 0) * 100:+.1f}%",
                status="ELEVATED" if ((nvda_row.ret_20d or 0) < -0.05 or (mu_row.ret_20d or 0) < -0.08) else "LOW",
                note="GPU 算力与 HBM 存储链条同步温度计",
            )
        )

    # Check chip/hyperscaler guidance downward revisions if available
    if guidance_df is not None and not guidance_df.empty:
        ai_syms = {"NVDA", "AVGO", "AMD", "TSM", "MU", "MSFT", "AMZN", "GOOGL", "META"}
        g_ai = guidance_df[guidance_df["symbol"].isin(ai_syms)].sort_values("as_of_date").drop_duplicates("symbol", keep="last")
        cuts = [
            str(r["symbol"])
            for _, r in g_ai.iterrows()
            if int(r.get("rev_down_30d") or 0) > int(r.get("rev_up_30d") or 0) and int(r.get("rev_down_30d") or 0) >= 5
        ]
        if cuts:
            ai_score += 12
            ai_triggers.append(f"AI 链条部分标的近 30 日一致预期下修：{', '.join(cuts)}")
        ai_metrics.append(
            RiskMetricItem(
                label="AI 链条 30日预期下修数",
                value=f"{len(cuts)} / {len(g_ai)} 家",
                status="ELEVATED" if len(cuts) >= 2 else "LOW",
                note=", ".join(cuts) if cuts else "芯片/云厂一致预期整体稳健",
            )
        )

    ai_score = min(100, ai_score)
    ai_lvl, ai_lbl = _level_from_score(ai_score)
    ai_headline = (
        ai_triggers[0]
        if ai_triggers
        else f"5 大云厂单季 CapEx 合计 ${total_capex_b:.1f}B 仍处扩张通道，芯片/存储链条暂未出现基本面减速破位。"
    )
    pillar_ai = RiskPillarAssessment(
        pillar_id="ai_capex_slowdown",
        title="2. 🖥️ AI 资本开支减速信号（云大厂 CapEx · 芯片/存储链）",
        level=ai_lvl,
        level_label=ai_lbl,
        score=ai_score,
        headline=ai_headline,
        metrics=ai_metrics,
        triggers=ai_triggers,
        watch_focus="紧盯 2027-01-27 (MSFT/META) 与 02-04 (GOOGL/AMZN) 财报 CapEx 指引；一旦云厂下调 CapEx 增速，芯片/存储链将面临戴维斯双杀。",
    )

    # =========================================================================
    # Pillar 3: 政策与地缘扰动（关税 · 芯片出口管制 · 国会换届财政与医保博弈）
    # =========================================================================
    kweb_s = _market_series(watch_df, "KWEB")
    xlv_s = _market_series(watch_df, "XLV")
    gld_s = _market_series(watch_df, "GLD")
    dxy_s = _market_series(watch_df, "DX-Y.NYB", col="close")
    usdjpy_s = _market_series(watch_df, "USDJPY", col="close")
    usdcny_s = _fx_series(fx_df, "USDCNY")
    ndx_s = _market_series(watch_df, "^NDX")
    sox_s = _market_series(watch_df, "^SOX")

    kweb_vs_qqq_20d = (
        (_ret(kweb_s, 20) - _ret(qqq_s, 20))
        if (_ret(kweb_s, 20) is not None and _ret(qqq_s, 20) is not None)
        else None
    )
    usdcny_val = float(usdcny_s.iloc[-1]) if not usdcny_s.empty else None
    usdcny_r20 = _ret(usdcny_s, 20)
    sox_vs_ndx_20d = (
        (_ret(sox_s, 20) - _ret(ndx_s, 20))
        if (_ret(sox_s, 20) is not None and _ret(ndx_s, 20) is not None)
        else None
    )
    xlv_vs_sp_20d = (
        (_ret(xlv_s, 20) - sp_r20)
        if (_ret(xlv_s, 20) is not None and sp_r20 is not None)
        else None
    )
    gld_r20 = _ret(gld_s, 20)
    dxy_val = float(dxy_s.iloc[-1]) if not dxy_s.empty else None
    usdjpy_val = float(usdjpy_s.iloc[-1]) if not usdjpy_s.empty else None
    usdjpy_r1 = _ret(usdjpy_s, 1)
    usdjpy_r5 = _ret(usdjpy_s, 5)
    usdjpy_r20 = _ret(usdjpy_s, 20)

    pol_score = 22
    pol_triggers: list[str] = []
    pol_metrics: list[RiskMetricItem] = []

    if dxy_val is not None and dxy_val >= 105.0:
        pol_score += 18
        pol_triggers.append(f"美元指数强势站上 {dxy_val:.2f}（≥105，反映关税与高利率双预期压制非美资产）")
    if usdcny_val is not None:
        fx_st = "HIGH" if usdcny_val >= 7.30 else ("ELEVATED" if usdcny_val >= 7.20 or (usdcny_r20 or 0) >= 0.015 else "LOW")
        if fx_st == "HIGH":
            pol_score += 16
            pol_triggers.append(f"美元兑人民币升至 {usdcny_val:.3f}，关税与利差压力外溢至港股/中概")
        elif fx_st == "ELEVATED":
            pol_score += 8
        pol_metrics.append(
            RiskMetricItem(
                label="关税代理 · 汇率 (USDCNY)",
                value=f"{usdcny_val:.4f}" + (f" (20日 {usdcny_r20 * 100:+.2f}%)" if usdcny_r20 is not None else ""),
                status=fx_st,
                note="关税升温时汇率与中概最先定价",
            )
        )

    if kweb_vs_qqq_20d is not None:
        kw_st = "HIGH" if kweb_vs_qqq_20d <= -0.08 else ("ELEVATED" if kweb_vs_qqq_20d <= -0.03 else "LOW")
        if kw_st != "LOW":
            pol_score += 12 if kw_st == "HIGH" else 6
            pol_triggers.append(f"中概相对纳指 20 日跑输 {kweb_vs_qqq_20d * 100:+.1f}%（中美关税/外资风险偏好承压）")
        pol_metrics.append(
            RiskMetricItem(
                label="中概 vs 纳指 (KWEB-QQQ)",
                value=f"{kweb_vs_qqq_20d * 100:+.1f}% (20日)",
                status=kw_st,
                note="中美关税与地缘溢价晴雨表",
            )
        )

    if sox_vs_ndx_20d is not None:
        ex_st = "HIGH" if sox_vs_ndx_20d <= -0.06 else ("ELEVATED" if sox_vs_ndx_20d <= -0.025 else "LOW")
        if ex_st != "LOW":
            pol_score += 12 if ex_st == "HIGH" else 6
            pol_triggers.append(f"半导体相对纳指 20 日跑输 {sox_vs_ndx_20d * 100:+.1f}%（警惕芯片出口管制升级）")
        pol_metrics.append(
            RiskMetricItem(
                label="出口管制代理 (^SOX-^NDX)",
                value=f"{sox_vs_ndx_20d * 100:+.1f}% (20日)",
                status=ex_st,
                note="芯片管制扰动半导体相对表现",
            )
        )

    if xlv_vs_sp_20d is not None:
        hc_st = "HIGH" if xlv_vs_sp_20d <= -0.05 else ("ELEVATED" if xlv_vs_sp_20d <= -0.02 else "LOW")
        if hc_st != "LOW":
            pol_score += 12 if hc_st == "HIGH" else 6
            pol_triggers.append(f"美国医保板块 (XLV) 20 日跑输标普 {xlv_vs_sp_20d * 100:+.1f}%（国会换届医保政策博弈）")
        pol_metrics.append(
            RiskMetricItem(
                label="医保政策代理 (XLV-^GSPC)",
                value=f"{xlv_vs_sp_20d * 100:+.1f}% (20日)",
                status=hc_st,
                note="美国国会医保补贴/药价政策风向标",
            )
        )

    if gld_r20 is not None:
        gld_st = "ELEVATED" if gld_r20 >= 0.05 else "LOW"
        if gld_r20 >= 0.05:
            pol_score += 8
            pol_triggers.append(f"黄金 (GLD) 20 日上涨 {gld_r20 * 100:+.1f}%，地缘与财政赤字避险买盘升温")
        pol_metrics.append(
            RiskMetricItem(
                label="地缘/赤字避险 (GLD)",
                value=f"20日 {gld_r20 * 100:+.1f}%",
                status=gld_st,
                note="财政赤字与地缘冲突避险需求",
            )
        )

    if usdjpy_val is not None:
        jpy_alert = (
            (usdjpy_r1 is not None and usdjpy_r1 <= -0.012)
            or (usdjpy_r5 is not None and usdjpy_r5 <= -0.025)
            or (usdjpy_r20 is not None and usdjpy_r20 <= -0.040)
        )
        jpy_caution = (usdjpy_r5 is not None and usdjpy_r5 <= -0.015) or (
            usdjpy_r20 is not None and usdjpy_r20 <= -0.025
        )
        jpy_st = "HIGH" if jpy_alert else ("ELEVATED" if jpy_caution else "LOW")
        if jpy_alert:
            pol_score += 18
            pol_triggers.append(
                f"日元套息平仓警报：USDJPY 急跌至 {usdjpy_val:.2f}（5日 {(usdjpy_r5 or 0) * 100:+.1f}% · 20日 {(usdjpy_r20 or 0) * 100:+.1f}%），警惕科技/半导体去杠杆冲击"
            )
        elif jpy_caution:
            pol_score += 8
            pol_triggers.append(
                f"日元走强关注：USDJPY 回落至 {usdjpy_val:.2f}（5日 {(usdjpy_r5 or 0) * 100:+.1f}%），留意 BOJ 与套息资金波动"
            )
        pol_metrics.append(
            RiskMetricItem(
                label="日元套息代理 (USDJPY)",
                value=f"{usdjpy_val:.2f}"
                + (f" (5日 {usdjpy_r5 * 100:+.1f}%)" if usdjpy_r5 is not None else ""),
                status=jpy_st,
                note="急跌代表日元急升、全球套息平仓风险",
            )
        )

    # Upcoming 2027 Congress / Policy milestones within 14 days add proximity alert
    pillar_labels = {
        "inflation_rebound": "🔥 通胀反弹",
        "ai_capex_slowdown": "🖥️ AI CapEx",
        "policy_geopolitics": "🏛️ 政策地缘",
    }
    milestones: list[PolicyMilestoneRow] = []
    for ms in cfg.policy_milestones:
        m_dt = date.fromisoformat(ms.event_date)
        d_away = (m_dt - ref_dt).days
        if d_away < -3:
            continue
        milestones.append(
            PolicyMilestoneRow(
                event_date=ms.event_date,
                days_until=max(0, d_away),
                pillar=ms.pillar,
                pillar_label=pillar_labels.get(ms.pillar, ms.pillar),
                title=ms.title,
                detail=ms.detail,
            )
        )
    milestones.sort(key=lambda x: x.days_until)

    near_pol = [m for m in milestones if m.pillar == "policy_geopolitics" and m.days_until <= 14]
    if near_pol:
        pol_score += 10
        pol_triggers.append(f"临近政策节点：{near_pol[0].title}（{near_pol[0].event_date}，倒计时 {near_pol[0].days_until} 天）")

    pol_score = min(100, pol_score)
    pol_lvl, pol_lbl = _level_from_score(pol_score)
    pol_headline = (
        pol_triggers[0]
        if pol_triggers
        else "关税、出口管制与国会换届政策代理指标暂处常态区间，密切跟踪 2027-01-03 新国会就职。"
    )
    pillar_policy = RiskPillarAssessment(
        pillar_id="policy_geopolitics",
        title="3. 🏛️ 政策与地缘扰动（关税 · 芯片管制 · 国会财政与医保）",
        level=pol_lvl,
        level_label=pol_lbl,
        score=pol_score,
        headline=pol_headline,
        metrics=pol_metrics,
        triggers=pol_triggers,
        watch_focus="重点跟踪 2027-01-03 第 120 届国会换届后的财政预算/医保博弈、关税税率落地及对 NVDA/ASML 芯片出口管制动态。",
    )

    pillars = [pillar_inflation, pillar_ai, pillar_policy]
    overall_score = int(round(max(p.score for p in pillars) * 0.6 + (sum(p.score for p in pillars) / 3.0) * 0.4))
    ov_lvl, ov_lbl = _level_from_score(overall_score)

    md_lines = [
        "### ⚠️ 2027 三大核心风险雷达（通胀反弹 · AI CapEx 减速 · 政策地缘）",
        f"- **监测日期**: `{ref_dt.isoformat()}` ｜ **综合风险等级**: **{ov_lbl}** (`{overall_score}/100`)",
        "",
    ]
    for p in pillars:
        md_lines.append(f"#### {p.title} — **{p.level_label}** (`{p.score}/100`)")
        md_lines.append(f"- **核心结论**: {p.headline}")
        for m in p.metrics:
            md_lines.append(f"  - {m.label}: `{m.value}` ({m.note})")
        md_lines.append("")

    if capex_rows:
        md_lines.append(f"#### 云大厂季度 AI CapEx 追踪（最新单季合计 `${total_capex_b:.1f}B`，年化 `${total_capex_b * 4:.0f}B`）")
        for c in capex_rows:
            qoq_s = f"{c.qoq_pct * 100:+.1f}%" if c.qoq_pct is not None else "N/A"
            yoy_s = f"{c.yoy_pct * 100:+.1f}%" if c.yoy_pct is not None else "N/A"
            md_lines.append(f"- `{c.symbol}` ({c.latest_quarter}): **${c.latest_capex_b:.2f}B** ｜ 环比 `{qoq_s}` ｜ 同比 `{yoy_s}` ｜ {c.status_label}")

    return RiskRadar2027Report(
        as_of_date=ref_dt.isoformat(),
        overall_level=ov_lvl,
        overall_label=ov_lbl,
        overall_score=overall_score,
        pillars=pillars,
        capex_rows=capex_rows,
        total_latest_capex_b=round(total_capex_b, 2),
        annualized_capex_b=round(total_capex_b * 4.0, 1),
        chip_chain=chip_rows,
        milestones=milestones[:10],
        markdown_summary="\n".join(md_lines),
    )
