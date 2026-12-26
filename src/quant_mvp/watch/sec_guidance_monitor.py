from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd
from pydantic import BaseModel, Field

from quant_mvp.config import EarningsCalendarConfig


class SecAlertItem(BaseModel):
    severity: str  # HIGH | MEDIUM | INFO
    event_type: str  # 8-K | FORM4 | GUIDANCE
    symbol: str
    date: str
    message: str
    url: str = ""


class SecFilingRow(BaseModel):
    symbol: str
    name: str
    form: str
    filing_date: str
    report_date: str
    items: str = ""
    category: str = ""
    severity: str = "INFO"
    summary: str = ""
    doc_url: str = ""


class SecForm4Row(BaseModel):
    symbol: str
    name: str
    trade_date: str
    filing_date: str
    insider_name: str
    insider_title: str
    action: str  # BUY | SELL
    shares: float
    price: float
    value_usd_m: float
    doc_url: str = ""


class GuidanceRow(BaseModel):
    symbol: str
    name: str
    market: str
    sector: str
    currency: str = "USD"
    revision_status: str  # BEAT_RAISE | UP | DOWN | FLAT
    revision_label: str
    next_q_rev_est_b: float | None = None
    next_q_rev_growth: float | None = None
    next_q_eps_est: float | None = None
    fy_rev_est_b: float | None = None
    fy_rev_growth: float | None = None
    fy_eps_est: float | None = None
    next_fy_rev_growth: float | None = None
    rev_up_30d: int = 0
    rev_down_30d: int = 0
    eps_trend_30d_pct: float | None = None
    gross_margin: float | None = None
    operating_margin: float | None = None
    rev_growth_latest: float | None = None
    guidance_excerpt: str = ""
    demand_excerpt: str = ""
    margin_excerpt: str = ""
    management_summary: str = ""
    release_date: str = ""
    release_url: str = ""


class SecAndGuidanceReport(BaseModel):
    as_of_date: str
    alerts: list[SecAlertItem] = Field(default_factory=list)
    guidance_rows: list[GuidanceRow] = Field(default_factory=list)
    eight_k_events: list[SecFilingRow] = Field(default_factory=list)
    periodic_reports: list[SecFilingRow] = Field(default_factory=list)
    form4_trades: list[SecForm4Row] = Field(default_factory=list)
    high_sev_8k_count: int = 0
    insider_buy_count: int = 0
    insider_buy_usd_m: float = 0.0
    insider_sell_count: int = 0
    insider_sell_usd_m: float = 0.0
    beat_raise_count: int = 0
    cut_count: int = 0
    markdown_summary: str = ""


def _clean_opt_float(val: object) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def build_sec_and_guidance_report(
    earnings_cfg: EarningsCalendarConfig,
    filings_df: pd.DataFrame,
    form4_df: pd.DataFrame,
    guidance_df: pd.DataFrame,
    reference_date: date | None = None,
) -> SecAndGuidanceReport:
    """Build consolidated SEC 10-K/10-Q/8-K/Form 4 disclosures & forward Guidance/Demand/Margin report."""
    ref_dt = reference_date or datetime.now(UTC).date()
    by_sym = earnings_cfg.stock_by_symbol()

    alerts: list[SecAlertItem] = []

    # 1. Process Forward Guidance, Revisions, Gross Margin & Management Demand/Margin Commentary
    guidance_rows: list[GuidanceRow] = []
    beat_raise_cnt = 0
    cut_cnt = 0
    latest_guid_map: dict[str, pd.Series] = {}
    if not guidance_df.empty:
        gdf = guidance_df.copy()
        gdf["as_of_date"] = pd.to_datetime(gdf["as_of_date"])
        gdf = gdf.sort_values("as_of_date").drop_duplicates("symbol", keep="last")
        latest_guid_map = {str(r["symbol"]): r for _, r in gdf.iterrows()}

    for st in earnings_cfg.focus_stocks:
        row = latest_guid_map.get(st.symbol)
        if row is None:
            continue
        up30 = int(row.get("rev_up_30d") or 0)
        dn30 = int(row.get("rev_down_30d") or 0)
        eps_tr = _clean_opt_float(row.get("eps_trend_30d_pct"))
        gm = _clean_opt_float(row.get("gross_margin"))
        om = _clean_opt_float(row.get("operating_margin"))
        nq_g = _clean_opt_float(row.get("next_q_rev_growth"))
        fy_g = _clean_opt_float(row.get("fy_rev_growth"))
        nfy_g = _clean_opt_float(row.get("next_fy_rev_growth"))

        if up30 >= 3 and up30 >= max(1, dn30) * 2:
            rev_status = "BEAT_RAISE"
            rev_label = "🚀 强上修"
            beat_raise_cnt += 1
        elif up30 > dn30:
            rev_status = "UP"
            rev_label = "📈 温和上修"
        elif dn30 > up30 and dn30 >= 2:
            rev_status = "DOWN"
            rev_label = "📉 下修承压"
            cut_cnt += 1
        else:
            rev_status = "FLAT"
            rev_label = "⏸ 预期稳定"

        # Synthesize concise Chinese takeaway combining quantitative guidance + margin + SEC release
        parts: list[str] = []
        if nq_g is not None:
            parts.append(f"下季营收预期同比 {nq_g * 100:+.1f}%")
        if fy_g is not None:
            parts.append(f"全年 {fy_g * 100:+.1f}%")
        if gm is not None:
            gm_tag = "高毛利" if gm >= 0.60 else ("中毛利" if gm >= 0.35 else "偏薄")
            parts.append(f"毛利率 {gm * 100:.1f}%({gm_tag})")
        if up30 + dn30 > 0:
            parts.append(f"30日一致预期 {up30}上修/{dn30}下修")
        mgmt_summary = " · ".join(parts) if parts else "等待下季业绩指引披露"

        g_exc = str(row.get("guidance_excerpt") or "").strip()
        d_exc = str(row.get("demand_excerpt") or "").strip()
        m_exc = str(row.get("margin_excerpt") or "").strip()
        rel_dt = str(row.get("release_date") or "").strip()
        rel_url = str(row.get("release_url") or "").strip()

        guidance_rows.append(
            GuidanceRow(
                symbol=st.symbol,
                name=st.name,
                market=st.market,
                sector=st.sector,
                currency=str(row.get("currency") or "USD"),
                revision_status=rev_status,
                revision_label=rev_label,
                next_q_rev_est_b=_clean_opt_float(row.get("next_q_rev_est_b")),
                next_q_rev_growth=nq_g,
                next_q_eps_est=_clean_opt_float(row.get("next_q_eps_est")),
                fy_rev_est_b=_clean_opt_float(row.get("fy_rev_est_b")),
                fy_rev_growth=fy_g,
                fy_eps_est=_clean_opt_float(row.get("fy_eps_est")),
                next_fy_rev_growth=nfy_g,
                rev_up_30d=up30,
                rev_down_30d=dn30,
                eps_trend_30d_pct=eps_tr,
                gross_margin=gm,
                operating_margin=om,
                rev_growth_latest=_clean_opt_float(row.get("rev_growth_latest")),
                guidance_excerpt=g_exc,
                demand_excerpt=d_exc,
                margin_excerpt=m_exc,
                management_summary=mgmt_summary,
                release_date=rel_dt,
                release_url=rel_url,
            )
        )

        if rev_status == "BEAT_RAISE" and up30 >= 8:
            alerts.append(
                SecAlertItem(
                    severity="INFO",
                    event_type="GUIDANCE",
                    symbol=st.symbol,
                    date=ref_dt.isoformat(),
                    message=f"🚀 {st.symbol} ({st.name}) 指引获机构密集上修（近30日 {up30}上修 vs {dn30}下修，下季营收预期同比 {(nq_g or 0) * 100:+.1f}%）",
                    url=rel_url,
                )
            )
        elif rev_status == "DOWN" and dn30 >= 6:
            alerts.append(
                SecAlertItem(
                    severity="MEDIUM",
                    event_type="GUIDANCE",
                    symbol=st.symbol,
                    date=ref_dt.isoformat(),
                    message=f"📉 {st.symbol} ({st.name}) 业绩指引承压下修（近30日 {dn30}下修 vs {up30}上修）",
                    url=rel_url,
                )
            )

    # Sort guidance rows: BEAT_RAISE / UP / DOWN first, then by priority/up_30d
    rank_g = {"BEAT_RAISE": 0, "DOWN": 1, "UP": 2, "FLAT": 3}
    guidance_rows.sort(key=lambda r: (rank_g.get(r.revision_status, 9), -(r.rev_up_30d + r.rev_down_30d), r.symbol))

    # 2. Process SEC 8-K / 6-K Major Events & 10-K / 10-Q / 20-F Periodic Reports
    eight_k_events: list[SecFilingRow] = []
    periodic_reports: list[SecFilingRow] = []
    if not filings_df.empty:
        fdf = filings_df.copy()
        fdf["filing_date"] = pd.to_datetime(fdf["filing_date"])
        fdf["report_date"] = pd.to_datetime(fdf["report_date"])
        fdf = fdf.sort_values("filing_date", ascending=False)

        seen_periodic: set[tuple[str, str]] = set()
        for _, r in fdf.iterrows():
            sym = str(r["symbol"])
            st_cfg = by_sym.get(sym)
            name = st_cfg.name if st_cfg else sym
            form = str(r["form"]).upper()
            f_dt = pd.Timestamp(r["filing_date"]).strftime("%Y-%m-%d")
            r_dt = pd.Timestamp(r["report_date"]).strftime("%Y-%m-%d") if pd.notna(r["report_date"]) else f_dt
            item = SecFilingRow(
                symbol=sym,
                name=name,
                form=form,
                filing_date=f_dt,
                report_date=r_dt,
                items=str(r.get("items") or ""),
                category=str(r.get("category") or ""),
                severity=str(r.get("severity") or "INFO"),
                summary=str(r.get("summary") or ""),
                doc_url=str(r.get("doc_url") or ""),
            )
            if form in {"8-K", "6-K"}:
                eight_k_events.append(item)
                if item.severity == "HIGH" and len(alerts) < 20:
                    alerts.append(
                        SecAlertItem(
                            severity="HIGH",
                            event_type="8-K",
                            symbol=sym,
                            date=f_dt,
                            message=f"🚨 {sym} ({name}) 披露 8-K [{item.category}]：{item.summary}",
                            url=item.doc_url,
                        )
                    )
            elif form in {"10-K", "10-Q", "20-F"}:
                p_key = (sym, "ANNUAL" if form in {"10-K", "20-F"} else "QUARTERLY")
                if p_key not in seen_periodic:
                    seen_periodic.add(p_key)
                    periodic_reports.append(item)

    eight_k_events = eight_k_events[:45]
    high_sev_8k = sum(1 for e in eight_k_events if e.severity == "HIGH")

    # 3. Process SEC Form 4 Open-Market Insider Buys & Sales
    form4_trades: list[SecForm4Row] = []
    buy_cnt = sell_cnt = 0
    buy_m = sell_m = 0.0
    if not form4_df.empty:
        f4 = form4_df.copy()
        f4["trade_date"] = pd.to_datetime(f4["trade_date"])
        f4["filing_date"] = pd.to_datetime(f4["filing_date"])
        f4 = f4.sort_values(["trade_date", "value_usd"], ascending=[False, False])
        for _, r in f4.iterrows():
            sym = str(r["symbol"])
            st_cfg = by_sym.get(sym)
            name = st_cfg.name if st_cfg else sym
            act = str(r["action"]).upper()
            val_m = round(float(r.get("value_usd") or 0.0) / 1e6, 3)
            t_dt = pd.Timestamp(r["trade_date"]).strftime("%Y-%m-%d")
            f_dt = pd.Timestamp(r["filing_date"]).strftime("%Y-%m-%d")
            row_obj = SecForm4Row(
                symbol=sym,
                name=name,
                trade_date=t_dt,
                filing_date=f_dt,
                insider_name=str(r.get("insider_name") or ""),
                insider_title=str(r.get("insider_title") or ""),
                action=act,
                shares=float(r.get("shares") or 0.0),
                price=float(r.get("price") or 0.0),
                value_usd_m=val_m,
                doc_url=str(r.get("doc_url") or ""),
            )
            form4_trades.append(row_obj)
            if act == "BUY":
                buy_cnt += 1
                buy_m += val_m
                if val_m >= 0.05:
                    alerts.append(
                        SecAlertItem(
                            severity="HIGH",
                            event_type="FORM4",
                            symbol=sym,
                            date=t_dt,
                            message=f"🟢 {sym} 高管公开市场增持：{row_obj.insider_name} ({row_obj.insider_title}) 买入 ${val_m:.2f}M",
                            url=row_obj.doc_url,
                        )
                    )
            elif act == "SELL":
                sell_cnt += 1
                sell_m += val_m
                if val_m >= 20.0:
                    alerts.append(
                        SecAlertItem(
                            severity="MEDIUM",
                            event_type="FORM4",
                            symbol=sym,
                            date=t_dt,
                            message=f"🟠 {sym} 高管大额减持：{row_obj.insider_name} ({row_obj.insider_title}) 卖出 ${val_m:.2f}M",
                            url=row_obj.doc_url,
                        )
                    )

    form4_trades = form4_trades[:50]
    sev_order = {"HIGH": 0, "MEDIUM": 1, "INFO": 2}
    alerts.sort(key=lambda a: (sev_order.get(a.severity, 9), a.date), reverse=False)
    alerts = alerts[:14]

    # 4. Build concise Markdown summary for CLI & webhook notifications
    md_lines = [
        "### 📜 SEC 官方披露（10-K/10-Q/8-K/Form 4）与业绩指引（Guidance / 需求 / 毛利率）监测",
        f"- **监测日期**: `{ref_dt.isoformat()}`",
        f"- **统计概览**: 8-K 高优突发 `{high_sev_8k}` 条 ｜ Form 4 内部人增持 `{buy_cnt}` 笔 (`${buy_m:.2f}M`) / 减持 `{sell_cnt}` 笔 (`${sell_m:.1f}M`) ｜ 指引强上修 `{beat_raise_cnt}` 家 / 下修 `{cut_cnt}` 家",
        "",
        "#### 1. 重点警报（高管变动/增发并购 8-K · Form 4 增持 · 指引剧变）",
    ]
    if alerts:
        for a in alerts[:8]:
            md_lines.append(f"- **[{a.event_type} / {a.date}]** {a.message}")
    else:
        md_lines.append("- 近期无高危 SEC 披露警报。")

    md_lines.extend(
        [
            "",
            "#### 2. 下季度 & 全年业绩指引、毛利率与管理层表态（Top 12）",
            "| 代码 | 动能 | 下季营收预期 (同比) | 全年营收预期 (同比) | 30日上/下修 | 毛利率 | 营业利润率 |",
            "| :--- | :---: | ---: | ---: | :---: | ---: | ---: |",
        ]
    )
    for g in guidance_rows[:12]:
        nq_s = (
            f"{g.next_q_rev_est_b:.1f}B ({g.next_q_rev_growth * 100:+.1f}%)"
            if g.next_q_rev_est_b is not None and g.next_q_rev_growth is not None
            else "—"
        )
        fy_s = (
            f"{g.fy_rev_est_b:.1f}B ({g.fy_rev_growth * 100:+.1f}%)"
            if g.fy_rev_est_b is not None and g.fy_rev_growth is not None
            else "—"
        )
        gm_s = f"{g.gross_margin * 100:.1f}%" if g.gross_margin is not None else "—"
        om_s = f"{g.operating_margin * 100:.1f}%" if g.operating_margin is not None else "—"
        md_lines.append(
            f"| `{g.symbol}` | {g.revision_label} | {nq_s} | {fy_s} | "
            f"`{g.rev_up_30d}↑/{g.rev_down_30d}↓` | {gm_s} | {om_s} |"
        )

    return SecAndGuidanceReport(
        as_of_date=ref_dt.isoformat(),
        alerts=alerts,
        guidance_rows=guidance_rows,
        eight_k_events=eight_k_events,
        periodic_reports=periodic_reports,
        form4_trades=form4_trades,
        high_sev_8k_count=high_sev_8k,
        insider_buy_count=buy_cnt,
        insider_buy_usd_m=round(buy_m, 2),
        insider_sell_count=sell_cnt,
        insider_sell_usd_m=round(sell_m, 2),
        beat_raise_count=beat_raise_cnt,
        cut_count=cut_cnt,
        markdown_summary="\n".join(md_lines),
    )
