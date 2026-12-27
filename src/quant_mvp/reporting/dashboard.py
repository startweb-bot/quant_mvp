from __future__ import annotations

import html
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant_mvp.backtest.engine import BacktestResult, CrossMarketBacktester
from quant_mvp.config import (
    EarningsCalendarConfig,
    GlobalEventsConfig,
    InstitutionalConfig,
    MacroCalendarConfig,
    RiskRadar2027Config,
    SettingsConfig,
    UniverseConfig,
    WatchlistConfig,
    load_earnings_calendar,
    load_global_events,
    load_institutional,
    load_macro_calendar,
    load_risk_radar_2027,
    project_root,
)
from quant_mvp.data.store import DuckDBStore
from quant_mvp.signals.generator import generate_rebalance_signal, load_or_init_portfolio_state
from quant_mvp.strategies import build_strategy
from quant_mvp.strategies.macro_regime import MacroPanel
from quant_mvp.watch.digest import MarketWatchDigest, build_market_watch_digest
from quant_mvp.watch.earnings_monitor import build_events_and_earnings_report
from quant_mvp.watch.holdings_monitor import build_holdings_monitor_report
from quant_mvp.watch.macro_monitor import build_macro_monitor_report
from quant_mvp.watch.risk_radar import build_risk_radar_2027_report
from quant_mvp.watch.sec_guidance_monitor import build_sec_and_guidance_report
from quant_mvp.watch.sentiment_monitor import build_bull_bear_report


def _fmt_pct(v: float | None, signed: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return "N/A"
    return f"{v * 100:+.2f}%" if signed else f"{v * 100:.2f}%"


PLOTLY_HTML_CONFIG: dict[str, Any] = {"displaylogo": False, "responsive": True}


def _build_svg_sparkline(values: list[float], is_positive: bool) -> str:
    """Render a crisp inline 60-day SVG sparkline with soft area gradient fill."""
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if len(clean) < 2:
        return ""
    w, h, pad = 108.0, 32.0, 2.5
    lo, hi = min(clean), max(clean)
    span = hi - lo if (hi - lo) > 1e-9 else 1.0
    pts: list[tuple[float, float]] = []
    n = len(clean)
    for i, v in enumerate(clean):
        x = pad + (w - 2 * pad) * (i / (n - 1))
        y = h - pad - (h - 2 * pad) * ((v - lo) / span)
        pts.append((x, y))
    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area_pts = f"{pts[0][0]:.1f},{h:.1f} {poly_pts} {pts[-1][0]:.1f},{h:.1f}"
    stroke = "#059669" if is_positive else "#dc2626"
    fill = "rgba(5,150,105,0.14)" if is_positive else "rgba(220,38,38,0.14)"
    lx, ly = pts[-1]
    return (
        f"<svg width='108' height='32' viewBox='0 0 108 32' style='flex-shrink:0;overflow:visible' aria-hidden='true'>"
        f"<polygon points='{area_pts}' fill='{fill}'/>"
        f"<polyline points='{poly_pts}' fill='none' stroke='{stroke}' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/>"
        f"<circle cx='{lx:.1f}' cy='{ly:.1f}' r='2.4' fill='{stroke}'/>"
        f"</svg>"
    )


def _compute_factor_correlations(
    store: DuckDBStore,
    bars_df: pd.DataFrame,
    watch_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute full-sample, 3Y, and 1Y weekly return correlations for US & HK indices vs macro factors."""
    targets = ["^GSPC", "^NDX", "^SOX", "^HSI", "3033.HK"]
    target_labels = {
        "^GSPC": "标普 500",
        "^NDX": "纳指 100",
        "^SOX": "费城半导体",
        "^HSI": "恒生指数",
        "3033.HK": "恒生科技",
    }
    factor_defs = [
        ("^VIX_diff", "VIX 恐慌变动 (^VIX)", "情绪波动", "VIX 骤升代表短期风险偏好急降，与美股呈最强负相关"),
        ("HYG_IEF", "信用利差 (HYG/IEF)", "信用风险", "高收益债跑赢国债代表风险偏好回暖，与美股及半导体高度正相关"),
        ("510300.SH", "A股联动 (510300.SH)", "内地联动", "南向资金与内地基本面映射，是港股与恒生科技最核心正相关因子"),
        ("USDCNY", "人民币汇率 (USDCNY)", "汇率流动性", "数值上升代表人民币贬值，通常对港股/中概形成直接压制"),
        ("DX-Y.NYB", "美元指数 (DXY)", "全球美元", "强美元抽离离岸美元流动性，对港股和新兴市场压制明显"),
        ("^GSPC", "标普 500 (^GSPC)", "全球风险锚", "全球风险资产定价锚，隔夜美股走势深刻影响港股开盘情绪"),
        ("^TNX_diff", "10Y 美债变动 (^TNX)", "无风险利率", "长端美债利率快速跳升会压制高估值科技股与半导体分母端"),
        ("GLD", "黄金 (GLD)", "避险/通胀", "兼具避险与抗通胀属性，与股市相关性随实际利率周期切换"),
    ]

    series_map: dict[str, pd.Series] = {}
    for df in [bars_df, watch_df]:
        if df.empty:
            continue
        for sym, grp in df.groupby("symbol"):
            sym_s = str(sym)
            s = (
                grp.sort_values("trade_date")
                .drop_duplicates("trade_date", keep="last")
                .set_index("trade_date")["adj_close"]
                .astype(float)
            )
            if sym_s not in series_map or (not s.empty and s.index.max() >= series_map[sym_s].index.max()):
                series_map[sym_s] = s

    fx_df = store.read_all_fx()
    if not fx_df.empty:
        for sym, grp in fx_df.groupby("symbol"):
            series_map[str(sym)] = (
                grp.sort_values("trade_date")
                .drop_duplicates("trade_date", keep="last")
                .set_index("trade_date")["rate"]
                .astype(float)
            )

    if not series_map:
        return {}

    panel = pd.DataFrame(series_map).sort_index().ffill()
    if "HYG" in panel.columns and "IEF" in panel.columns:
        panel["HYG_IEF"] = panel["HYG"] / panel["IEF"]

    wk = panel.resample("W-FRI").last()
    wk_ret = wk.pct_change()
    if "^TNX" in wk.columns:
        wk_ret["^TNX_diff"] = wk["^TNX"].diff()
    if "^VIX" in wk.columns:
        wk_ret["^VIX_diff"] = wk["^VIX"].diff()

    avail_targets = [t for t in targets if t in wk_ret.columns]
    if not avail_targets:
        return {}

    out: dict[str, Any] = {
        "target_labels": {t: target_labels.get(t, t) for t in avail_targets},
    }
    for label, sub_df in [("all", wk_ret), ("recent_3y", wk_ret.tail(156)), ("recent_1y", wk_ret.tail(52))]:
        rows = []
        for f_key, f_name, f_cat, f_exp in factor_defs:
            if f_key not in sub_df.columns:
                continue
            vals = []
            for t in avail_targets:
                pair = sub_df[[f_key, t]].dropna()
                c = float(pair.iloc[:, 0].corr(pair.iloc[:, 1])) if len(pair) >= 12 else None
                vals.append(round(c, 3) if c is not None and np.isfinite(c) else None)
            rows.append(
                {
                    "key": f_key,
                    "factor": f_name,
                    "category": f_cat,
                    "explain": f_exp,
                    "values": vals,
                }
            )
        out[label] = {"targets": avail_targets, "rows": rows}

    # Detect biggest structural correlation shift between full sample and recent 3Y
    biggest_shift: dict[str, Any] | None = None
    all_rows = {r["key"]: r for r in out.get("all", {}).get("rows", [])}
    r3_rows = {r["key"]: r for r in out.get("recent_3y", {}).get("rows", [])}
    for k, r_all in all_rows.items():
        r_3y = r3_rows.get(k)
        if not r_3y:
            continue
        for idx, t in enumerate(avail_targets):
            if k == t:
                continue
            v_all = r_all["values"][idx]
            v_3y = r_3y["values"][idx]
            if v_all is None or v_3y is None:
                continue
            diff = round(v_3y - v_all, 3)
            if biggest_shift is None or abs(diff) > abs(biggest_shift["delta"]):
                biggest_shift = {
                    "factor": r_all["factor"],
                    "target": target_labels.get(t, t),
                    "all_val": v_all,
                    "recent_3y_val": v_3y,
                    "delta": diff,
                }
    out["biggest_shift"] = biggest_shift
    return out


def _compute_conditional_stats(watch_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute historical conditional forward-return & win-rate distributions with live trigger detection."""
    if watch_df.empty:
        return []
    piv = watch_df.pivot_table(index="trade_date", columns="symbol", values="adj_close", aggfunc="last").sort_index().ffill()
    raw = watch_df.pivot_table(index="trade_date", columns="symbol", values="close", aggfunc="last").sort_index().ffill()

    stats: list[dict[str, Any]] = []
    # (regime_id, symbol, display_name, regime_type, short_tag, rule_text, price_series, condition_series)
    specs: list[tuple[str, str, str, str, str, str, pd.Series, pd.Series]] = []

    if {"^GSPC", "^VIX"}.issubset(piv.columns):
        sp = piv["^GSPC"]
        vix = raw["^VIX"]
        cond_bull = (sp > sp.rolling(200).mean()) & (vix < 20.0)
        specs.append(
            (
                "sp_bull_calm",
                "^GSPC",
                "标普 500 (^GSPC)",
                "BULL",
                "顺势温和多头",
                "收盘 > MA200 且 VIX < 20（趋势健康 + 波动温和）",
                sp,
                cond_bull,
            )
        )

    if {"^GSPC", "^VIX", "HYG", "IEF"}.issubset(piv.columns):
        sp = piv["^GSPC"]
        vix = raw["^VIX"]
        ratio = piv["HYG"] / piv["IEF"]
        cond = (sp < sp.rolling(60).mean()) & (sp < sp.rolling(200).mean()) & (vix >= 20) & (ratio < ratio.rolling(60).mean())
        specs.append(
            (
                "sp_stress_dd",
                "^GSPC",
                "标普 500 (^GSPC)",
                "DRAWDOWN",
                "恐慌破位回撤",
                "破 MA60 & MA200 + VIX≥20 + HYG/IEF Risk-Off",
                sp,
                cond,
            )
        )

    if {"^NDX", "^TNX"}.issubset(piv.columns):
        ndx = piv["^NDX"]
        tnx = raw["^TNX"]
        cond_high_yield = (tnx >= 4.5) & (ndx > ndx.rolling(200).mean())
        specs.append(
            (
                "ndx_high_yield",
                "^NDX",
                "纳指 100 (^NDX)",
                "MACRO",
                "高美债利率多头",
                "10Y 美债 ^TNX ≥ 4.5% 且 纳指仍稳守 MA200 上方",
                ndx,
                cond_high_yield,
            )
        )

    if "^NDX" in piv.columns:
        ndx = piv["^NDX"]
        cond = ((ndx / ndx.rolling(252).max() - 1.0) <= -0.12) & (ndx < ndx.rolling(200).mean())
        specs.append(
            (
                "ndx_deep_dd",
                "^NDX",
                "纳指 100 (^NDX)",
                "DRAWDOWN",
                "科技深幅回撤",
                "距 52W 高点回撤 ≥12% 且低于 MA200",
                ndx,
                cond,
            )
        )

    if "^SOX" in piv.columns:
        sox = piv["^SOX"]
        cond_mom = (sox > sox.rolling(60).mean()) & (sox > sox.rolling(200).mean()) & (sox.pct_change(20) > 0)
        specs.append(
            (
                "sox_bull_mom",
                "^SOX",
                "费城半导体 (^SOX)",
                "BULL",
                "半导体主升趋势",
                "站上 MA60 & MA200 且 20日动量为正",
                sox,
                cond_mom,
            )
        )
        cond_dd = ((sox / sox.rolling(252).max() - 1.0) <= -0.15) & (sox < sox.rolling(200).mean())
        specs.append(
            (
                "sox_deep_dd",
                "^SOX",
                "费城半导体 (^SOX)",
                "DRAWDOWN",
                "芯片周期超卖",
                "距 52W 高点回撤 ≥15% 且低于 MA200",
                sox,
                cond_dd,
            )
        )

    if {"^HSI", "DX-Y.NYB"}.issubset(piv.columns):
        hsi = piv["^HSI"]
        dxy = raw["DX-Y.NYB"]
        cond_dxy = dxy >= 105.0
        specs.append(
            (
                "hsi_strong_dxy",
                "^HSI",
                "恒生指数 (^HSI)",
                "MACRO",
                "强美元压制期",
                "美元指数 DXY ≥ 105（离岸美元流动性偏紧）",
                hsi,
                cond_dxy,
            )
        )

    if "^HSI" in piv.columns:
        hsi = piv["^HSI"]
        cond = ((hsi / hsi.rolling(252).max() - 1.0) <= -0.18) & (hsi < hsi.rolling(200).mean())
        specs.append(
            (
                "hsi_deep_dd",
                "^HSI",
                "恒生指数 (^HSI)",
                "DRAWDOWN",
                "港股深度悲观区",
                "距 52W 高点回撤 ≥18% 且低于 MA200",
                hsi,
                cond,
            )
        )

    for reg_id, sym, name, reg_type, short_tag, rule, price_s, cond in specs:
        cond_clean = cond.fillna(False)
        is_active_now = bool(cond_clean.iloc[-1]) if not cond_clean.empty else False
        for horizon in [20, 60, 120]:
            fwd = price_s.shift(-horizon) / price_s - 1.0
            sub = fwd[cond_clean].dropna()
            if len(sub) < 5:
                continue
            wins = sub[sub > 0]
            losses = sub[sub <= 0]
            avg_win = float(wins.mean()) if not wins.empty else 0.0
            avg_loss = abs(float(losses.mean())) if not losses.empty else 0.0
            payoff = round(avg_win / avg_loss, 2) if avg_loss > 1e-6 else None
            stats.append(
                {
                    "regime_id": reg_id,
                    "symbol": sym,
                    "name": name,
                    "regime_type": reg_type,
                    "short_tag": short_tag,
                    "rule": rule,
                    "is_active_now": is_active_now,
                    "horizon": f"+{horizon}日",
                    "horizon_days": horizon,
                    "samples": int(len(sub)),
                    "win_rate": round(float((sub > 0).mean() * 100.0), 1),
                    "median": round(float(sub.median() * 100.0), 2),
                    "mean": round(float(sub.mean() * 100.0), 2),
                    "p25": round(float(sub.quantile(0.25) * 100.0), 2),
                    "p75": round(float(sub.quantile(0.75) * 100.0), 2),
                    "payoff_ratio": payoff,
                }
            )
    return stats


def _scan_report_archives(reports_root: Path) -> list[dict[str, str]]:
    """Discover previously generated HTML reports, market watch digests, and execution logs."""
    items: list[dict[str, str]] = []
    if not reports_root.exists():
        return items

    for html_file in sorted(reports_root.glob("*/report.html"), reverse=True):
        folder = html_file.parent.name
        if folder == "dashboard":
            continue
        rel = f"../{folder}/report.html"
        md_rel = f"../{folder}/summary.md" if (html_file.parent / "summary.md").exists() else ""
        items.append({"type": "回测/验证报告", "name": folder, "href": rel, "secondary_href": md_rel})

    watch_dir = reports_root / "market_watch"
    if watch_dir.exists():
        for md_file in sorted(watch_dir.glob("*.md"), reverse=True)[:15]:
            items.append(
                {
                    "type": "港美行情日报",
                    "name": md_file.stem,
                    "href": f"../market_watch/{md_file.name}",
                    "secondary_href": "",
                }
            )

    sig_dir = reports_root / "signals"
    if sig_dir.exists():
        for j_file in sorted(sig_dir.glob("*.json"), reverse=True)[:10]:
            items.append(
                {
                    "type": "调仓信号存档",
                    "name": j_file.stem,
                    "href": f"../signals/{j_file.name}",
                    "secondary_href": "",
                }
            )

    exec_dir = reports_root / "executions"
    if exec_dir.exists():
        for j_file in sorted(exec_dir.glob("*.json"), reverse=True)[:10]:
            items.append(
                {
                    "type": "富途执行审计",
                    "name": j_file.stem,
                    "href": f"../executions/{j_file.name}",
                    "secondary_href": "",
                }
            )
    return items


def _build_plotly_nav_html(results: list[BacktestResult], include_js: bool = False) -> str:
    primary = results[0]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.68, 0.32],
        subplot_titles=(
            f"Normalized NAV ({primary.base_currency} Base · T-Close → T+1 Open)",
            "Underwater Drawdown (%)",
        ),
    )
    palette = ["#2563eb", "#0891b2", "#7c3aed", "#d97706", "#64748b", "#059669"]
    for idx, res in enumerate(results):
        color = palette[idx % len(palette)]
        norm = res.nav / float(res.nav.iloc[0])
        fig.add_trace(
            go.Scatter(
                x=norm.index,
                y=norm.values,
                name=res.strategy_name,
                mode="lines",
                line={"width": 2.6 if idx == 0 else 1.7, "color": color},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=res.drawdown.index,
                y=res.drawdown.values * 100.0,
                name=f"{res.strategy_name} DD",
                mode="lines",
                fill="tozeroy" if idx == 0 else None,
                line={"width": 1.4, "color": color},
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    end_ts = primary.nav.index[-1]
    two_yr_start = max(primary.nav.index[0], end_ts - pd.DateOffset(years=2))

    fig.update_layout(
        height=580,
        margin={"l": 52, "r": 20, "t": 72, "b": 68},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#64748b"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "top", "y": -0.10, "x": 0},
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 1.0,
                "y": 1.13,
                "xanchor": "right",
                "yanchor": "top",
                "buttons": [
                    {"label": "Linear", "method": "relayout", "args": [{"yaxis.type": "linear"}]},
                    {"label": "Log", "method": "relayout", "args": [{"yaxis.type": "log"}]},
                ],
            }
        ],
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.18)",
        range=[two_yr_start, end_ts],
    )
    fig.update_xaxes(
        rangeselector={
            "x": 0,
            "y": 1.13,
            "xanchor": "left",
            "yanchor": "top",
            "buttons": [
                {"count": 3, "label": "近3月", "step": "month", "stepmode": "backward"},
                {"count": 6, "label": "近6月", "step": "month", "stepmode": "backward"},
                {"count": 1, "label": "近1年", "step": "year", "stepmode": "backward"},
                {"count": 2, "label": "近2年", "step": "year", "stepmode": "backward"},
                {"step": "all", "label": "全部"},
            ],
        },
        row=1,
        col=1,
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    fig.update_yaxes(title_text="Growth of 1.0", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    return fig.to_html(full_html=False, include_plotlyjs=include_js, config=PLOTLY_HTML_CONFIG)


def _build_plotly_recent_trend_html(watch_df: pd.DataFrame) -> str:
    """Build an interactive 1Y/2Y cumulative % trend chart for core US & HK indices including ^SOX."""
    fig = go.Figure()
    focus = [
        ("^SOX", "费城半导体 (^SOX)", "#ef4444", 2.6),
        ("^NDX", "纳斯达克 100 (^NDX)", "#2563eb", 2.2),
        ("^GSPC", "标普 500 (^GSPC)", "#059669", 2.0),
        ("^HSI", "恒生指数 (^HSI)", "#d97706", 2.0),
        ("3033.HK", "恒生科技 (3033.HK)", "#7c3aed", 1.8),
    ]
    if not watch_df.empty:
        piv = (
            watch_df.pivot_table(index="trade_date", columns="symbol", values="adj_close", aggfunc="last")
            .sort_index()
            .ffill()
        )
        end_ts = piv.index[-1]
        start_2y = max(piv.index[0], end_ts - pd.DateOffset(years=2))
        sub = piv.loc[start_2y:]

        for sym, label, color, width in focus:
            if sym not in sub.columns:
                continue
            s = sub[sym].dropna()
            if len(s) < 2:
                continue
            pct_2y = (s / float(s.iloc[0]) - 1.0) * 100.0
            fig.add_trace(
                go.Scatter(
                    x=pct_2y.index,
                    y=pct_2y.values,
                    name=label,
                    mode="lines",
                    line={"width": width, "color": color},
                )
            )
        fig.update_xaxes(
            range=[start_2y, end_ts],
            gridcolor="rgba(148,163,184,0.18)",
            rangeselector={
                "x": 0,
                "y": 1.03,
                "xanchor": "left",
                "yanchor": "bottom",
                "buttons": [
                    {"count": 1, "label": "近1月", "step": "month", "stepmode": "backward"},
                    {"count": 3, "label": "近3月", "step": "month", "stepmode": "backward"},
                    {"count": 6, "label": "近6月", "step": "month", "stepmode": "backward"},
                    {"count": 1, "label": "近1年", "step": "year", "stepmode": "backward"},
                    {"count": 2, "label": "近2年", "step": "year", "stepmode": "backward"},
                ],
            },
        )
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.5)")
    fig.update_layout(
        height=400,
        margin={"l": 52, "r": 20, "t": 44, "b": 64},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#64748b"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "top", "y": -0.15, "x": 0},
        yaxis={"title": "累计涨跌幅 (%)", "gridcolor": "rgba(148,163,184,0.18)"},
    )
    return fig.to_html(full_html=False, include_plotlyjs=True, config=PLOTLY_HTML_CONFIG)


def _build_plotly_exposure_html(
    primary: BacktestResult,
    universe: UniverseConfig,
) -> str:
    by_sym = universe.by_symbol()
    groups: dict[str, pd.Series] = {}
    for col in primary.weights.columns:
        if col == "_CASH":
            key = "CASH"
        else:
            inst = by_sym.get(col)
            key = "CASH" if (inst and inst.is_cash_proxy) else (inst.market if inst else "OTHER")
        groups[key] = primary.weights[col].copy() if key not in groups else (groups[key] + primary.weights[col])

    ordered = [k for k in ["US", "CN", "HK", "CASH", "OTHER"] if k in groups]
    colors = {"US": "#2563eb", "CN": "#ef4444", "HK": "#f59e0b", "CASH": "#94a3b8", "OTHER": "#8b5cf6"}

    fig = go.Figure()
    for k in ordered:
        fig.add_trace(
            go.Scatter(
                x=primary.weights.index,
                y=groups[k].values * 100.0,
                name=k,
                stackgroup="one",
                mode="none",
                fillcolor=colors.get(k, "#64748b"),
            )
        )
    fig.update_layout(
        height=310,
        margin={"l": 52, "r": 20, "t": 16, "b": 58},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#64748b"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "top", "y": -0.16, "x": 0},
        yaxis={"range": [0, 105], "title": "Weight (%)", "gridcolor": "rgba(148,163,184,0.18)"},
        xaxis={"gridcolor": "rgba(148,163,184,0.18)"},
    )
    return fig.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_HTML_CONFIG)


def _build_plotly_rates_dxy_vix_html(watch_df: pd.DataFrame) -> str:
    """Build 3-row interactive subplot for 10Y Treasury Yield (^TNX), DXY, and VIX (^VIX) over last 2 years."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            "10 年期美债收益率 (^TNX, %)",
            "美元指数 (DXY)",
            "VIX 恐慌指数 (^VIX vs ^VIX3M)",
        ),
    )
    if not watch_df.empty:
        piv = (
            watch_df.pivot_table(index="trade_date", columns="symbol", values="close", aggfunc="last")
            .sort_index()
            .ffill()
        )
        end_ts = piv.index[-1]
        start_2y = max(piv.index[0], end_ts - pd.DateOffset(years=2))
        sub = piv.loc[start_2y:]

        if "^TNX" in sub.columns:
            s = sub["^TNX"].dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, name="10Y 美债 (^TNX)", line={"color": "#ef4444", "width": 2.2}), row=1, col=1)
        if "DX-Y.NYB" in sub.columns:
            s = sub["DX-Y.NYB"].dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, name="美元指数 (DXY)", line={"color": "#2563eb", "width": 2.2}), row=2, col=1)
        if "^VIX" in sub.columns:
            s = sub["^VIX"].dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, name="VIX", line={"color": "#d97706", "width": 2.0}), row=3, col=1)
            fig.add_hline(y=20, line_dash="dash", line_color="rgba(148,163,184,0.6)", row=3, col=1)
        if "^VIX3M" in sub.columns:
            s = sub["^VIX3M"].dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, name="VIX3M", line={"color": "#7c3aed", "width": 1.5, "dash": "dot"}), row=3, col=1)

        fig.update_xaxes(range=[start_2y, end_ts], gridcolor="rgba(148,163,184,0.18)")
        fig.update_xaxes(
            rangeselector={
                "x": 0,
                "y": 1.07,
                "xanchor": "left",
                "yanchor": "bottom",
                "buttons": [
                    {"count": 3, "label": "近3月", "step": "month", "stepmode": "backward"},
                    {"count": 6, "label": "近6月", "step": "month", "stepmode": "backward"},
                    {"count": 1, "label": "近1年", "step": "year", "stepmode": "backward"},
                    {"count": 2, "label": "近2年", "step": "year", "stepmode": "backward"},
                ],
            },
            row=1,
            col=1,
        )

    fig.update_layout(
        height=640,
        margin={"l": 52, "r": 20, "t": 62, "b": 64},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#64748b"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "top", "y": -0.08, "x": 0},
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    return fig.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_HTML_CONFIG)


def _build_plotly_inflation_labor_html(macro_df: pd.DataFrame) -> str:
    """Build 2-row interactive subplot for US Inflation YoY% (CPI / Core CPI / Core PCE) & Unemployment/Fed Rate."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "美国通胀同比增速 YoY (%) vs 美联储 2.0% 目标",
            "美国失业率 (%) 与 联邦基金目标利率上限 (%)",
        ),
    )
    if not macro_df.empty:
        piv = (
            macro_df.pivot_table(index="obs_date", columns="series_id", values="value", aggfunc="last")
            .sort_index()
        )
        end_ts = piv.index[-1]
        start_4y = max(piv.index[0], end_ts - pd.DateOffset(years=4))

        for sid, label, color in [
            ("CPIAUCSL", "总体 CPI 同比", "#ef4444"),
            ("CPILFESL", "核心 CPI 同比", "#f59e0b"),
            ("PCEPILFE", "核心 PCE 同比", "#2563eb"),
        ]:
            if sid in piv.columns:
                s = piv[sid].dropna()
                yoy = (s / s.shift(12) - 1.0) * 100.0
                yoy = yoy.dropna().loc[start_4y:]
                if not yoy.empty:
                    fig.add_trace(
                        go.Scatter(x=yoy.index, y=yoy.values, name=label, line={"color": color, "width": 2.2}),
                        row=1,
                        col=1,
                    )
        fig.add_hline(y=2.0, line_dash="dash", line_color="#059669", row=1, col=1)

        if "UNRATE" in piv.columns:
            u = piv["UNRATE"].dropna().loc[start_4y:]
            if not u.empty:
                fig.add_trace(
                    go.Scatter(x=u.index, y=u.values, name="失业率 UNRATE (%)", line={"color": "#7c3aed", "width": 2.2}),
                    row=2,
                    col=1,
                )
        if "DFEDTARU" in piv.columns:
            r = piv["DFEDTARU"].dropna().loc[start_4y:]
            if not r.empty:
                fig.add_trace(
                    go.Scatter(x=r.index, y=r.values, name="联邦基金目标上限 (%)", line={"color": "#0891b2", "width": 1.8, "dash": "dot"}),
                    row=2,
                    col=1,
                )

    fig.update_layout(
        height=500,
        margin={"l": 52, "r": 20, "t": 44, "b": 64},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#64748b"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "top", "y": -0.11, "x": 0},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    return fig.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_HTML_CONFIG)


def _build_plotly_rolling_corr_html(
    store: DuckDBStore,
    bars_df: pd.DataFrame,
    watch_df: pd.DataFrame,
) -> str:
    """Build 2-row 52-week rolling correlation chart for US (^NDX) & HK (^HSI) vs core macro drivers."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=(
            "🇺🇸 美股纳指 100 (^NDX) 52 周滚动相关性演变",
            "🇭🇰 港股恒生指数 (^HSI) 52 周滚动相关性演变",
        ),
    )

    series_map: dict[str, pd.Series] = {}
    for df in [bars_df, watch_df]:
        if df.empty:
            continue
        for sym, grp in df.groupby("symbol"):
            sym_s = str(sym)
            s = (
                grp.sort_values("trade_date")
                .drop_duplicates("trade_date", keep="last")
                .set_index("trade_date")["adj_close"]
                .astype(float)
            )
            if sym_s not in series_map or (not s.empty and s.index.max() >= series_map[sym_s].index.max()):
                series_map[sym_s] = s

    fx_df = store.read_all_fx()
    if not fx_df.empty:
        for sym, grp in fx_df.groupby("symbol"):
            series_map[str(sym)] = (
                grp.sort_values("trade_date")
                .drop_duplicates("trade_date", keep="last")
                .set_index("trade_date")["rate"]
                .astype(float)
            )

    if series_map:
        panel = pd.DataFrame(series_map).sort_index().ffill()
        if "HYG" in panel.columns and "IEF" in panel.columns:
            panel["HYG_IEF"] = panel["HYG"] / panel["IEF"]
        wk = panel.resample("W-FRI").last()
        wk_ret = wk.pct_change()
        if "^TNX" in wk.columns:
            wk_ret["^TNX_diff"] = wk["^TNX"].diff()
        if "^VIX" in wk.columns:
            wk_ret["^VIX_diff"] = wk["^VIX"].diff()

        cutoff_4y = wk_ret.index[-1] - pd.DateOffset(years=4) if len(wk_ret) > 0 else None

        if "^NDX" in wk_ret.columns:
            for col, name, color in [
                ("HYG_IEF", "NDX vs 信用利差 (HYG/IEF)", "#059669"),
                ("^VIX_diff", "NDX vs VIX 变动", "#ef4444"),
                ("^TNX_diff", "NDX vs 10Y美债变动", "#d97706"),
                ("DX-Y.NYB", "NDX vs 美元指数 (DXY)", "#7c3aed"),
            ]:
                if col in wk_ret.columns:
                    rc = wk_ret["^NDX"].rolling(52, min_periods=26).corr(wk_ret[col]).dropna()
                    if cutoff_4y is not None:
                        rc = rc.loc[cutoff_4y:]
                    if not rc.empty:
                        fig.add_trace(
                            go.Scatter(x=rc.index, y=rc.values, name=name, line={"color": color, "width": 2.0}),
                            row=1,
                            col=1,
                        )

        if "^HSI" in wk_ret.columns:
            for col, name, color in [
                ("510300.SH", "HSI vs A股沪深300", "#2563eb"),
                ("^GSPC", "HSI vs 标普500", "#0891b2"),
                ("DX-Y.NYB", "HSI vs 美元指数 (DXY)", "#9333ea"),
                ("USDCNY", "HSI vs 人民币汇率 (USDCNY)", "#dc2626"),
            ]:
                if col in wk_ret.columns:
                    rc = wk_ret["^HSI"].rolling(52, min_periods=26).corr(wk_ret[col]).dropna()
                    if cutoff_4y is not None:
                        rc = rc.loc[cutoff_4y:]
                    if not rc.empty:
                        fig.add_trace(
                            go.Scatter(x=rc.index, y=rc.values, name=name, line={"color": color, "width": 2.0}),
                            row=2,
                            col=1,
                        )

    fig.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.6)", row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.6)", row=2, col=1)
    fig.update_layout(
        height=490,
        margin={"l": 52, "r": 20, "t": 40, "b": 78},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#64748b"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "top", "y": -0.13, "x": 0},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    fig.update_yaxes(range=[-1.0, 1.0], showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    return fig.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_HTML_CONFIG)


def _build_plotly_winrate_chart_html(cond_stats: list[dict[str, Any]]) -> str:
    """Build side-by-side Plotly comparison of 60-day Win Rate (%) and Median + P25/P75 Return (%)."""
    sub = [c for c in cond_stats if c.get("horizon_days") == 60]
    if not sub:
        sub = cond_stats[:8]
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.08,
        subplot_titles=("未来 +60 日历史胜率 (%)", "未来 +60 日中位数收益与 P25–P75 分布 (%)"),
    )
    if sub:
        ordered = sorted(sub, key=lambda x: float(x["win_rate"]))
        labels = [
            f"{'⚡ ' if c.get('is_active_now') else ''}{c['name'].split(' ')[0]} · {c['short_tag']}"
            for c in ordered
        ]
        wrs = [float(c["win_rate"]) for c in ordered]
        wr_colors = [
            "#059669" if w >= 65.0 else ("#d97706" if w >= 50.0 else "#dc2626")
            for w in wrs
        ]
        meds = [float(c["median"]) for c in ordered]
        err_plus = [max(0.0, float(c["p75"]) - float(c["median"])) for c in ordered]
        err_minus = [max(0.0, float(c["median"]) - float(c["p25"])) for c in ordered]
        med_colors = ["#059669" if m >= 0 else "#dc2626" for m in meds]

        fig.add_trace(
            go.Bar(
                y=labels,
                x=wrs,
                orientation="h",
                name="胜率 (%)",
                marker_color=wr_colors,
                text=[f"{w:.1f}%" for w in wrs],
                textposition="outside",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                y=labels,
                x=meds,
                mode="markers+text",
                name="中位数 (P25–P75)",
                cliponaxis=False,
                marker={"size": 10, "color": med_colors},
                text=[f"{m:+.1f}%" for m in meds],
                textposition="top center",
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": err_plus,
                    "arrayminus": err_minus,
                    "color": "rgba(100,116,139,0.7)",
                    "thickness": 2.2,
                    "width": 5,
                },
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        fig.add_vline(x=50, line_dash="dash", line_color="rgba(148,163,184,0.7)", row=1, col=1)
        fig.add_vline(x=0, line_dash="dash", line_color="rgba(148,163,184,0.7)", row=1, col=2)

    fig.update_layout(
        height=max(320, 44 * len(sub) + 90),
        margin={"l": 175, "r": 32, "t": 42, "b": 38},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#64748b", "size": 12},
    )
    fig.update_xaxes(range=[0, 112], showgrid=True, gridcolor="rgba(148,163,184,0.18)", row=1, col=1)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)", row=1, col=2)
    fig.update_yaxes(showgrid=False)
    return fig.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_HTML_CONFIG)


def _extract_top_drawdowns(
    nav: pd.Series,
    bench_nav: pd.Series | None = None,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Extract the worst distinct peak-to-trough-to-recovery drawdown episodes."""
    if len(nav) < 5:
        return []
    dd = nav / nav.cummax() - 1.0
    episodes: list[dict[str, Any]] = []
    in_dd = False
    peak_dt = nav.index[0]
    trough_dt = nav.index[0]
    min_dd = 0.0

    for dt, val in dd.items():
        v = float(val)
        if v < -1e-6:
            if not in_dd:
                in_dd = True
                # Peak is the previous bar right before entering drawdown
                pos = nav.index.get_loc(dt)
                peak_dt = nav.index[max(0, int(pos) - 1)] if isinstance(pos, int) else dt
                trough_dt = dt
                min_dd = v
            elif v < min_dd:
                min_dd = v
                trough_dt = dt
        elif in_dd:
            episodes.append(
                {
                    "peak_date": peak_dt,
                    "trough_date": trough_dt,
                    "recovery_date": dt,
                    "max_dd": min_dd,
                }
            )
            in_dd = False
            min_dd = 0.0

    if in_dd:
        episodes.append(
            {
                "peak_date": peak_dt,
                "trough_date": trough_dt,
                "recovery_date": None,
                "max_dd": min_dd,
            }
        )

    episodes.sort(key=lambda e: float(e["max_dd"]))
    out: list[dict[str, Any]] = []
    last_dt = nav.index[-1]
    for ep in episodes[:top_n]:
        p_dt = pd.Timestamp(ep["peak_date"])
        t_dt = pd.Timestamp(ep["trough_date"])
        r_dt = pd.Timestamp(ep["recovery_date"]) if ep["recovery_date"] is not None else None
        decline_days = max(1, int((t_dt - p_dt).days))
        total_days = int((r_dt - p_dt).days) if r_dt is not None else int((last_dt - p_dt).days)

        bench_ret: float | None = None
        if bench_nav is not None and not bench_nav.empty:
            b_sub = bench_nav.loc[p_dt:t_dt].dropna()
            if len(b_sub) >= 2 and float(b_sub.iloc[0]) > 0:
                bench_ret = round(float((b_sub.iloc[-1] / b_sub.iloc[0] - 1.0) * 100.0), 2)

        out.append(
            {
                "peak_date": p_dt.strftime("%Y-%m-%d"),
                "trough_date": t_dt.strftime("%Y-%m-%d"),
                "recovery_date": r_dt.strftime("%Y-%m-%d") if r_dt is not None else "尚未修复",
                "max_dd": round(float(ep["max_dd"]) * 100.0, 2),
                "decline_days": decline_days,
                "total_days": total_days,
                "bench_same_window": bench_ret,
            }
        )
    return out


def _compute_backtest_analytics(results: list[BacktestResult]) -> dict[str, Any]:
    """Compute rich institutional backtest analytics: yearly/monthly returns, alpha, capture, DD episodes, attribution, trades."""
    if not results:
        return {}
    bench = next((r for r in results if r.strategy_name == "benchmark_60_40"), results[-1])
    bench_nav = bench.nav
    bench_daily = bench_nav.pct_change().dropna()
    bench_monthly = bench_nav.resample("ME").last().dropna().pct_change().dropna()

    per_strategy: dict[str, dict[str, Any]] = {}
    all_years: set[int] = set()

    for res in results:
        nav = res.nav.dropna()
        m = res.metrics
        daily = nav.pct_change().dropna()
        monthly_nav = nav.resample("ME").last().dropna()
        monthly_ret = monthly_nav.pct_change().dropna()

        # YTD, 1Y, current underwater drawdown
        last_dt = nav.index[-1]
        ytd_base = nav[nav.index.year < last_dt.year]
        ytd_ret = float(nav.iloc[-1] / ytd_base.iloc[-1] - 1.0) if not ytd_base.empty else float(nav.iloc[-1] / nav.iloc[0] - 1.0)
        one_yr_cut = last_dt - pd.DateOffset(years=1)
        sub_1y = nav.loc[one_yr_cut:]
        ret_1y = float(sub_1y.iloc[-1] / sub_1y.iloc[0] - 1.0) if len(sub_1y) >= 2 else None
        curr_dd = float(res.drawdown.iloc[-1]) if not res.drawdown.empty else 0.0

        # Monthly win rate & payoff ratio
        pos_m = monthly_ret[monthly_ret > 0]
        neg_m = monthly_ret[monthly_ret <= 0]
        m_payoff = (
            round(float(pos_m.mean() / abs(neg_m.mean())), 2)
            if (not pos_m.empty and not neg_m.empty and abs(float(neg_m.mean())) > 1e-8)
            else None
        )
        best_m = round(float(monthly_ret.max() * 100.0), 2) if not monthly_ret.empty else None
        worst_m = round(float(monthly_ret.min() * 100.0), 2) if not monthly_ret.empty else None

        # Relative metrics vs 60/40 benchmark
        excess_cagr = round((m.cagr - bench.metrics.cagr) * 100.0, 2)
        aligned_d = pd.concat([daily.rename("s"), bench_daily.rename("b")], axis=1).dropna()
        info_ratio: float | None = None
        if len(aligned_d) >= 20:
            ex = aligned_d["s"] - aligned_d["b"]
            te = float(ex.std(ddof=1) * np.sqrt(252.0))
            if te > 1e-8:
                info_ratio = round(float((ex.mean() * 252.0) / te), 2)

        aligned_m = pd.concat([monthly_ret.rename("s"), bench_monthly.rename("b")], axis=1).dropna()
        up_cap: float | None = None
        down_cap: float | None = None
        if not aligned_m.empty:
            up_sub = aligned_m[aligned_m["b"] > 0]
            dn_sub = aligned_m[aligned_m["b"] < 0]
            if not up_sub.empty and abs(float(up_sub["b"].mean())) > 1e-8:
                up_cap = round(float(up_sub["s"].mean() / up_sub["b"].mean() * 100.0), 1)
            if not dn_sub.empty and abs(float(dn_sub["b"].mean())) > 1e-8:
                down_cap = round(float(dn_sub["s"].mean() / dn_sub["b"].mean() * 100.0), 1)

        # Calendar year returns & Year x Month heatmap
        yearly_map: dict[str, float] = {}
        heatmap_rows: list[dict[str, Any]] = []
        years_present = sorted(set(nav.index.year))
        all_years.update(years_present)
        for yr in years_present:
            yr_nav = nav[nav.index.year == yr]
            prev_nav = nav[nav.index.year < yr]
            base_val = float(prev_nav.iloc[-1]) if not prev_nav.empty else float(yr_nav.iloc[0])
            yr_ret = round(float((yr_nav.iloc[-1] / base_val - 1.0) * 100.0), 2) if base_val > 0 else 0.0
            yearly_map[str(yr)] = yr_ret

            m_vals: list[float | None] = []
            for mo in range(1, 13):
                mo_s = monthly_ret[(monthly_ret.index.year == yr) & (monthly_ret.index.month == mo)]
                m_vals.append(round(float(mo_s.iloc[0] * 100.0), 2) if not mo_s.empty else None)
            heatmap_rows.append({"year": yr, "months": m_vals, "ytd": yr_ret})
        heatmap_rows.reverse()

        # Market & FX attribution
        attrib_items: list[dict[str, Any]] = []
        if res.market_contrib is not None and not res.market_contrib.empty:
            for k, v in res.market_contrib.items():
                if np.isfinite(float(v)):
                    attrib_items.append({"label": str(k), "value": round(float(v) * 100.0, 2)})
        attrib_items.append({"label": "汇率 FX 贡献", "value": round(float(res.fx_return_contrib) * 100.0, 2)})

        # Recent 15 trades
        recent_trades: list[dict[str, Any]] = []
        if res.trades is not None and not res.trades.empty:
            tail_tr = res.trades.tail(15).iloc[::-1]
            for _, tr in tail_tr.iterrows():
                recent_trades.append(
                    {
                        "decision_date": pd.Timestamp(tr["decision_date"]).strftime("%Y-%m-%d"),
                        "exec_date": pd.Timestamp(tr["exec_date"]).strftime("%Y-%m-%d"),
                        "symbol": str(tr["symbol"]),
                        "market": str(tr["market"]),
                        "side": str(tr["side"]),
                        "notional_base": round(float(tr["notional_base"]), 0),
                        "cost_base": round(float(tr["cost_base"]), 1),
                        "target_weight": round(float(tr["target_weight"]) * 100.0, 1),
                    }
                )

        per_strategy[res.strategy_name] = {
            "strategy_name": res.strategy_name,
            "start_date": m.start_date,
            "end_date": m.end_date,
            "cagr": round(m.cagr * 100.0, 2),
            "total_return": round(m.total_return * 100.0, 2),
            "ytd_return": round(ytd_ret * 100.0, 2),
            "ret_1y": round(ret_1y * 100.0, 2) if ret_1y is not None else None,
            "ann_vol": round(m.annual_volatility * 100.0, 2),
            "sharpe": round(m.sharpe, 2),
            "sortino": round(m.sortino, 2),
            "max_dd": round(m.max_drawdown * 100.0, 2),
            "curr_dd": round(curr_dd * 100.0, 2),
            "calmar": round(m.calmar, 2),
            "max_dd_duration_days": int(m.max_dd_duration_days),
            "win_rate_monthly": round(m.win_rate_monthly * 100.0, 1),
            "monthly_payoff": m_payoff,
            "best_month": best_m,
            "worst_month": worst_m,
            "annual_turnover": round(m.annual_turnover * 100.0, 1),
            "total_cost_drag": round(m.total_cost_drag * 100.0, 2),
            "n_trades": int(m.n_trades),
            "fx_return_contrib": round(float(res.fx_return_contrib) * 100.0, 2),
            "excess_cagr": excess_cagr,
            "info_ratio": info_ratio,
            "up_capture": up_cap,
            "down_capture": down_cap,
            "yearly_returns": yearly_map,
            "monthly_heatmap": heatmap_rows,
            "attribution": attrib_items,
            "top_drawdowns": _extract_top_drawdowns(nav, bench_nav=bench_nav, top_n=5),
            "recent_trades": recent_trades,
        }

    # Macro A/B comparison pairs
    macro_ab_pairs: list[dict[str, Any]] = []
    for base_name in ["trend_risk_parity", "dual_momentum"]:
        mac_name = f"{base_name}+macro"
        if base_name in per_strategy and mac_name in per_strategy:
            b_obj = per_strategy[base_name]
            m_obj = per_strategy[mac_name]
            d_cagr = round(m_obj["cagr"] - b_obj["cagr"], 2)
            d_dd = round(abs(b_obj["max_dd"]) - abs(m_obj["max_dd"]), 2)  # positive = reduced drawdown
            d_sharpe = round(m_obj["sharpe"] - b_obj["sharpe"], 2)
            d_calmar = round(m_obj["calmar"] - b_obj["calmar"], 2)
            verdict = (
                f"叠加宏观风控后，最大回撤收窄 {d_dd:+.2f}%，夏普 {d_sharpe:+.2f}，卡玛 {d_calmar:+.2f}"
                if d_dd >= 0
                else f"叠加宏观风控后，CAGR {d_cagr:+.2f}%，夏普 {d_sharpe:+.2f}"
            )
            macro_ab_pairs.append(
                {
                    "base": base_name,
                    "macro": mac_name,
                    "base_cagr": b_obj["cagr"],
                    "macro_cagr": m_obj["cagr"],
                    "delta_cagr": d_cagr,
                    "base_dd": b_obj["max_dd"],
                    "macro_dd": m_obj["max_dd"],
                    "dd_saved": d_dd,
                    "base_sharpe": b_obj["sharpe"],
                    "macro_sharpe": m_obj["sharpe"],
                    "delta_sharpe": d_sharpe,
                    "delta_calmar": d_calmar,
                    "verdict": verdict,
                }
            )

    sorted_years = [str(y) for y in sorted(all_years)]
    yearly_matrix = {
        "years": sorted_years,
        "rows": [
            {
                "strategy": r.strategy_name,
                "values": [per_strategy[r.strategy_name]["yearly_returns"].get(y) for y in sorted_years],
                "total_return": per_strategy[r.strategy_name]["total_return"],
                "cagr": per_strategy[r.strategy_name]["cagr"],
            }
            for r in results
        ],
    }

    return {
        "order": [r.strategy_name for r in results],
        "benchmark_name": bench.strategy_name,
        "strategies": per_strategy,
        "macro_ab": macro_ab_pairs,
        "yearly_matrix": yearly_matrix,
    }


def _build_plotly_risk_return_scatter_html(results: list[BacktestResult]) -> str:
    """Build interactive Risk-Return Efficient Frontier scatter plot (Ann Vol vs CAGR, colored by Sharpe)."""
    fig = go.Figure()
    palette = ["#2563eb", "#0891b2", "#7c3aed", "#d97706", "#64748b", "#059669"]
    xs = [res.metrics.annual_volatility * 100.0 for res in results]
    ys = [res.metrics.cagr * 100.0 for res in results]
    x_min, x_max = (min(xs), max(xs)) if xs else (0.0, 10.0)
    y_min, y_max = (min(ys), max(ys)) if ys else (0.0, 10.0)
    x_span = max(2.0, x_max - x_min)
    y_span = max(2.0, y_max - y_min)

    for idx, res in enumerate(results):
        m = res.metrics
        x_val = m.annual_volatility * 100.0
        y_val = m.cagr * 100.0
        # Keep edge labels comfortably inside plot bounds so they never touch axes
        if x_val <= x_min + x_span * 0.12:
            tpos = "top right"
        elif x_val >= x_max - x_span * 0.12:
            tpos = "top left"
        else:
            tpos = "top center"

        fig.add_trace(
            go.Scatter(
                x=[x_val],
                y=[y_val],
                mode="markers+text",
                name=res.strategy_name,
                text=[res.strategy_name],
                textposition=tpos,
                cliponaxis=False,
                marker={
                    "size": max(14, min(30, 12 + max(0.0, m.sharpe) * 10)),
                    "color": palette[idx % len(palette)],
                    "line": {"width": 1.5, "color": "#ffffff"},
                },
                hovertemplate=(
                    f"<b>{res.strategy_name}</b><br>"
                    f"CAGR: {m.cagr * 100:.2f}%<br>"
                    f"年化波动率: {m.annual_volatility * 100:.2f}%<br>"
                    f"夏普比率: {m.sharpe:.2f}<br>"
                    f"最大回撤: {m.max_drawdown * 100:.2f}%<br>"
                    f"卡玛比率: {m.calmar:.2f}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        height=370,
        margin={"l": 64, "r": 32, "t": 32, "b": 60},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#64748b"},
        showlegend=False,
        xaxis={
            "title": "年化波动率 Ann Vol (%) ← 越左越稳",
            "range": [max(0.0, x_min - x_span * 0.18), x_max + x_span * 0.18],
            "gridcolor": "rgba(148,163,184,0.18)",
        },
        yaxis={
            "title": "年化复合收益 CAGR (%) ↑ 越高越好",
            "range": [y_min - y_span * 0.20, y_max + y_span * 0.28],
            "gridcolor": "rgba(148,163,184,0.18)",
        },
    )
    return fig.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_HTML_CONFIG)


def _build_plotly_rolling_backtest_html(results: list[BacktestResult]) -> str:
    """Build 2-row interactive Rolling 252D Return (%) & Rolling 252D Sharpe stability chart."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "滚动 1 年 (252 交易日) 收益率 (%)",
            "滚动 1 年 (252 交易日) 夏普比率（稳定性检验）",
        ),
    )
    palette = ["#2563eb", "#0891b2", "#7c3aed", "#d97706", "#64748b", "#059669"]
    # Focus on top strategies + 60/40 benchmark to keep curves super readable
    focus_names = {
        results[0].strategy_name,
        "trend_risk_parity+macro",
        "dual_momentum",
        "benchmark_60_40",
    }
    shown = [r for r in results if r.strategy_name in focus_names] or results[:4]

    for idx, res in enumerate(shown):
        color = palette[idx % len(palette)]
        nav = res.nav.dropna()
        if len(nav) < 260:
            continue
        r1y = (nav / nav.shift(252) - 1.0).dropna() * 100.0
        dret = nav.pct_change().dropna()
        r_sharpe = (
            (dret.rolling(252).mean() * 252.0)
            / (dret.rolling(252).std(ddof=1) * np.sqrt(252.0))
        ).replace([np.inf, -np.inf], np.nan).dropna()

        dash = "dot" if res.strategy_name.startswith("benchmark") else "solid"
        width = 2.4 if idx == 0 else 1.7
        fig.add_trace(
            go.Scatter(
                x=r1y.index,
                y=r1y.values,
                name=res.strategy_name,
                line={"color": color, "width": width, "dash": dash},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=r_sharpe.index,
                y=r_sharpe.values,
                name=f"{res.strategy_name} Sharpe",
                line={"color": color, "width": width, "dash": dash},
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    fig.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.6)", row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.6)", row=2, col=1)
    fig.add_hline(y=1.0, line_dash="dot", line_color="rgba(5,150,105,0.45)", row=2, col=1)
    fig.update_layout(
        height=490,
        margin={"l": 52, "r": 20, "t": 40, "b": 68},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#64748b"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "top", "y": -0.12, "x": 0},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    return fig.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_HTML_CONFIG)


def build_dashboard_report(
    store: DuckDBStore,
    settings: SettingsConfig,
    universe: UniverseConfig,
    watchlist: WatchlistConfig | None = None,
    macro_calendar: MacroCalendarConfig | None = None,
    institutional_cfg: InstitutionalConfig | None = None,
    earnings_calendar: EarningsCalendarConfig | None = None,
    risk_radar_cfg: RiskRadar2027Config | None = None,
    global_events: GlobalEventsConfig | None = None,
    start_date: date | None = date(2016, 1, 1),
    end_date: date | None = None,
    include_macro: bool = True,
    output_dir: Path | None = None,
    reports_root: Path | None = None,
    state_path: Path | None = None,
) -> Path:
    """Build a unified, self-contained interactive HTML report portal in reports/dashboard/index.html."""
    panel = store.load_panel(universe=universe, base_currency=settings.base_currency)
    bars_df = store.read_all_bars()
    fx_df = store.read_all_fx()
    watch_df = store.read_watchlist_bars()
    macro_df = store.read_macro_series()
    fund_13f_df = store.read_fund_13f()
    etf_hold_df = store.read_etf_holdings()
    earnings_df = store.read_earnings()
    sec_filings_df = store.read_sec_filings()
    sec_form4_df = store.read_sec_form4()
    guidance_df = store.read_guidance()
    capex_df = store.read_capex()
    sentiment_df = store.read_stock_sentiment()
    macro_panel = MacroPanel.from_bars(watch_df) if not watch_df.empty else None
    cal = macro_calendar or load_macro_calendar()
    inst_cfg = institutional_cfg or load_institutional()
    er_cfg = earnings_calendar or load_earnings_calendar()
    radar_cfg = risk_radar_cfg or load_risk_radar_2027()
    ge_cfg = global_events or load_global_events()

    bt = CrossMarketBacktester(settings=settings, universe=universe, apply_risk_overlay=True)
    bt_bench = CrossMarketBacktester(settings=settings, universe=universe, apply_risk_overlay=False)

    results: list[BacktestResult] = [
        bt.run(panel, build_strategy("trend_risk_parity", settings), start_date=start_date, end_date=end_date),
        bt.run(panel, build_strategy("dual_momentum", settings), start_date=start_date, end_date=end_date),
    ]
    if include_macro and macro_panel is not None and not macro_panel.close.empty:
        ms = settings.model_copy(deep=True)
        ms.macro_regime.enabled = True
        bt_m = CrossMarketBacktester(settings=ms, universe=universe, apply_risk_overlay=True)
        results.insert(
            1,
            bt_m.run(
                panel,
                build_strategy("trend_risk_parity", ms),
                start_date=start_date,
                end_date=end_date,
                macro_panel=macro_panel,
                strategy_name_override="trend_risk_parity+macro",
            ),
        )
        results.insert(
            3,
            bt_m.run(
                panel,
                build_strategy("dual_momentum", ms),
                start_date=start_date,
                end_date=end_date,
                macro_panel=macro_panel,
                strategy_name_override="dual_momentum+macro",
            ),
        )

    results.extend(
        [
            bt_bench.run(panel, build_strategy("benchmark_60_40", settings), start_date=start_date, end_date=end_date, rebalance_frequency="ME"),
            bt_bench.run(panel, build_strategy("benchmark_equal_weight", settings), start_date=start_date, end_date=end_date, rebalance_frequency="ME"),
        ]
    )

    # Latest rebalance signals & holdings
    state = load_or_init_portfolio_state(settings, state_path=state_path)
    out_dir = output_dir or (project_root() / "reports" / "dashboard")
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_tmp = out_dir / "_signal_cache"

    signal_cards: dict[str, dict[str, Any]] = {}
    for label, strat_name, use_macro in [
        ("trend_risk_parity", "trend_risk_parity", False),
        ("trend_risk_parity+macro", "trend_risk_parity", True),
        ("dual_momentum", "dual_momentum", False),
        ("dual_momentum+macro", "dual_momentum", True),
    ]:
        if use_macro and (macro_panel is None or macro_panel.close.empty):
            continue
        s_copy = settings.model_copy(deep=True)
        s_copy.macro_regime.enabled = use_macro
        payload, _ = generate_rebalance_signal(
            panel=panel,
            settings=s_copy,
            universe=universe,
            strategy_name=strat_name,
            state=state,
            archive_dir=sig_tmp,
            macro_panel=macro_panel if use_macro else None,
        )
        signal_cards[label] = {
            "as_of_utc": payload.as_of_utc,
            "macro_scale": payload.macro_scale,
            "gross_risk_weight": payload.gross_risk_weight,
            "cash_weight": payload.cash_weight,
            "est_turnover": payload.est_turnover,
            "buy_count": payload.buy_count,
            "sell_count": payload.sell_count,
            "hold_count": payload.hold_count,
            "actions": [a.model_dump() for a in payload.actions],
            "warnings": payload.quality_warnings,
        }

    # Latest US/HK market watch digest (without overwriting reports/market_watch if read-only)
    digest: MarketWatchDigest | None = None
    if watchlist is not None and not watch_df.empty:
        digest = build_market_watch_digest(
            bars_df=watch_df,
            watchlist=watchlist,
            alert_cfg=settings.watch_alerts,
            session="all",
            archive_dir=sig_tmp,
        )

    macro_report = build_macro_monitor_report(
        macro_df=macro_df,
        watch_df=watch_df,
        calendar=cal,
        alert_cfg=settings.watch_alerts,
    )

    combined_px = pd.concat([bars_df, watch_df], ignore_index=True) if (not bars_df.empty or not watch_df.empty) else pd.DataFrame()
    holdings_report = build_holdings_monitor_report(
        inst_cfg=inst_cfg,
        fund_13f_df=fund_13f_df,
        etf_holdings_df=etf_hold_df,
        price_df=combined_px,
    )
    events_report = build_events_and_earnings_report(
        earnings_cfg=er_cfg,
        earnings_df=earnings_df,
        macro_calendar=cal,
        price_df=combined_px,
        global_events_cfg=ge_cfg,
    )
    sec_guidance_report = build_sec_and_guidance_report(
        earnings_cfg=er_cfg,
        filings_df=sec_filings_df,
        form4_df=sec_form4_df,
        guidance_df=guidance_df,
    )
    risk_radar_report = build_risk_radar_2027_report(
        cfg=radar_cfg,
        macro_df=macro_df,
        watch_df=watch_df,
        fx_df=fx_df,
        capex_df=capex_df,
        guidance_df=guidance_df,
        filings_df=sec_filings_df,
    )
    bull_bear_report = build_bull_bear_report(
        inst_cfg=inst_cfg,
        sentiment_df=sentiment_df,
        fund_13f_df=fund_13f_df,
    )

    corr_data = _compute_factor_correlations(store, bars_df, watch_df)
    cond_stats = _compute_conditional_stats(watch_df)
    bt_analytics = _compute_backtest_analytics(results)
    archives = _scan_report_archives(reports_root or (project_root() / "reports"))

    # Plotly HTML snippets (include Plotly JS once on the landing trend chart)
    trend_plot_html = _build_plotly_recent_trend_html(watch_df)
    rates_vix_plot_html = _build_plotly_rates_dxy_vix_html(watch_df)
    inf_labor_plot_html = _build_plotly_inflation_labor_html(macro_df)
    rolling_corr_plot_html = _build_plotly_rolling_corr_html(store, bars_df, watch_df)
    winrate_plot_html = _build_plotly_winrate_chart_html(cond_stats)
    nav_plot_html = _build_plotly_nav_html(results, include_js=False)
    risk_return_plot_html = _build_plotly_risk_return_scatter_html(results)
    rolling_bt_plot_html = _build_plotly_rolling_backtest_html(results)
    exp_plot_html = _build_plotly_exposure_html(results[0], universe)

    # Top KPI cards: prioritize latest daily closes & 1D moves + 60D inline SVG sparklines
    watch_by_sym = {r.symbol: r for r in digest.rows} if digest is not None else {}
    spark_series: dict[str, list[float]] = {}
    if not watch_df.empty:
        for sym in ("^GSPC", "^NDX", "^SOX", "^HSI"):
            sub_s = watch_df[watch_df["symbol"] == sym].sort_values("trade_date")["adj_close"].dropna().tail(60)
            if len(sub_s) >= 2:
                spark_series[sym] = [float(x) for x in sub_s.tolist()]

    top_cards_html: list[str] = []
    for sym, label in [
        ("^GSPC", "标普 500 (^GSPC)"),
        ("^NDX", "纳斯达克 100 (^NDX)"),
        ("^SOX", "费城半导体 (^SOX)"),
        ("^HSI", "恒生指数 (^HSI)"),
    ]:
        row = watch_by_sym.get(sym)
        if row is not None:
            cls = "pos" if (row.ret_1d or 0) > 0 else ("neg" if (row.ret_1d or 0) < 0 else "")
            vals_60 = spark_series.get(sym, [])
            spark_pos = (vals_60[-1] >= vals_60[0]) if len(vals_60) >= 2 else ((row.ret_20d or 0) >= 0)
            spark_svg = _build_svg_sparkline(vals_60, spark_pos)
            top_cards_html.append(
                f"<div class='card kpi-card ticker-tile' style='margin:0'>"
                f"<div style='display:flex;justify-content:space-between;align-items:center;gap:8px'>"
                f"<div style='min-width:0'>"
                f"<div class='sub' style='margin:0;font-size:11.5px'>{html.escape(label)} · {row.last_date}</div>"
                f"<div class='kpi-val {cls}' style='font-size:19px;margin:2px 0'>{row.last_close:,.2f} "
                f"<span style='font-size:13px'>({_fmt_pct(row.ret_1d, signed=True)})</span></div>"
                f"</div>"
                f"{spark_svg}"
                f"</div>"
                f"<div class='sub' style='margin:2px 0 0;font-size:11.5px'>5日 {_fmt_pct(row.ret_5d, signed=True)} · 20日 {_fmt_pct(row.ret_20d, signed=True)} · <b>{row.trend_state}</b></div>"
                f"</div>"
            )
    if not top_cards_html:
        primary_m = results[0].metrics
        top_cards_html = [
            f"<div class='card' style='margin:0'><div class='sub'>主策略 ({html.escape(results[0].strategy_name)}) CAGR</div><div class='kpi-val pos'>{_fmt_pct(primary_m.cagr)}</div><div class='sub'>总回报 {_fmt_pct(primary_m.total_return)}</div></div>",
            f"<div class='card' style='margin:0'><div class='sub'>夏普 / 卡玛</div><div class='kpi-val'>{primary_m.sharpe:.2f} / {primary_m.calmar:.2f}</div><div class='sub'>最大回撤 {_fmt_pct(primary_m.max_drawdown)}</div></div>",
        ]
    kpi_rows_html = []
    bt_strats = bt_analytics.get("strategies", {})
    for idx, res in enumerate(results):
        m = res.metrics
        extra = bt_strats.get(res.strategy_name, {})
        ret1y = extra.get("ret_1y")
        ex_cagr = extra.get("excess_cagr")
        hl = " class='highlight-row'" if idx == 0 else ""
        r1y_s = f"{ret1y:+.2f}%" if ret1y is not None else "N/A"
        ex_s = f"{ex_cagr:+.2f}%" if ex_cagr is not None else "—"
        kpi_rows_html.append(
            f"<tr{hl}>"
            f"<td><b>{html.escape(res.strategy_name)}</b></td>"
            f"<td><b>{_fmt_pct(m.cagr)}</b></td>"
            f"<td>{_fmt_pct(m.total_return)}</td>"
            f"<td>{r1y_s}</td>"
            f"<td>{ex_s}</td>"
            f"<td>{_fmt_pct(m.annual_volatility)}</td>"
            f"<td><b>{m.sharpe:.2f}</b></td>"
            f"<td>{m.sortino:.2f}</td>"
            f"<td class='neg'>{_fmt_pct(m.max_drawdown)}</td>"
            f"<td>{m.max_dd_duration_days}天</td>"
            f"<td>{m.calmar:.2f}</td>"
            f"<td>{_fmt_pct(m.win_rate_monthly)}</td>"
            f"<td>{_fmt_pct(m.annual_turnover)}</td>"
            f"<td>{_fmt_pct(m.total_cost_drag)}</td>"
            f"<td>{m.n_trades}</td>"
            f"</tr>"
        )

    generated_ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    latest_bar_date = panel.dates[-1].strftime("%Y-%m-%d")

    data_health = [
        {
            "name": "跨市场核心 ETF / FX",
            "status": "OK" if not bars_df.empty else "EMPTY",
            "count": f"{int(bars_df['symbol'].nunique()) if not bars_df.empty else 0} 只标的",
            "latest": latest_bar_date,
            "detail": "美/港/A 股回测与调仓基础仓",
        },
        {
            "name": "美股 & 港股行情监控池",
            "status": "OK" if not watch_df.empty else "EMPTY",
            "count": f"{int(watch_df['symbol'].nunique()) if not watch_df.empty else 0} 只监控标的",
            "latest": pd.Timestamp(watch_df["trade_date"].max()).strftime("%Y-%m-%d") if not watch_df.empty else "N/A",
            "detail": "含费城半导体、GICS 板块、港股科技与 VIX/TNX",
        },
        {
            "name": "官方 FRED 宏观经济序列",
            "status": "OK" if not macro_df.empty else "EMPTY",
            "count": f"{int(macro_df['series_id'].nunique()) if not macro_df.empty else 0} / {len(cal.fred_series)} 序列",
            "latest": pd.Timestamp(macro_df["obs_date"].max()).strftime("%Y-%m-%d") if not macro_df.empty else "N/A",
            "detail": "FOMC 利率、CPI/核心PCE、非农/失业/初请/GDP、10Y-2Y",
        },
        {
            "name": "SEC EDGAR 13F 顶级基金",
            "status": "OK" if not fund_13f_df.empty else "EMPTY",
            "count": f"{int(fund_13f_df['fund_id'].nunique()) if not fund_13f_df.empty else 0} / {len(inst_cfg.funds)} 家机构",
            "latest": pd.Timestamp(fund_13f_df["report_date"].max()).strftime("%Y-%m-%d") if not fund_13f_df.empty else "N/A",
            "detail": "巴菲特、桥水、ARK、高瓴、李录、泰珀、科图、德鲁肯米勒",
        },
        {
            "name": "热门 ETF 前十大重仓快照",
            "status": "OK" if not etf_hold_df.empty else "EMPTY",
            "count": f"{int(etf_hold_df['etf_symbol'].nunique()) if not etf_hold_df.empty else 0} / {len(inst_cfg.etfs)} 只 ETF",
            "latest": pd.Timestamp(etf_hold_df["snapshot_date"].max()).strftime("%Y-%m-%d") if not etf_hold_df.empty else "N/A",
            "detail": f"已累积 {int(etf_hold_df['snapshot_date'].nunique()) if not etf_hold_df.empty else 0} 期快照用于变动对比",
        },
        {
            "name": "美/港股重点财报与全球大事件",
            "status": "OK" if (not earnings_df.empty or events_report.global_events) else "EMPTY",
            "count": f"{int(earnings_df['symbol'].nunique()) if not earnings_df.empty else 0} 财报 · {len(events_report.global_events)} 全球事件",
            "latest": events_report.as_of_date,
            "detail": f"30天内全球重磅 {events_report.global_events_30d_count} 项 · 高波动共振周 {len(events_report.high_vol_weeks)} 个",
        },
        {
            "name": "SEC 披露 & 业绩指引",
            "status": "OK" if (not sec_filings_df.empty or not guidance_df.empty) else "EMPTY",
            "count": f"{len(sec_guidance_report.eight_k_events)} 8-K · {len(sec_guidance_report.form4_trades)} Form4 · {len(sec_guidance_report.guidance_rows)} 指引",
            "latest": sec_guidance_report.as_of_date,
            "detail": "10-K/10-Q/8-K 突发事项、Form 4 高管买卖与下季/全年指引",
        },
        {
            "name": "2027 风险雷达 & 云厂 CapEx",
            "status": "OK" if not capex_df.empty else "EMPTY",
            "count": f"{len(risk_radar_report.capex_rows)} 大云厂 · 风险分 {risk_radar_report.overall_score}/100",
            "latest": risk_radar_report.as_of_date,
            "detail": f"通胀反弹 · AI CapEx (${risk_radar_report.total_latest_capex_b:.0f}B/季) · 政策地缘",
        },
        {
            "name": "做空比例 & 多空情绪快照",
            "status": "OK" if not sentiment_df.empty else "EMPTY",
            "count": f"{len(bull_bear_report.stocks)} 只个股 · {bull_bear_report.total_put_bets} PUT / {bull_bear_report.total_call_bets} CALL",
            "latest": bull_bear_report.as_of_date,
            "detail": "FINRA 做空比例与月变动、期权 P/C 比、4 个月机构多空评级变化",
        },
    ]

    watch_payload = digest.model_dump() if digest is not None else {"rows": [], "alerts": [], "macro": {}}
    client_payload = {
        "base_currency": settings.base_currency,
        "generated_ts": generated_ts,
        "latest_bar_date": latest_bar_date,
        "state": state.model_dump(),
        "signals": signal_cards,
        "watch": watch_payload,
        "macro_monitor": macro_report.model_dump(),
        "events_earnings": events_report.model_dump(),
        "sec_guidance": sec_guidance_report.model_dump(),
        "risk_radar_2027": risk_radar_report.model_dump(),
        "bull_bear_short": bull_bear_report.model_dump(),
        "holdings_monitor": holdings_report.model_dump(),
        "backtest": bt_analytics,
        "correlations": corr_data,
        "conditional": cond_stats,
        "data_health": data_health,
        "archives": archives,
    }
    payload_json = json.dumps(client_payload, ensure_ascii=False).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Quant MVP · 交互式量化报告中心</title>
  <style>
    :root {{
      --bg: #f3f5f9;
      --card: #ffffff;
      --border: #e5e9f0;
      --fg: #0f172a;
      --muted: #64748b;
      --primary: #2563eb;
      --primary-fg: #ffffff;
      --ok: #059669;
      --warn: #d97706;
      --err: #dc2626;
      --soft: #eef2f7;
      --shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 12px rgba(15, 23, 42, 0.03);
      --nav-bg: rgba(243, 245, 249, 0.90);
    }}
    [data-theme="dark"] {{
      --bg: #080d19;
      --card: #111827;
      --border: #1e293b;
      --fg: #f1f5f9;
      --muted: #94a3b8;
      --primary: #3b82f6;
      --primary-fg: #ffffff;
      --ok: #10b981;
      --warn: #f59e0b;
      --err: #ef4444;
      --soft: #1a2436;
      --shadow: 0 2px 10px rgba(0, 0, 0, 0.32);
      --nav-bg: rgba(8, 13, 25, 0.90);
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--fg);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Hiragino Sans GB", sans-serif;
      font-size: 13.5px;
      line-height: 1.55;
      font-variant-numeric: tabular-nums;
      -webkit-font-smoothing: antialiased;
    }}
    .container {{ max-width: 1360px; margin: 0 auto; padding: 18px 22px 68px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; padding-bottom: 14px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
    }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 5px; }}
    .badge {{
      font-size: 11.5px; padding: 2px 8px; border-radius: 6px;
      background: var(--soft); color: var(--muted); border: 1px solid var(--border);
    }}
    .badge.primary {{ background: var(--primary); color: var(--primary-fg); border-color: transparent; font-weight: 600; }}
    .badge.ok {{ color: var(--ok); }}
    h1 {{ margin: 0; font-size: 21px; letter-spacing: -0.02em; font-weight: 700; }}
    h2 {{ margin: 0 0 10px; font-size: 15px; letter-spacing: -0.01em; font-weight: 650; }}
    .sub {{ color: var(--muted); font-size: 12.2px; margin-top: 3px; }}
    .btn {{
      padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--card); color: var(--fg); cursor: pointer; font-size: 12.5px;
      transition: all 0.15s ease;
    }}
    .btn:hover {{ border-color: var(--primary); color: var(--primary); }}
    .btn.active {{ background: var(--primary); color: var(--primary-fg); border-color: var(--primary); font-weight: 600; }}
    .btn.active:hover {{ color: var(--primary-fg); }}
    .search-input {{
      padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--bg); color: var(--fg); font-size: 12.5px; min-width: 200px; outline: none;
    }}
    .search-input:focus {{ border-color: var(--primary); box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14); }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(225px, 1fr)); gap: 12px; margin-bottom: 14px; }}
    .ticker-strip {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 10px; margin-bottom: 12px; }}
    .ticker-tile {{ padding: 11px 14px !important; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; align-items: start; }}
    .grid-2 > .card {{ margin-bottom: 16px; }}
    .card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 18px 20px; margin-bottom: 16px;
      box-shadow: var(--shadow); transition: border-color 0.15s ease;
    }}
    .kpi-card:hover {{ border-color: var(--primary); }}
    .kpi-val {{ font-size: 22px; font-weight: 700; font-family: ui-monospace, SFMono-Regular, monospace; margin: 3px 0; letter-spacing: -0.02em; }}
    .tabs {{
      position: sticky; top: 0; z-index: 50;
      display: flex; flex-wrap: wrap; gap: 6px;
      padding: 10px 0; margin: 0 0 14px;
      background: var(--nav-bg); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
      border-bottom: 1px solid var(--border);
    }}
    .tabs .btn {{ padding: 7px 13px; border-radius: 9px; font-weight: 500; }}
    .sub-tabs-wrap {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 14px; }}
    .sub-tabs {{
      display: inline-flex; flex-wrap: wrap; gap: 4px;
      padding: 4px; border-radius: 11px;
      background: var(--soft); border: 1px solid var(--border);
    }}
    .sub-tab-btn {{
      padding: 6px 13px; border-radius: 8px; border: none;
      background: transparent; color: var(--muted); cursor: pointer;
      font-size: 12.5px; font-weight: 500; transition: all 0.15s ease;
    }}
    .sub-tab-btn:hover {{ color: var(--fg); }}
    .sub-tab-btn.active {{
      background: var(--card); color: var(--primary); font-weight: 650;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.10);
    }}
    .sub-group {{ display: block; }}
    .sub-group.hidden-group {{ display: none; }}
    .panel {{ display: none; animation: fadeIn 0.18s ease; }}
    .panel.active {{ display: block; }}
    @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: translateY(0); }} }}
    .table-wrap {{ overflow-x: auto; max-height: 560px; border-radius: 8px; }}
    .table-wrap::-webkit-scrollbar {{ width: 6px; height: 6px; }}
    .table-wrap::-webkit-scrollbar-thumb {{ background: rgba(148,163,184,0.35); border-radius: 4px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ padding: 9px 11px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }}
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    th {{ position: sticky; top: 0; z-index: 2; background: var(--soft); color: var(--muted); font-weight: 600; font-size: 12px; }}
    th.sortable {{ cursor: pointer; user-select: none; }}
    th.sortable:hover {{ color: var(--primary); }}
    tbody tr:hover td {{ background: rgba(37, 99, 235, 0.045); }}
    tr.highlight-row td {{ background: rgba(37, 99, 235, 0.08); }}
    .breadth-bar {{ display: flex; height: 8px; border-radius: 5px; overflow: hidden; background: var(--soft); margin-top: 6px; }}
    .brief-card {{ cursor: pointer; transition: transform 0.12s ease, border-color 0.15s ease; }}
    .brief-card:hover {{ transform: translateY(-1px); border-color: var(--primary); }}
    #back-to-top {{
      position: fixed; right: 22px; bottom: 22px; z-index: 60;
      width: 40px; height: 40px; border-radius: 50%;
      border: 1px solid var(--border); background: var(--card); color: var(--fg);
      box-shadow: 0 4px 14px rgba(0,0,0,0.14); cursor: pointer; font-size: 16px;
      display: none; align-items: center; justify-content: center;
    }}
    #back-to-top:hover {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
    @media (max-width: 980px) {{
      .grid-2 {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 720px) {{
      .container {{ padding: 14px 12px 52px; }}
      .div-bar-row {{ grid-template-columns: 120px 1fr 54px; gap: 6px; }}
      .search-input {{ min-width: 140px; width: 100%; }}
    }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, monospace; }}
    .pos {{ color: var(--ok); }}
    .neg {{ color: var(--err); }}
    .warn {{ color: var(--warn); }}
    .pill {{ display: inline-block; padding: 2px 7px; border-radius: 5px; font-size: 11.5px; font-weight: 600; }}
    .pill.bull {{ background: rgba(5,150,105,0.14); color: var(--ok); }}
    .pill.bear {{ background: rgba(220,38,38,0.14); color: var(--err); }}
    .pill.neutral {{ background: var(--soft); color: var(--muted); }}
    .bar-stack {{ display: flex; height: 22px; border-radius: 6px; overflow: hidden; border: 1px solid var(--border); margin: 12px 0; }}
    .alloc-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-bottom: 14px; }}
    .alloc-item {{ padding: 10px 12px; border-radius: 8px; background: var(--soft); border: 1px solid var(--border); }}
    .alert-list {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 6px; }}
    .alert-list li {{ padding: 7px 10px; border-radius: 6px; background: var(--soft); font-size: 12.5px; }}
    .div-bar-row {{ display: grid; grid-template-columns: 185px 1fr 64px; align-items: center; gap: 10px; padding: 8px 0; border-bottom: 1px solid var(--border); }}
    .div-bar-track {{ position: relative; height: 18px; background: var(--soft); border-radius: 9px; overflow: hidden; }}
    .div-bar-zero {{ position: absolute; left: 50%; top: 0; bottom: 0; width: 1.5px; background: var(--muted); opacity: 0.55; }}
    .div-bar-fill {{ position: absolute; top: 2px; bottom: 2px; border-radius: 7px; }}
    .regime-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 12px; margin-bottom: 14px; }}
    .regime-card {{ padding: 14px 16px; border-radius: 10px; background: var(--soft); border: 1px solid var(--border); transition: border-color 0.2s; }}
    .regime-card.active-now {{ border: 2px solid var(--primary); background: rgba(37, 99, 235, 0.06); }}
    .win-track {{ position: relative; height: 10px; background: rgba(148,163,184,0.22); border-radius: 6px; overflow: hidden; margin: 6px 0 10px; }}
    .win-fill {{ height: 100%; border-radius: 6px; }}
    .win-midline {{ position: absolute; left: 50%; top: 0; bottom: 0; width: 1.5px; background: var(--fg); opacity: 0.35; }}
    .range-track {{ position: relative; height: 18px; background: rgba(148,163,184,0.16); border-radius: 9px; margin: 6px 0 4px; }}
    .range-zero {{ position: absolute; top: 0; bottom: 0; width: 1.5px; background: var(--muted); opacity: 0.6; }}
    .range-span {{ position: absolute; top: 5px; height: 8px; border-radius: 4px; background: rgba(37, 99, 235, 0.35); }}
    .range-dot {{ position: absolute; top: 3px; width: 12px; height: 12px; border-radius: 50%; transform: translateX(-50%); border: 2px solid var(--card); }}
    a {{ color: var(--primary); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <div class="badges">
          <span class="badge primary">Quant MVP Report Portal</span>
          <span class="badge ok">Base Currency: {html.escape(settings.base_currency)}</span>
          <span class="badge">Latest Bar: {latest_bar_date}</span>
          <span class="badge">Generated: {generated_ts}</span>
        </div>
        <h1>跨市场量化报告中心（美股 / 港股 / A 股）</h1>
        <div class="sub">严格因果回测（T 收盘 UTC 截断 → T+1 开盘成交）· 港美每日行情监控 · 持仓信号 · 驱动因子实证</div>
      </div>
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
        <span class="badge" title="非输入状态下按数字键 1–6 秒切页签">⌨️ 1–6 切页</span>
        <button id="theme-btn" class="btn">🌙 切换暗色主题</button>
      </div>
    </header>

    <section class="ticker-strip">
      {''.join(top_cards_html)}
    </section>

    <nav class="tabs">
      <button class="btn active" data-tab="watch">1. 每日涨跌幅与近1-2年趋势</button>
      <button class="btn" data-tab="macro">2. 🏛️ 宏观、财报指引与 SEC 披露</button>
      <button class="btn" data-tab="overview">3. 策略回测与净值</button>
      <button class="btn" data-tab="signals">4. 持仓、做空比例与多空/机构追踪</button>
      <button class="btn" data-tab="factors">5. 驱动因子与历史胜率</button>
      <button class="btn" data-tab="archives">6. ⚙️ 系统体检与归档</button>
    </nav>

    <!-- Tab 1 (Default Landing): Daily Movers & Recent 1-2Y US/HK Trend -->
    <section id="tab-watch" class="panel active">
      <div id="daily-briefing" class="kpi-grid"></div>
      <div id="fomc-banner" class="card" style="padding:12px 16px"></div>
      <div class="card">
        <h2>美股 &amp; 港股核心指数近 1–2 年趋势对比（相对 2 年起点累计涨跌幅 %）</h2>
        {trend_plot_html}
      </div>
      <div id="macro-cards" class="kpi-grid"></div>
      <div class="card" id="us-hk-gain-watch">
        <h2>🚀 美股 &amp; 港股单日涨幅重点检测（板块 + 个股）</h2>
        <div class="sub" style="margin-bottom:10px">指数 ≥ +{settings.watch_alerts.index_gain_alert_pct * 100:.1f}% · 美股板块/个股 ≥ +{settings.watch_alerts.us_gain_alert_pct * 100:.1f}% · 港股板块/个股 ≥ +{settings.watch_alerts.hk_gain_alert_pct * 100:.1f}% 自动高亮提醒</div>
        <div class="grid-2" style="margin-bottom:12px">
          <div class="alloc-item" style="margin:0">
            <div style="font-weight:600;font-size:12.5px;margin-bottom:6px" class="pos">🔥 单日涨幅触发预警</div>
            <ul id="gain-alert-list" class="alert-list"></ul>
          </div>
          <div class="alloc-item" style="margin:0">
            <div style="font-weight:600;font-size:12.5px;margin-bottom:6px" class="warn">⚡ 其他异动预警（大跌 / 放量 / 均线 / 宏观）</div>
            <ul id="alert-list" class="alert-list"></ul>
          </div>
        </div>
        <div id="sector-heatmap" class="grid-2" style="margin-bottom:14px"></div>
        <div id="daily-movers" class="alloc-grid" style="margin-bottom:0"></div>
      </div>
      <div class="card">
        <div class="controls">
          <h2 style="margin:0">美股 &amp; 港股每日涨跌幅与趋势监控表</h2>
          <div style="display:flex; gap:6px; flex-wrap:wrap; align-items:center">
            <input id="watch-search" class="search-input" type="search" placeholder="🔍 搜索代码 / 名称 / 板块..." />
            <button class="btn active" data-mkt="ALL">全部</button>
            <button class="btn" data-mkt="US">美股 US</button>
            <button class="btn" data-mkt="HK">港股 HK</button>
            <button class="btn" data-cat="ALL">全部类型</button>
            <button class="btn" data-cat="sector_etf">仅板块</button>
            <button class="btn" data-cat="leader">仅个股</button>
            <button class="btn" id="sort-gain-btn">按今日涨幅排序</button>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Symbol</th><th>名称</th><th>板块</th><th>市场</th><th>最新日期</th><th>收盘价</th>
                <th class="sortable" data-sort="ret_1d">今日涨跌 ⇅</th>
                <th class="sortable" data-sort="ret_5d">5日 ⇅</th>
                <th class="sortable" data-sort="ret_20d">20日 ⇅</th>
                <th class="sortable" data-sort="ret_60d">60日 ⇅</th>
                <th class="sortable" data-sort="pos_52w">52W位置 ⇅</th>
                <th>趋势</th>
              </tr>
            </thead>
            <tbody id="watch-tbody" class="mono"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- Tab 2: Federal Reserve FOMC, US Macro, Risk Radar, Earnings Guidance & SEC Hub -->
    <section id="tab-macro" class="panel">
      <div class="sub-tabs-wrap">
        <div class="sub-tabs" data-subnav="macro">
          <button class="sub-tab-btn active" data-sub="radar">🎯 风险雷达 &amp; 倒计时</button>
          <button class="sub-tab-btn" data-sub="earnings">📊 财报季 &amp; 业绩指引</button>
          <button class="sub-tab-btn" data-sub="sec">📜 SEC 官方披露</button>
          <button class="sub-tab-btn" data-sub="fed">🏛️ 美联储利率与通胀</button>
          <button class="sub-tab-btn" data-sub="ALL">📋 全部展开</button>
        </div>
        <span class="sub" style="margin:0">按模块聚焦查看，告别长页滚动</span>
      </div>

      <div class="sub-group" data-parent="macro" data-group="radar">
      <div class="card" id="events-countdown-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">⏰ 重大事件发布倒计时 &amp; 高波动共振周监控中心</h2>
            <div class="sub">整合四大财报季、FOMC 议息/静默期、非农/CPI/核心PCE、中国两会与政治局会议、日本央行 BOJ、四巫日、AI 科技大会、13F 截止日与 OPEC+</div>
          </div>
          <div id="window-state-pill"></div>
        </div>
        <div id="window-state-note" class="sub" style="margin-bottom:12px"></div>
        <div id="events-kpi-cards" class="kpi-grid" style="margin-bottom:14px"></div>
        <div id="high-vol-weeks-box" style="margin-bottom:14px"></div>
        <div style="font-weight:600;font-size:13px;margin-bottom:8px">🗓️ 最近 12 项即将到来的重磅节点倒计时（宏观数据 + 央行 + 政策 + 财报 + 科技大会）</div>
        <ul id="upcoming-events-list" class="alert-list"></ul>
      </div>

      <div class="card" id="global-events-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">🌍 2027 全球 7 大类重磅事件倒计时全历（可按类别筛选）</h2>
            <div class="sub">覆盖美国宏观数据 (NFP/CPI/PCE/纪要)、中国与港股政策/港股通休市、BOJ 与央行年会、四巫日与恒指/MSCI 调仓、CES/GTC 科技大会、13F 披露日与 OPEC+</div>
          </div>
          <div id="global-event-filters" style="display:flex; gap:6px; flex-wrap:wrap">
            <button class="btn active" data-gecat="ALL">全部</button>
            <button class="btn" data-gecat="HIGH_ONLY">🔴 仅一级高优</button>
            <button class="btn" data-gecat="us_macro_release">📊 美国宏观</button>
            <button class="btn" data-gecat="cn_hk_policy">🇨🇳 中国港股政策</button>
            <button class="btn" data-gecat="global_cb">🇯🇵 BOJ 与央行</button>
            <button class="btn" data-gecat="market_structure">⚡ 四巫日与指数</button>
            <button class="btn" data-gecat="tech_ai_event">🚀 AI 科技大会</button>
            <button class="btn" data-gecat="sec_13f_deadline">🏛️ 13F 披露日</button>
            <button class="btn" data-gecat="opec_energy">🛢️ OPEC+ 能源</button>
          </div>
        </div>
        <div class="table-wrap" style="max-height:430px">
          <table>
            <thead>
              <tr><th>倒计时</th><th>日期 / 周期</th><th>事件类别</th><th>影响市场</th><th>级别</th><th>重磅事件</th><th>盯盘与冲击要点</th></tr>
            </thead>
            <tbody id="global-events-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="card" id="risk-radar-2027-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">⚠️ 2027 三大核心风险雷达（通胀超预期反弹 · AI 资本开支减速 · 政策与地缘扰动）</h2>
            <div class="sub">每日自动跟踪油价/服务业通胀、五大云大厂季度 AI CapEx 与芯片/存储链、关税/芯片出口管制及美国第 120 届国会财政与医保博弈</div>
          </div>
          <div id="radar-overall-badge"></div>
        </div>
        <div id="radar-pillars-grid" class="regime-grid" style="grid-template-columns:repeat(auto-fit,minmax(350px,1fr))"></div>
        <div style="margin-top:14px">
          <div style="font-weight:600;font-size:13px;margin-bottom:8px" id="radar-capex-title">🖥️ 五大云厂商季度 AI 资本开支 (CapEx) 扩张/减速追踪</div>
          <div class="table-wrap" style="margin-bottom:12px">
            <table>
              <thead>
                <tr><th>云厂商</th><th>最近财季</th><th>最新单季 CapEx</th><th>上季 CapEx</th><th>环比 QoQ</th><th>同比 YoY</th><th>CapEx / 营收</th><th>扩张状态</th></tr>
              </thead>
              <tbody id="radar-capex-tbody" class="mono"></tbody>
            </table>
          </div>
          <div id="radar-chip-chain" style="margin-bottom:14px"></div>
          <div style="font-weight:600;font-size:13px;margin-bottom:8px">📅 2027 重点政策、国会换届与风险检验日程倒计时</div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr><th>倒计时</th><th>日期</th><th>关联风险主线</th><th>关键节点</th><th>关注要点</th></tr>
              </thead>
              <tbody id="radar-milestones-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>
      </div>

      <div class="sub-group hidden-group" data-parent="macro" data-group="earnings">
      <div class="card" id="earnings-seasons-section">
        <h2>📅 全年四大财报季与业绩空窗期排期（Q4 / Q1 / Q2 / Q3 滚动日历）</h2>
        <div class="sub" style="margin-bottom:10px">高亮标出当前所处阶段（🔥 财报季高峰期 vs 📭 财报空窗期），清晰追踪下一个打破空窗期的业绩节点</div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>状态</th><th>类型</th><th>阶段名称</th><th>起止日期</th><th>持续天数</th><th>倒计时</th><th>说明</th></tr>
            </thead>
            <tbody id="seasons-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="card" id="earnings-calendar-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">🔥 重点股票财报日历与发布倒计时（24 只美股 / 港股核心龙头）</h2>
            <div class="sub">覆盖美股财报风向标 (JPM / TSM)、科技七巨头、AI 半导体与港股/中概核心龙头，按发布倒计时升序排列</div>
          </div>
          <div id="earnings-filter-btns" style="display:flex; gap:6px; flex-wrap:wrap">
            <button class="btn active" data-eflt="ALL">全部</button>
            <button class="btn" data-eflt="US">美股 US</button>
            <button class="btn" data-eflt="HK">港股 HK</button>
            <button class="btn" data-eflt="SOON30">⏰ 30天内发布</button>
            <button class="btn" data-eflt="P1">🔥 核心必看</button>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>发布倒计时</th><th>下次财报日</th><th>所属财报季</th><th>代码</th><th>名称</th>
                <th>市场 / 板块</th><th>预期 EPS</th><th>上期超预期</th><th>上期发布日</th><th>近5日</th><th>近20日</th>
              </tr>
            </thead>
            <tbody id="earnings-tbody" class="mono"></tbody>
          </table>
        </div>
      </div>

      <div class="card" id="guidance-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">📢 下季度 &amp; 全年业绩指引（Guidance）+ 管理层对需求与毛利率表态</h2>
            <div class="sub">整合下季 (`0q`) 与全年 (`0y`) 营收/EPS 指引预期、近 30 日机构上/下修动能、最新毛利率，以及 SEC 8-K 业绩公告中管理层对需求与毛利率的原文表态</div>
          </div>
          <div id="guidance-filter-btns" style="display:flex; gap:6px; flex-wrap:wrap">
            <button class="btn active" data-gflt="ALL">全部</button>
            <button class="btn" data-gflt="BEAT_RAISE">🚀 强上修</button>
            <button class="btn" data-gflt="DOWN">📉 下修承压</button>
            <button class="btn" data-gflt="QUOTES">📄 含官方公告原文</button>
            <button class="btn" data-gflt="US">美股 US</button>
            <button class="btn" data-gflt="HK">港股 HK</button>
          </div>
        </div>
        <div id="guidance-kpis" class="kpi-grid" style="margin-bottom:12px"></div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>代码 / 名称</th><th>指引动能</th><th>下季营收预期 (同比)</th><th>全年营收预期 (同比)</th>
                <th>30日上修 / 下修</th><th>最新毛利率 / 营业利润率</th><th>管理层对业绩指引、需求与毛利率表态（含 SEC 8-K 原文）</th>
              </tr>
            </thead>
            <tbody id="guidance-tbody"></tbody>
          </table>
        </div>
      </div>
      </div>

      <div class="sub-group hidden-group" data-parent="macro" data-group="sec">
      <div class="card" id="sec-disclosures-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">📜 SEC 官方披露监控中心（8-K 重大突发 · Form 4 高管买卖 · 10-K/10-Q 年季报 · 联动 13F）</h2>
            <div class="sub">直连美国 SEC EDGAR 官方申报接口：自动分类 8-K 增发/拆股/并购/高管离职，解析 Form 4 高管公开市场增减持，并提供官方原文一键直达</div>
          </div>
          <div id="sec-view-btns" style="display:flex; gap:6px; flex-wrap:wrap">
            <button class="btn active" data-sview="8K">🚨 8-K 重大突发</button>
            <button class="btn" data-sview="FORM4">👤 Form 4 高管买卖</button>
            <button class="btn" data-sview="PERIODIC">📘 10-K / 10-Q 年季报</button>
            <button class="btn" id="jump-13f-btn">🏛️ 13F 顶级机构持仓变动 →</button>
          </div>
        </div>
        <div id="sec-kpis" class="kpi-grid" style="margin-bottom:12px"></div>
        <ul id="sec-alert-list" class="alert-list" style="margin-bottom:14px"></ul>

        <div id="sec-panel-8K">
          <div class="controls">
            <div class="sub" style="margin:0">筛选 8-K / 6-K 事项类别：</div>
            <div id="sec-8k-filters" style="display:flex; gap:6px; flex-wrap:wrap">
              <button class="btn active" data-kflt="ALL">全部 8-K</button>
              <button class="btn" data-kflt="HIGH">🔴 仅高优突发 (高管/融资/并购/重组)</button>
              <button class="btn" data-kflt="2.02">📊 仅业绩指引 (Item 2.02)</button>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr><th>披露日</th><th>级别</th><th>代码</th><th>公司</th><th>表单 / Item</th><th>事项分类</th><th>内容摘要</th><th>官方原文</th></tr>
              </thead>
              <tbody id="sec-8k-tbody"></tbody>
            </table>
          </div>
        </div>

        <div id="sec-panel-FORM4" style="display:none">
          <div class="controls">
            <div class="sub" style="margin:0">仅统计公开市场真实买卖（已剔除常规股权激励行权噪音）：</div>
            <div id="sec-f4-filters" style="display:flex; gap:6px; flex-wrap:wrap">
              <button class="btn active" data-f4flt="ALL">全部买卖</button>
              <button class="btn" data-f4flt="BUY">🟢 仅高管增持 (P)</button>
              <button class="btn" data-f4flt="SELL">🔴 仅高管减持 (S)</button>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr><th>交易日</th><th>方向</th><th>代码</th><th>高管姓名</th><th>职位</th><th>股数</th><th>均价 ($)</th><th>交易额 ($M)</th><th>原文</th></tr>
              </thead>
              <tbody id="sec-f4-tbody" class="mono"></tbody>
            </table>
          </div>
        </div>

        <div id="sec-panel-PERIODIC" style="display:none">
          <div class="table-wrap">
            <table>
              <thead>
                <tr><th>披露日</th><th>报告期</th><th>表单</th><th>代码</th><th>公司</th><th>类型</th><th>SEC 官方年报/季报原文</th></tr>
              </thead>
              <tbody id="sec-periodic-tbody" class="mono"></tbody>
            </table>
          </div>
        </div>
      </div>
      </div>

      <div class="sub-group hidden-group" data-parent="macro" data-group="fed">
      <div class="card">
        <h2>🏛️ 未来美联储 FOMC 议息会议与静默期排期（官方 2026–2027）</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>会议周期</th><th>决议日 (美东 14:00)</th><th>决议倒计时</th><th>静默期 (Blackout)</th><th>当前状态</th><th>是否含点阵图 SEP</th><th>备注</th></tr>
            </thead>
            <tbody id="fomc-tbody" class="mono"></tbody>
          </table>
        </div>
      </div>

      <div id="macro-detail-cards" class="kpi-grid"></div>
      <div class="card">
        <h2>🏛️ 宏观重点警报（FOMC / 通胀 / 就业 / 利率 / 美元 / VIX）</h2>
        <ul id="macro-alert-list" class="alert-list"></ul>
      </div>
      <div class="card">
        <h2>10 年期美债收益率 · 美元指数 (DXY) · VIX 恐慌指数近 2 年走势</h2>
        {rates_vix_plot_html}
      </div>
      <div class="card">
        <h2>美国通胀同比（CPI / 核心 CPI / 核心 PCE）与就业 / 联邦基金利率走势</h2>
        {inf_labor_plot_html}
      </div>
      </div>
    </section>

    <!-- Tab 3: Institutional Backtest & NAV Studio -->
    <section id="tab-overview" class="panel">
      <div class="sub-tabs-wrap">
        <div class="sub-tabs" data-subnav="overview">
          <button class="sub-tab-btn active" data-sub="core">📈 净值、前沿与核心体检</button>
          <button class="sub-tab-btn" data-sub="cal">📅 年度/月度热力与归因</button>
          <button class="sub-tab-btn" data-sub="risk">🛡️ 稳定性、回撤与流水</button>
          <button class="sub-tab-btn" data-sub="ALL">📋 全部展开</button>
        </div>
        <span class="sub" style="margin:0">上方一键切换主观察策略，联动全部分析视图</span>
      </div>

      <div class="card" id="bt-health-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">🏆 策略回测深度体检（点击一键切换主观察策略）</h2>
            <div class="sub">全样本严格因果模拟（T 收盘 UTC 截断 → T+1 开盘成交 · 含佣金/滑点与多币种汇率折算）</div>
          </div>
          <div id="bt-switcher" style="display:flex; gap:6px; flex-wrap:wrap"></div>
        </div>
        <div id="bt-kpi-cards" class="kpi-grid" style="margin-bottom:12px"></div>
        <div id="bt-macro-ab" class="alloc-grid" style="grid-template-columns:repeat(auto-fit,minmax(320px,1fr));margin-bottom:0"></div>
      </div>

      <div class="sub-group" data-parent="overview" data-group="core">
      <div class="card">
        <h2>📊 全策略绩效全景对比（含近1年收益、相对60/40超额 Alpha、月度胜率、最长修复天数与交易笔数）</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Strategy</th><th>CAGR</th><th>总回报</th><th>近1年</th><th>超额 60/40</th>
                <th>年化波动</th><th>Sharpe</th><th>Sortino</th><th>最大回撤</th><th>最长修复</th>
                <th>Calmar</th><th>月胜率</th><th>年换手</th><th>成本拖累</th><th>交易笔数</th>
              </tr>
            </thead>
            <tbody class="mono">{''.join(kpi_rows_html)}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>📈 策略净值曲线与水下回撤（默认聚焦近 2 年，可一键切换区间与对数坐标）</h2>
        {nav_plot_html}
      </div>

      <div class="card" id="bt-frontier-section">
        <h2>🎯 风险–收益前沿对比（左上角 = 高收益 + 低波动最优区，气泡越大夏普越高）</h2>
        {risk_return_plot_html}
      </div>
      </div>

      <div class="sub-group hidden-group" data-parent="overview" data-group="cal">
      <div class="card" id="bt-calendar-section">
        <h2>📅 逐年自然年收益横向对比（检验每轮牛熊年份稳定性，绿色正收益 / 红色负收益）</h2>
        <div class="table-wrap" style="margin-bottom:16px">
          <table id="bt-yearly-table" class="mono"></table>
        </div>
        <div style="font-weight:600;font-size:13px;margin-bottom:8px" id="bt-monthly-title">🗓️ 选中策略月度收益热力日历</div>
        <div class="table-wrap">
          <table id="bt-monthly-heatmap" class="mono"></table>
        </div>
      </div>

      <div class="card" id="bt-attribution-section">
        <h2 id="bt-attrib-title">🌍 跨市场收益归因（US / CN / HK / CASH + 汇率 FX 贡献）</h2>
        <div class="sub" style="margin-bottom:10px">拆解策略总收益到底来自美股、A股、港股、现金替代还是多币种汇率变动</div>
        <div id="bt-attribution-bars"></div>
      </div>
      <div class="card">
        <h2>动态市场仓位分布（{html.escape(results[0].strategy_name)}）</h2>
        {exp_plot_html}
      </div>
      </div>

      <div class="sub-group hidden-group" data-parent="overview" data-group="risk">
      <div class="card">
        <h2>📉 滚动 1 年收益与滚动夏普稳定性检验（防范单一牛市年份幸存者偏差）</h2>
        {rolling_bt_plot_html}
      </div>

      <div class="card" id="bt-drawdown-section">
        <h2 id="bt-dd-title">🛡️ 历史前 5 大深度回撤期拆解（对比同期 60/40 基准抗跌表现）</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>排名</th><th>峰值日期</th><th>谷底日期</th><th>创回新高日</th>
                <th>最大回撤深度</th><th>下跌天数</th><th>总水下天数</th><th>同期 60/40 涨跌</th>
              </tr>
            </thead>
            <tbody id="bt-dd-tbody" class="mono"></tbody>
          </table>
        </div>
      </div>

      <div class="card" id="bt-trades-section">
        <h2 id="bt-trades-title">🧾 近期 15 笔因果模拟调仓流水（T 收盘决策 → T+1 开盘执行）</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>决策日</th><th>执行日 (T+1)</th><th>方向</th><th>代码</th><th>市场</th>
                <th>成交金额 ({html.escape(settings.base_currency)})</th><th>交易成本</th><th>执行后目标权重</th>
              </tr>
            </thead>
            <tbody id="bt-trades-tbody" class="mono"></tbody>
          </table>
        </div>
      </div>
      </div>
    </section>

    <!-- Tab 4: Holdings, Rebalance Signals, Short Interest, 13F Superinvestors & Popular ETF Holdings -->
    <section id="tab-signals" class="panel">
      <div class="sub-tabs-wrap">
        <div class="sub-tabs" data-subnav="signals">
          <button class="sub-tab-btn active" data-sub="mine">🧭 我的持仓与调仓信号</button>
          <button class="sub-tab-btn" data-sub="short">🐂🐻 做空比例与多空情绪</button>
          <button class="sub-tab-btn" data-sub="funds">🏛️ 10 大顶级基金 13F</button>
          <button class="sub-tab-btn" data-sub="etfs">📦 10 只热门 ETF 重仓</button>
          <button class="sub-tab-btn" data-sub="ALL">📋 全部展开</button>
        </div>
        <span class="sub" style="margin:0">一键切换自有调仓、做空情绪、大空头/顶级机构与热门 ETF</span>
      </div>

      <div class="sub-group" data-parent="signals" data-group="mine">
      <div class="card">
        <div class="controls">
          <div>
            <h2 style="margin:0">📊 我的量化持仓与调仓指令单（深度归因版）</h2>
            <div class="sub">对比 `data/state/portfolio_state.json` 当前持仓 · 展示策略原权重 vs 宏观风控调整、动量/波动归因、预估股数与调仓原因</div>
          </div>
          <div id="sig-switcher" style="display:flex; gap:6px; flex-wrap:wrap"></div>
        </div>
        <div id="signal-kpis" class="kpi-grid" style="margin-bottom:12px"></div>
        <div id="alloc-bar" class="bar-stack"></div>
        <div id="alloc-cards" class="alloc-grid"></div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Action</th><th>Symbol</th><th>名称</th><th>市场</th>
                <th>当前权重</th><th>策略原权重</th><th>宏观后目标</th><th>变动 Δ</th>
                <th>预计金额</th><th>预估股数</th><th>20日 / 60日动量</th><th>60日波动</th><th>最新收盘</th><th>调仓依据</th>
              </tr>
            </thead>
            <tbody id="signal-tbody" class="mono"></tbody>
          </table>
        </div>
        <div style="margin-top:16px">
          <div style="font-weight:600;font-size:13px;margin-bottom:8px">🔀 多策略目标权重横向对比（快速识别模型共识与分歧）</div>
          <div class="table-wrap">
            <table id="strategy-matrix-table" class="mono"></table>
          </div>
        </div>
      </div>
      </div>

      <div class="sub-group hidden-group" data-parent="signals" data-group="short">
      <div class="card" id="bull-bear-short-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">🐂🐻 大空头与多头动向 · 个股做空比例 &amp; 看多/看空比例变化</h2>
            <div class="sub">整合 FINRA 流通股做空比例 (Short % of Float) 与单月增减、实时期权 Put/Call 多空持仓比、近 4 个月华尔街看多/看空占比变化及 13F 大空头 PUT/CALL 期权押注</div>
          </div>
          <input id="sentiment-search" class="search-input" type="search" placeholder="🔍 搜索个股 (如 NVDA / TSLA / MSTR)..." />
        </div>
        <div id="sentiment-kpis" class="kpi-grid" style="margin-bottom:12px"></div>
        <div id="sentiment-spotlights" class="alloc-grid" style="grid-template-columns:repeat(auto-fit,minmax(300px,1fr));margin-bottom:14px"></div>
        <div class="controls">
          <div style="font-weight:600;font-size:13px">📊 个股做空比例与看多/看空比例变化全景表</div>
          <div id="sentiment-filter-btns" style="display:flex; gap:6px; flex-wrap:wrap">
            <button class="btn active" data-smode="ALL">全部</button>
            <button class="btn" data-smode="HIGH_SHORT">🔥 高做空 (≥4%)</button>
            <button class="btn" data-smode="SURGE">🚨 本月加空 (≥+10%)</button>
            <button class="btn" data-smode="BEAR_OPT">⚠️ 期权偏空 (P/C≥0.8)</button>
            <button class="btn" data-smode="BEAR_SHIFT">📉 看空比例上升</button>
            <button class="btn" data-smode="US">美股 US</button>
            <button class="btn" data-smode="HK">港股 HK</button>
          </div>
        </div>
        <div class="table-wrap" style="margin-bottom:14px">
          <table>
            <thead>
              <tr>
                <th>代码 / 名称</th><th>综合状态</th><th>流通股做空比例</th><th>回补天数 (DTC)</th><th>较上月做空变动</th>
                <th>期权多空比 (Call% vs Put% · P/C)</th><th>机构多空占比 (多/中/空)</th><th>看多/看空变化 (1M / 3M)</th><th>13F 机构多空</th>
              </tr>
            </thead>
            <tbody id="sentiment-tbody"></tbody>
          </table>
        </div>
        <div style="font-weight:600;font-size:13px;margin-bottom:8px">🏛️ 大空头 &amp; 对冲基金 13F 期权多空押注榜（PUT 看空 vs CALL 看多）</div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>基金名称</th><th>方向</th><th>动作</th><th>代码</th><th>公司名称</th><th>报告期</th><th>期权名义市值 ($M)</th><th>占组合权重</th></tr>
            </thead>
            <tbody id="option-bets-tbody" class="mono"></tbody>
          </table>
        </div>
      </div>
      </div>

      <div class="sub-group hidden-group" data-parent="signals" data-group="funds">
      <div class="card" id="inst-13f-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">🏛️ 顶级机构基金 13F 持仓与季度重大变动（SEC EDGAR 官方直连）</h2>
            <div class="sub">覆盖巴菲特、桥水、木头姐 ARK、高瓴 HHLR、李录、大卫·泰珀、科图、德鲁肯米勒 8 大机构 · 自动对比连续两期 13F-HR 标记新建/加仓/减仓/清仓</div>
          </div>
          <input id="fund-xray-search" class="search-input" type="search" placeholder="🔍 穿透查个股 (如 NVDA / PDD / BABA)..." />
        </div>
        <div id="fund-xray-result" style="display:none;margin-bottom:14px"></div>
        <div id="consensus-grid" class="alloc-grid" style="grid-template-columns:repeat(auto-fit,minmax(320px,1fr));margin-bottom:14px"></div>
        <div style="font-weight:600;font-size:13px;margin-bottom:8px">📋 8 大顶级基金最新 13F 总览（点击任意基金切换下方详细变动表）</div>
        <div class="table-wrap" style="margin-bottom:14px">
          <table>
            <thead>
              <tr>
                <th>基金名称</th><th>风格</th><th>报告期 (对比上期)</th><th>13F 总市值 ($M)</th>
                <th>环比</th><th>持仓数 / Top10</th><th>新建 / 加仓 / 减仓 / 清仓</th><th>重点调仓摘要</th>
              </tr>
            </thead>
            <tbody id="fund-overview-tbody"></tbody>
          </table>
        </div>
        <div class="controls">
          <div id="fund-switcher" style="display:flex; gap:6px; flex-wrap:wrap"></div>
          <div id="fund-filter-btns" style="display:flex; gap:6px; flex-wrap:wrap">
            <button class="btn active" data-fmode="MOVES">🔥 仅看重大变动</button>
            <button class="btn" data-fmode="BUY">📈 仅新建/加仓</button>
            <button class="btn" data-fmode="SELL">📉 仅减仓/清仓</button>
            <button class="btn" data-fmode="ALL">全部重点持仓</button>
          </div>
        </div>
        <div id="fund-detail-meta" class="sub" style="margin-bottom:8px"></div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>动作</th><th>代码 / CUSIP</th><th>公司名称</th><th>期权</th>
                <th>最新权重</th><th>上期权重</th><th>权重变动 Δ</th><th>持股变动 %</th>
                <th>最新市值 ($M)</th><th>市值变动 ($M)</th>
              </tr>
            </thead>
            <tbody id="fund-detail-tbody" class="mono"></tbody>
          </table>
        </div>
      </div>
      </div>

      <div class="sub-group hidden-group" data-parent="signals" data-group="etfs">
      <div class="card" id="popular-etf-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">📦 热门 ETF 持仓结构与变动追踪（美股 + 中概 + 港股）</h2>
            <div class="sub">每日自动留存前十大重仓快照对比权重/排名变动，同时联动 20 日价格权重漂移、收益贡献与同季顶级基金 13F 动向</div>
          </div>
        </div>
        <div class="table-wrap" style="margin-bottom:14px">
          <table>
            <thead>
              <tr>
                <th>ETF</th><th>名称</th><th>类别</th><th>最新价</th>
                <th>今日</th><th>5日</th><th>20日</th><th>量比</th>
                <th>Top10 集中度</th><th>核心行业占比</th><th>持仓变动摘要</th>
              </tr>
            </thead>
            <tbody id="etf-overview-tbody" class="mono"></tbody>
          </table>
        </div>
        <div class="controls">
          <div id="etf-switcher" style="display:flex; gap:6px; flex-wrap:wrap"></div>
          <div id="etf-detail-meta" class="sub"></div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>排名 (变化)</th><th>状态</th><th>成分股</th><th>名称</th>
                <th>最新权重</th><th>快照变动 (bps)</th><th>20日价格漂移</th>
                <th>今日涨跌</th><th>20日涨跌</th><th>20日收益贡献</th><th>🏛️ 顶级基金 13F 动向</th>
              </tr>
            </thead>
            <tbody id="etf-detail-tbody" class="mono"></tbody>
          </table>
        </div>
      </div>
      </div>
    </section>

    <!-- Tab 5: Vivid Factors & Historical Win-Rate Studio -->
    <section id="tab-factors" class="panel">
      <div id="factor-live-verdict" class="kpi-grid"></div>
      <div class="sub-tabs-wrap">
        <div class="sub-tabs" data-subnav="factors">
          <button class="sub-tab-btn active" data-sub="winrate">🎯 历史胜率与情景卡片</button>
          <button class="sub-tab-btn" data-sub="drivers">🔥 驱动因子与滚动相关性</button>
          <button class="sub-tab-btn" data-sub="ALL">📋 全部展开</button>
        </div>
        <span class="sub" style="margin:0">默认聚焦实时触发的历史情景胜率，一键切换驱动因子矩阵</span>
      </div>

      <div class="sub-group hidden-group" data-parent="factors" data-group="drivers">
      <div class="card" id="factor-impact-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">🔥 驱动因子影响力双向对比图（绿色同向助推 vs 红色反向压制）</h2>
            <div class="sub">按相关性强度 |r| 从高到低自动排序，附白话原理解读，快速看懂每个市场当前到底被谁主导</div>
          </div>
          <div style="display:flex; gap:6px; flex-wrap:wrap">
            <div id="factor-target-btns" style="display:flex; gap:6px; flex-wrap:wrap"></div>
            <button class="btn active" data-cwin="all">全样本 (2016–2026)</button>
            <button class="btn" data-cwin="recent_3y">近 3 年</button>
            <button class="btn" data-cwin="recent_1y">近 1 年</button>
          </div>
        </div>
        <div id="factor-diverging-bars"></div>
      </div>

      <div class="card">
        <div class="controls">
          <div>
            <h2 style="margin:0">🌡️ 跨市场驱动因子相关性热力矩阵（周频 W-FRI · 消除时区错位）</h2>
            <div class="sub">绿色越深 = 强正相关（同涨同跌）｜ 红色越深 = 强负相关（跷跷板反向压制）</div>
          </div>
        </div>
        <div class="table-wrap">
          <table id="corr-table" class="mono"></table>
        </div>
      </div>

      <div class="card">
        <h2>📈 美股 (^NDX) &amp; 港股 (^HSI) 核心因子 52 周动态滚动相关性（近 4 年演变）</h2>
        <div class="sub" style="margin-bottom:8px">直观观察宏观主线如何切换（例如美债利率与强美元在不同阶段对股市的压制强弱演变）</div>
        {rolling_corr_plot_html}
      </div>
      </div>

      <div class="sub-group" data-parent="factors" data-group="winrate">
      <div class="card" id="winrate-studio-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">🎯 历史情景胜率与盈亏分布卡片墙（实时标出「⚡ 当前正触发」情景）</h2>
            <div class="sub">覆盖顺势多头、高美债/强美元宏观期、以及深度回撤抄底 8 大情景（仅作量化历史实证参考，不构成投资建议）</div>
          </div>
          <div style="display:flex; gap:6px; flex-wrap:wrap">
            <button class="btn" data-hor="20">未来 +20日 (约1月)</button>
            <button class="btn active" data-hor="60">未来 +60日 (约1季)</button>
            <button class="btn" data-hor="120">未来 +120日 (约半年)</button>
            <button class="btn active" data-rflt="ALL">全部情景</button>
            <button class="btn" data-rflt="ACTIVE">⚡ 仅看当前正触发</button>
            <button class="btn" data-rflt="DRAWDOWN">📉 仅深度回撤</button>
          </div>
        </div>
        <div id="cond-cards" class="regime-grid"></div>
      </div>

      <div class="card">
        <h2>📊 8 大历史情景 +60 日胜率 &amp; 收益分布横向对比（中位数 ± P25/P75 区间）</h2>
        {winrate_plot_html}
      </div>

      <div class="card">
        <h2>📋 完整历史条件胜率与分位数明细表</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>状态</th><th>指数</th><th>情景与触发条件</th><th>窗口</th><th>样本天数</th>
                <th>历史胜率</th><th>中位数收益</th><th>较差 P25</th><th>较好 P75</th><th>盈亏比</th>
              </tr>
            </thead>
            <tbody id="cond-tbody" class="mono"></tbody>
          </table>
        </div>
      </div>
      </div>
    </section>

    <!-- Tab 6: System Data Health, Export & Archives -->
    <section id="tab-archives" class="panel">
      <div class="card" id="data-health-section">
        <div class="controls">
          <div>
            <h2 style="margin:0">⚙️ 9 大数据管道实时健康体检</h2>
            <div class="sub">自动核验跨市场 ETF、美港监控池、FRED 宏观、SEC 13F/8-K/Form 4、热门 ETF、2027 风险雷达与做空多空情绪快照</div>
          </div>
          <button id="export-json-btn" class="btn">⬇️ 导出当前页面全量数据 (JSON)</button>
        </div>
        <div id="health-cards" class="kpi-grid" style="margin-bottom:0"></div>
      </div>

      <div class="card">
        <h2>⌨️ 常用命令行速查（本地 / 自动化同步）</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>用途</th><th>命令</th><th>说明</th></tr>
            </thead>
            <tbody>
              <tr><td><b>每日一键全量更新</b></td><td class="mono">uv run quant daily --open</td><td>增量同步全部 9 大数据管道并自动打开网页门户</td></tr>
              <tr><td><b>刷新 2027 三大风险雷达</b></td><td class="mono">uv run quant radar --sync --dry-run</td><td>拉取油价/服务业通胀/通胀预期与 5 大云厂季度 CapEx</td></tr>
              <tr><td><b>刷新 SEC 披露与业绩指引</b></td><td class="mono">uv run quant sec --sync --dry-run</td><td>拉取 10-K/10-Q/8-K/Form 4 及下季/全年指引与毛利率</td></tr>
              <tr><td><b>刷新做空比例与多空情绪</b></td><td class="mono">uv run quant sentiment --sync --dry-run</td><td>拉取 29 股做空比例、期权 P/C 比与 4M 多空评级变化</td></tr>
              <tr><td><b>刷新机构 13F 与热门 ETF</b></td><td class="mono">uv run quant holdings --sync --dry-run</td><td>拉取 10 大顶级多空基金 13F 与 10 只热门 ETF 重仓快照</td></tr>
              <tr><td><b>刷新四大财报季与倒计时</b></td><td class="mono">uv run quant earnings --sync --dry-run</td><td>同步 24 只美/港龙头财报日期、EPS 预期与空窗状态</td></tr>
              <tr><td><b>离线极速重构页面</b></td><td class="mono">uv run quant dashboard --no-sync --open</td><td>直接使用本地 DuckDB 缓存生成 HTML 仪表盘</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>📁 本地历史报告与执行审计归档（`reports/`）</h2>
        <div class="sub" style="margin-bottom:10px">本地运行时可直接点开历史回测、验证与执行审计文件；GitHub Pages 在线版仅发布轻量单页门户</div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>类型</th><th>名称</th><th>主文件</th><th>摘要 / 附件</th></tr>
            </thead>
            <tbody id="archive-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </div>
  <button id="back-to-top" title="返回顶部">↑</button>

  <script>
    const DATA = {payload_json};
    const PALETTE = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#0891b2", "#ef4444", "#64748b"];

    // Theme toggle + Plotly dark/light color sync
    const themeBtn = document.getElementById("theme-btn");
    function syncPlotlyTheme(t) {{
      if (typeof Plotly === "undefined") return;
      const fontColor = t === "dark" ? "#cbd5e1" : "#475569";
      const gridColor = t === "dark" ? "rgba(148,163,184,0.14)" : "rgba(148,163,184,0.20)";
      document.querySelectorAll(".plotly-graph-div").forEach(el => {{
        try {{
          Plotly.relayout(el, {{
            "font.color": fontColor,
            "xaxis.gridcolor": gridColor,
            "yaxis.gridcolor": gridColor,
            "xaxis2.gridcolor": gridColor,
            "yaxis2.gridcolor": gridColor,
            "xaxis3.gridcolor": gridColor,
            "yaxis3.gridcolor": gridColor,
          }});
        }} catch (_) {{}}
      }});
    }}
    function applyTheme(t) {{
      document.documentElement.setAttribute("data-theme", t);
      themeBtn.textContent = t === "dark" ? "☀️ 切换亮色主题" : "🌙 切换暗色主题";
      try {{ localStorage.setItem("quant_mvp_theme", t); }} catch (_) {{}}
      setTimeout(() => syncPlotlyTheme(t), 40);
    }}
    themeBtn.addEventListener("click", () => {{
      const curr = document.documentElement.getAttribute("data-theme") || "light";
      applyTheme(curr === "dark" ? "light" : "dark");
    }});
    try {{
      const saved = localStorage.getItem("quant_mvp_theme");
      if (saved === "dark" || saved === "light") applyTheme(saved);
    }} catch (_) {{}}

    // Sticky Tabs + Sub-Tabs + URL hash persistence (#tab or #tab/sub) + Keyboard 1-6 shortcuts
    function activateSubTab(tabId, subId, updateHash = true) {{
      const nav = document.querySelector(`.sub-tabs[data-subnav="${{tabId}}"]`);
      if (!nav) return;
      nav.querySelectorAll(".sub-tab-btn").forEach(b => b.classList.toggle("active", b.dataset.sub === subId));
      document.querySelectorAll(`.sub-group[data-parent="${{tabId}}"]`).forEach(g => {{
        const show = (subId === "ALL") || (g.dataset.group === subId);
        g.classList.toggle("hidden-group", !show);
      }});
      if (updateHash) {{
        try {{ history.replaceState(null, "", "#" + tabId + (subId ? "/" + subId : "")); }} catch (_) {{}}
      }}
      setTimeout(() => {{
        window.dispatchEvent(new Event("resize"));
        if (typeof Plotly !== "undefined") {{
          document.querySelectorAll(`#tab-${{tabId}} .plotly-graph-div`).forEach(el => {{
            if (el.offsetParent !== null) {{
              try {{ Plotly.Plots.resize(el); }} catch (_) {{}}
            }}
          }});
        }}
      }}, 30);
    }}

    function activateTab(tabId, scrollTop = false, subId = null) {{
      const btn = document.querySelector(`.tabs .btn[data-tab="${{tabId}}"]`);
      const panel = document.getElementById("tab-" + tabId);
      if (!btn || !panel) return;
      document.querySelectorAll(".tabs .btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      panel.classList.add("active");
      if (subId) {{
        activateSubTab(tabId, subId, false);
      }}
      const activeSubBtn = document.querySelector(`.sub-tabs[data-subnav="${{tabId}}"] .sub-tab-btn.active`);
      const curSub = activeSubBtn ? activeSubBtn.dataset.sub : "";
      try {{ history.replaceState(null, "", "#" + tabId + (curSub ? "/" + curSub : "")); }} catch (_) {{}}
      setTimeout(() => {{
        window.dispatchEvent(new Event("resize"));
        if (typeof Plotly !== "undefined") {{
          document.querySelectorAll(`#tab-${{tabId}} .plotly-graph-div`).forEach(el => {{
            if (el.offsetParent !== null) {{
              try {{ Plotly.Plots.resize(el); }} catch (_) {{}}
            }}
          }});
        }}
      }}, 30);
      if (scrollTop) window.scrollTo({{ top: 0, behavior: "smooth" }});
    }}

    document.querySelectorAll(".tabs .btn").forEach(btn => {{
      btn.addEventListener("click", () => activateTab(btn.dataset.tab, false));
    }});
    document.querySelectorAll(".sub-tabs").forEach(nav => {{
      const tabId = nav.dataset.subnav;
      nav.querySelectorAll(".sub-tab-btn").forEach(btn => {{
        btn.addEventListener("click", () => activateSubTab(tabId, btn.dataset.sub, true));
      }});
    }});

    // Keyboard shortcuts 1-6 to switch primary tabs effortlessly
    const TAB_ORDER = ["watch", "macro", "overview", "signals", "factors", "archives"];
    window.addEventListener("keydown", e => {{
      const tag = (e.target && e.target.tagName || "").toUpperCase();
      if (tag === "INPUT" || tag === "TEXTAREA" || e.metaKey || e.ctrlKey || e.altKey) return;
      const num = Number(e.key);
      if (num >= 1 && num <= 6) {{
        activateTab(TAB_ORDER[num - 1], true);
      }}
    }});

    const rawHash = (location.hash || "").replace("#", "");
    if (rawHash) {{
      const [hTab, hSub] = rawHash.split("/");
      if (hTab && document.getElementById("tab-" + hTab)) {{
        activateTab(hTab, false, hSub || null);
      }}
    }}

    // Floating back-to-top button
    const topBtn = document.getElementById("back-to-top");
    window.addEventListener("scroll", () => {{
      if (topBtn) topBtn.style.display = window.scrollY > 360 ? "flex" : "none";
    }});
    if (topBtn) topBtn.addEventListener("click", () => window.scrollTo({{ top: 0, behavior: "smooth" }}));

    // Render Executive Daily Briefing Cockpit (Tab 1 top)
    function renderDailyBriefing() {{
      const rows = (DATA.watch.rows || []).filter(r => r.category !== "macro");
      const usR = rows.filter(r => r.market === "US" && r.ret_1d != null);
      const hkR = rows.filter(r => r.market === "HK" && r.ret_1d != null);
      const usUp = usR.filter(r => r.ret_1d > 0).length;
      const hkUp = hkR.filter(r => r.ret_1d > 0).length;
      const usPct = usR.length ? Math.round((usUp / usR.length) * 100) : 50;
      const hkPct = hkR.length ? Math.round((hkUp / hkR.length) * 100) : 50;

      const ee = DATA.events_earnings || {{}};
      const mm = DATA.macro_monitor || {{}};
      const rr = DATA.risk_radar_2027 || {{}};
      const firstEv = (ee.upcoming_events || [])[0];
      const sigKeys = Object.keys(DATA.signals || {{}});
      const prefSig = DATA.signals["trend_risk_parity+macro"] || DATA.signals[sigKeys[0]] || {{}};
      const activeCond = new Set((DATA.conditional || []).filter(c => c.is_active_now).map(c => c.regime_id));
      const totalCond = new Set((DATA.conditional || []).map(c => c.regime_id));

      document.getElementById("daily-briefing").innerHTML = `
        <div class="card brief-card" style="margin:0;padding:12px 14px" onclick="document.getElementById('us-hk-gain-watch').scrollIntoView({{behavior:'smooth'}})">
          <div class="sub">🌡️ 今日市场涨跌广度（监控池）</div>
          <div class="mono" style="font-size:15px;font-weight:700;margin:4px 0">
            美 <span class="pos">${{usUp}}涨</span>/<span class="neg">${{usR.length - usUp}}跌</span> · 港 <span class="pos">${{hkUp}}涨</span>/<span class="neg">${{hkR.length - hkUp}}跌</span>
          </div>
          <div class="breadth-bar" title="美股上涨占比 ${{usPct}}%">
            <div style="width:${{usPct}}%;background:var(--ok)"></div>
            <div style="width:${{100 - usPct}}%;background:var(--err)"></div>
          </div>
          <div class="sub" style="font-size:11.5px">美股上涨占比 ${{usPct}}% · 港股上涨占比 ${{hkPct}}%</div>
        </div>
        <div class="card brief-card" style="margin:0;padding:12px 14px" onclick="activateTab('macro', true, 'radar')">
          <div class="sub">⚠️ 2027 风险雷达 &amp; 事件窗口</div>
          <div style="font-size:15px;font-weight:700;margin:4px 0">${{rr.overall_label || ee.market_window_label || "监测中"}} <span class="mono sub">(${{rr.overall_score ?? "—"}}/100)</span></div>
          <div class="sub" style="font-size:11.5px">${{ee.market_window_label || ""}} · 宏观警报 <b>${{(mm.alerts || []).length}}</b> 条 →</div>
        </div>
        <div class="card brief-card" style="margin:0;padding:12px 14px" onclick="activateTab('signals', true, 'mine')">
          <div class="sub">🧭 量化建议仓位（含宏观风控）</div>
          <div class="mono" style="font-size:16px;font-weight:700;margin:4px 0">风险 ${{( (prefSig.gross_risk_weight ?? 0) * 100 ).toFixed(0)}}% · 现金 ${{( (prefSig.cash_weight ?? 0) * 100 ).toFixed(0)}}%</div>
          <div class="sub" style="font-size:11.5px">指令: 买 ${{prefSig.buy_count ?? 0}} / 卖 ${{prefSig.sell_count ?? 0}} · 宏观系数 ${{(prefSig.macro_scale ?? 1).toFixed(2)}}x →</div>
        </div>
        <div class="card brief-card" style="margin:0;padding:12px 14px" onclick="activateTab('factors', true, 'winrate')">
          <div class="sub">🎯 历史情景胜率雷达</div>
          <div class="mono" style="font-size:16px;font-weight:700;margin:4px 0">⚡ 正触发 ${{activeCond.size}} / ${{totalCond.size}} 个情景</div>
          <div class="sub" style="font-size:11.5px">点击查看当前触发情景胜率与盈亏分布 →</div>
        </div>`;
    }}

    function fmtPct(v, signed = true) {{
      if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
      const s = (v * 100).toFixed(2) + "%";
      const cls = v > 0 ? "pos" : (v < 0 ? "neg" : "");
      return `<span class="${{cls}}">${{signed && v > 0 ? "+" : ""}}${{s}}</span>`;
    }}

    // Render Watch Tab
    function renderWatchTab() {{
      const m = DATA.watch.macro || {{}};
      const jpyState = m.carry_unwind_state || "UNKNOWN";
      const jpyBadge = jpyState === "ALERT" ? "🔴 套息平仓预警" : (jpyState === "CAUTION" ? "🟠 日元走强关注" : (jpyState === "CALM" ? "🟢 套息稳定" : "待同步"));
      const cards = [
        {{ title: "VIX 恐慌指数", val: m.vix_level != null ? m.vix_level.toFixed(2) : "N/A", sub: "状态: " + (m.vix_state || "N/A") }},
        {{ title: "美国 10Y 国债收益率 (^TNX)", val: m.tnx_yield != null ? m.tnx_yield.toFixed(2) + "%" : "N/A", sub: "20日变动: " + (m.tnx_change_20d_bps != null ? (m.tnx_change_20d_bps >= 0 ? "+" : "") + m.tnx_change_20d_bps.toFixed(0) + " bps" : "N/A") }},
        {{ title: "美元指数 (DXY)", val: m.dxy_level != null ? m.dxy_level.toFixed(2) : "N/A", sub: "20日涨跌: " + (m.dxy_ret_20d != null ? (m.dxy_ret_20d * 100).toFixed(2) + "%" : "N/A") }},
        {{ title: "🇯🇵 美元兑日元 (USDJPY · 套息)", val: m.usdjpy_level != null ? m.usdjpy_level.toFixed(2) : "N/A", sub: `${{jpyBadge}} · 5日 ${{m.usdjpy_ret_5d != null ? (m.usdjpy_ret_5d >= 0 ? "+" : "") + (m.usdjpy_ret_5d * 100).toFixed(2) + "%" : "N/A"}}` }},
        {{ title: "信用利差 (HYG / IEF)", val: m.credit_ratio != null ? m.credit_ratio.toFixed(4) : "N/A", sub: "信用环境: " + (m.credit_state || "N/A") }},
      ];
      document.getElementById("macro-cards").innerHTML = cards.map(c =>
        `<div class="card" style="margin:0"><div class="sub">${{c.title}}</div><div class="kpi-val" style="font-size:20px">${{c.val}}</div><div class="sub">${{c.sub}}</div></div>`
      ).join("");

      const gainAlerts = DATA.watch.gain_alerts || [];
      document.getElementById("gain-alert-list").innerHTML = gainAlerts.length
        ? gainAlerts.map(a => `<li style="border-left:3px solid var(--ok)"><b>[${{a.severity}} / ${{a.market}}]</b> ${{a.message}}</li>`).join("")
        : `<li class="sub">最新交易日暂未触发美/港单日涨幅阈值预警，下方展示各市场板块热力图与涨幅 Top 榜。</li>`;

      const otherAlerts = (DATA.watch.alerts || []).filter(a => a.alert_type !== "DAILY_GAIN");
      document.getElementById("alert-list").innerHTML = otherAlerts.length
        ? otherAlerts.map(a => `<li><b>[${{a.severity}} / ${{a.market}}]</b> ${{a.message}}</li>`).join("")
        : `<li>今日无其他显著大跌/均线/波动异动。</li>`;

      const usSecs = DATA.watch.us_top_sectors || [];
      const hkSecs = DATA.watch.hk_top_sectors || [];
      const renderHeatTiles = (title, list) => {{
        if (!list.length) return "";
        const tiles = list.map(s => {{
          const v = s.ret_1d || 0;
          const intensity = Math.min(0.36, 0.08 + Math.abs(v) * 10);
          const bg = v >= 0 ? `rgba(5,150,105,${{intensity.toFixed(2)}})` : `rgba(220,38,38,${{intensity.toFixed(2)}})`;
          const sub = s.source_type === "GROUP" ? `领涨 ${{s.leader_symbol}}` : s.symbol;
          return `<div style="padding:8px 10px;border-radius:7px;border:1px solid var(--border);background:${{bg}}">
            <div style="font-weight:600;font-size:12.5px">${{s.sector}}</div>
            <div class="mono" style="font-size:14px;font-weight:700;margin:2px 0">${{fmtPct(v)}}</div>
            <div class="sub mono" style="font-size:11px">${{sub}}</div>
          </div>`;
        }}).join("");
        return `<div style="margin-bottom:10px"><div style="font-weight:600;font-size:12.5px;margin-bottom:6px">${{title}}</div><div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(125px,1fr));gap:8px">${{tiles}}</div></div>`;
      }};
      document.getElementById("sector-heatmap").innerHTML =
        renderHeatTiles("🇺🇸 美股板块单日涨跌全景（按涨幅排序）", usSecs) +
        renderHeatTiles("🇭🇰 港股板块单日涨跌全景（板块 ETF + 成分股聚合）", hkSecs);

      const usStocks = DATA.watch.us_top_stocks || [];
      const hkStocks = DATA.watch.hk_top_stocks || [];
      const renderSecList = list => list.slice(0, 6).map(s => `<div style="display:flex;justify-content:space-between;font-size:12.5px;margin:4px 0"><span><b>${{s.sector}}</b> <span class="sub mono">${{s.symbol}}</span></span><span class="mono">${{fmtPct(s.ret_1d)}}</span></div>`).join("") || '<div class="sub">暂无</div>';
      const renderStockList = list => list.slice(0, 6).map(r => `<div style="display:flex;justify-content:space-between;font-size:12.5px;margin:4px 0"><span class="mono"><b>${{r.symbol}}</b> <span class="sub">${{r.name}} · ${{r.sector || ""}}</span></span><span class="mono">${{fmtPct(r.ret_1d)}}</span></div>`).join("") || '<div class="sub">暂无</div>';

      document.getElementById("daily-movers").innerHTML = [
        `<div class="alloc-item"><div style="font-weight:600;margin-bottom:6px" class="pos">🔥 美股涨幅 Top 板块</div>${{renderSecList(usSecs)}}</div>`,
        `<div class="alloc-item"><div style="font-weight:600;margin-bottom:6px" class="pos">🚀 美股涨幅 Top 个股</div>${{renderStockList(usStocks)}}</div>`,
        `<div class="alloc-item"><div style="font-weight:600;margin-bottom:6px" class="pos">🔥 港股涨幅 Top 板块</div>${{renderSecList(hkSecs)}}</div>`,
        `<div class="alloc-item"><div style="font-weight:600;margin-bottom:6px" class="pos">🚀 港股涨幅 Top 个股</div>${{renderStockList(hkStocks)}}</div>`
      ].join("");

      let currentMkt = "ALL";
      let currentCat = "ALL";
      let searchQuery = "";
      let sortField = null;
      let sortDesc = true;
      function renderRows() {{
        document.querySelectorAll("[data-mkt]").forEach(b => b.classList.toggle("active", b.dataset.mkt === currentMkt));
        document.querySelectorAll("[data-cat]").forEach(b => b.classList.toggle("active", b.dataset.cat === currentCat));
        const q = searchQuery.trim().toLowerCase();
        let rows = (DATA.watch.rows || []).filter(r =>
          r.category !== "macro"
          && (currentMkt === "ALL" || r.market === currentMkt)
          && (currentCat === "ALL" || r.category === currentCat)
          && (!q || (r.symbol || "").toLowerCase().includes(q) || (r.name || "").toLowerCase().includes(q) || (r.sector || "").toLowerCase().includes(q))
        );
        if (sortField) {{
          rows = [...rows].sort((a, b) => {{
            const av = a[sortField] ?? -999;
            const bv = b[sortField] ?? -999;
            return sortDesc ? (bv - av) : (av - bv);
          }});
        }}
        document.getElementById("watch-tbody").innerHTML = rows.length ? rows.map(r => {{
          const pill = r.trend_state === "BULL" ? "bull" : (r.trend_state === "BEAR" ? "bear" : "neutral");
          const p52Num = r.pos_52w != null ? Math.max(0, Math.min(100, Math.round(r.pos_52w * 100))) : null;
          const pos52Html = p52Num != null
            ? `<div style="display:flex;align-items:center;gap:6px;justify-content:flex-end">
                 <div style="width:44px;height:6px;background:rgba(148,163,184,0.24);border-radius:4px;overflow:hidden">
                   <div style="width:${{p52Num}}%;height:100%;background:${{p52Num >= 75 ? 'var(--ok)' : (p52Num <= 25 ? 'var(--err)' : 'var(--primary)')}}"></div>
                 </div>
                 <span>${{p52Num}}%</span>
               </div>`
            : "N/A";
          return `<tr>
            <td><b>${{r.symbol}}</b></td>
            <td style="font-family:sans-serif">${{r.name}}</td>
            <td style="font-family:sans-serif;color:var(--muted)">${{r.sector || "—"}}</td>
            <td style="text-align:center">${{r.market}}</td>
            <td style="text-align:center">${{r.last_date}}</td>
            <td>${{Number(r.last_close).toFixed(2)}}</td>
            <td>${{fmtPct(r.ret_1d)}}</td>
            <td>${{fmtPct(r.ret_5d)}}</td>
            <td>${{fmtPct(r.ret_20d)}}</td>
            <td>${{fmtPct(r.ret_60d)}}</td>
            <td>${{pos52Html}}</td>
            <td style="text-align:center"><span class="pill ${{pill}}">${{r.trend_state}}</span></td>
          </tr>`;
        }}).join("") : `<tr><td colspan="12" style="text-align:center;color:var(--muted)">暂无符合条件的监控数据</td></tr>`;
      }}
      document.querySelectorAll("[data-mkt]").forEach(b => b.addEventListener("click", () => {{ currentMkt = b.dataset.mkt; renderRows(); }}));
      document.querySelectorAll("[data-cat]").forEach(b => b.addEventListener("click", () => {{ currentCat = b.dataset.cat; renderRows(); }}));
      const wSearch = document.getElementById("watch-search");
      if (wSearch) wSearch.addEventListener("input", e => {{ searchQuery = e.target.value; renderRows(); }});
      const sortBtn = document.getElementById("sort-gain-btn");
      sortBtn.addEventListener("click", () => {{
        if (sortField === "ret_1d" && sortDesc) {{
          sortField = null;
        }} else {{
          sortField = "ret_1d";
          sortDesc = true;
        }}
        sortBtn.classList.toggle("active", sortField === "ret_1d");
        sortBtn.textContent = sortField === "ret_1d" ? "按今日涨幅排序 ✓" : "按今日涨幅排序";
        renderRows();
      }});
      document.querySelectorAll("th.sortable[data-sort]").forEach(th => {{
        th.addEventListener("click", () => {{
          const f = th.dataset.sort;
          if (sortField === f) sortDesc = !sortDesc;
          else {{ sortField = f; sortDesc = true; }}
          sortBtn.classList.toggle("active", sortField === "ret_1d" && sortDesc);
          renderRows();
        }});
      }});
      renderRows();
    }}

    // Render Signals, 13F Institutional Funds & Popular ETF Holdings Tab
    function renderSignalsTab() {{
      const keys = Object.keys(DATA.signals || {{}});
      const sw = document.getElementById("sig-switcher");
      sw.innerHTML = keys.map((k, i) => `<button class="btn ${{i === 0 ? "active" : ""}}" data-sig="${{k}}">${{k}}</button>`).join("");

      function show(key) {{
        sw.querySelectorAll(".btn").forEach(b => b.classList.toggle("active", b.dataset.sig === key));
        const sigObj = DATA.signals[key] || {{}};
        const actions = sigObj.actions || [];
        const activeTarget = actions.filter(a => a.target_weight > 0.0001).sort((a, b) => b.target_weight - a.target_weight);
        const eq = DATA.state.total_equity || 1000000;

        const kpis = [
          {{ t: "账户总权益", v: `${{Math.round(eq).toLocaleString()}} ${{DATA.base_currency}}`, s: `状态日期: ${{DATA.state.as_of_date || "N/A"}}` }},
          {{ t: "风险资产 / 现金替代", v: `${{((sigObj.gross_risk_weight ?? 0) * 100).toFixed(1)}}% / ${{((sigObj.cash_weight ?? 0) * 100).toFixed(1)}}%`, s: `宏观风控缩放系数: ${{(sigObj.macro_scale ?? 1.0).toFixed(2)}}x` }},
          {{ t: "本次调仓指令统计", v: `买 ${{sigObj.buy_count ?? 0}} · 卖 ${{sigObj.sell_count ?? 0}} · 持 ${{sigObj.hold_count ?? 0}}`, s: `预估单边换手率: ${{((sigObj.est_turnover ?? 0) * 100).toFixed(1)}}%` }},
          {{ t: "重仓标的数 (>0%)", v: `${{activeTarget.length}} 只`, s: activeTarget.length ? `第一大仓位: ${{activeTarget[0].symbol}} (${{(activeTarget[0].target_weight * 100).toFixed(1)}}%)` : "空仓" }},
        ];
        document.getElementById("signal-kpis").innerHTML = kpis.map(c =>
          `<div class="card" style="margin:0;padding:12px 14px"><div class="sub">${{c.t}}</div><div class="kpi-val" style="font-size:18px">${{c.v}}</div><div class="sub">${{c.s}}</div></div>`
        ).join("");

        document.getElementById("alloc-bar").innerHTML = activeTarget.map((a, i) =>
          `<div style="width:${{(a.target_weight * 100).toFixed(2)}}%; background:${{PALETTE[i % PALETTE.length]}};" title="${{a.symbol}} ${{(a.target_weight*100).toFixed(2)}}%"></div>`
        ).join("");

        document.getElementById("alloc-cards").innerHTML = activeTarget.map((a, i) => {{
          const dStr = a.delta_weight ? ` · 变动 ${{a.delta_weight > 0 ? "+" : ""}}${{(a.delta_weight * 100).toFixed(1)}}%` : "";
          return `<div class="alloc-item">
            <div style="display:flex;justify-content:space-between;font-weight:600">
              <span class="mono"><span style="color:${{PALETTE[i % PALETTE.length]}}">●</span> ${{a.symbol}}</span>
              <span class="mono">${{(a.target_weight * 100).toFixed(2)}}%</span>
            </div>
            <div class="sub">${{a.name}} (${{a.market}})${{dStr}}</div>
            <div class="mono sub">${{Math.round(a.target_weight * eq).toLocaleString()}} ${{DATA.base_currency}}</div>
          </div>`;
        }}).join("");

        document.getElementById("signal-tbody").innerHTML = actions.map(a => {{
          const actCls = a.action === "BUY" ? "bull" : (a.action === "SELL" ? "bear" : "neutral");
          const px = a.latest_price_local ? `${{a.latest_price_local.toFixed(3)}}` : "N/A";
          const baseW = a.base_target_weight != null ? `${{(a.base_target_weight * 100).toFixed(1)}}%` : "—";
          const sharesStr = a.est_shares != null ? `${{a.est_shares >= 0 ? "+" : ""}}${{Number(a.est_shares).toLocaleString()}}` : "—";
          const momStr = `${{a.ret_20d != null ? fmtPct(a.ret_20d) : "N/A"}} / ${{a.ret_60d != null ? fmtPct(a.ret_60d) : "N/A"}}`;
          const volStr = a.ann_vol_60d != null ? `${{(a.ann_vol_60d * 100).toFixed(1)}}%` : "—";
          return `<tr>
            <td><span class="pill ${{actCls}}">${{a.action}}</span></td>
            <td><b>${{a.symbol}}</b></td>
            <td style="font-family:sans-serif">${{a.name}}</td>
            <td style="text-align:center">${{a.market}}</td>
            <td>${{(a.current_weight * 100).toFixed(1)}}%</td>
            <td style="color:var(--muted)">${{baseW}}</td>
            <td><b>${{(a.target_weight * 100).toFixed(1)}}%</b></td>
            <td>${{fmtPct(a.delta_weight)}}</td>
            <td>${{a.est_amount_base >= 0 ? "+" : ""}}${{Math.round(a.est_amount_base).toLocaleString()}}</td>
            <td>${{sharesStr}}</td>
            <td>${{momStr}}</td>
            <td>${{volStr}}</td>
            <td>${{px}}</td>
            <td style="font-family:sans-serif;text-align:left;white-space:normal;min-width:170px;color:var(--muted)">${{a.rationale || "—"}}</td>
          </tr>`;
        }}).join("");
      }}
      sw.querySelectorAll(".btn").forEach(b => b.addEventListener("click", () => show(b.dataset.sig)));
      if (keys.length) show(keys[0]);

      // Multi-strategy comparison matrix
      const matTbl = document.getElementById("strategy-matrix-table");
      if (keys.length) {{
        const symMeta = {{}};
        keys.forEach(k => {{
          ((DATA.signals[k] || {{}}).actions || []).forEach(a => {{
            if (!symMeta[a.symbol]) symMeta[a.symbol] = {{ name: a.name, market: a.market, weights: {{}} }};
            symMeta[a.symbol].weights[k] = a.target_weight;
          }});
        }});
        const symList = Object.keys(symMeta).filter(s => keys.some(k => (symMeta[s].weights[k] || 0) > 0.001));
        symList.sort((a, b) => (symMeta[b].weights[keys[0]] || 0) - (symMeta[a].weights[keys[0]] || 0));
        matTbl.innerHTML = `
          <thead><tr><th>Symbol</th><th>名称</th><th>市场</th>${{keys.map(k => `<th>${{k}}</th>`).join("")}}</tr></thead>
          <tbody>
            ${{symList.map(s => `<tr>
              <td><b>${{s}}</b></td>
              <td style="font-family:sans-serif">${{symMeta[s].name}}</td>
              <td style="text-align:center">${{symMeta[s].market}}</td>
              ${{keys.map(k => {{
                const w = symMeta[s].weights[k] || 0;
                const bg = w > 0.001 ? `rgba(37,99,235,${{Math.min(0.28, w * 0.7).toFixed(2)}})` : "transparent";
                return `<td style="background:${{bg}};font-weight:${{w > 0.001 ? 600 : 400}}">${{w > 0.001 ? (w * 100).toFixed(1) + "%" : "—"}}</td>`;
              }}).join("")}}
            </tr>`).join("")}}
          </tbody>`;
      }}

      // Render Big Shorts / Bulls, Short Interest & Bull/Bear Ratio Changes (Tab 4)
      const bb = DATA.bull_bear_short || {{}};
      const sStocks = bb.stocks || [];
      const topShort = (bb.top_shorted || [])[0];
      const topSurge = (bb.biggest_short_surge || [])[0];
      const topBearOpt = (bb.bearish_options || [])[0];
      const bbKpis = [
        {{
          t: "🔥 最高流通股做空比例",
          v: topShort ? `${{topShort.symbol}} (${{(topShort.short_pct_float * 100).toFixed(2)}}%)` : "N/A",
          s: topShort ? `${{topShort.name}} · 回补 ${{topShort.short_ratio_dtc != null ? topShort.short_ratio_dtc.toFixed(1) + "天" : "—"}} · 单月 ${{topShort.short_change_mom_pct != null ? (topShort.short_change_mom_pct >= 0 ? "+" : "") + (topShort.short_change_mom_pct * 100).toFixed(1) + "%" : "—"}}` : "运行 uv run quant sentiment --sync"
        }},
        {{
          t: "🚨 单月做空激增最快",
          v: topSurge ? `${{topSurge.symbol}} (${{topSurge.short_change_mom_pct >= 0 ? "+" : ""}}${{(topSurge.short_change_mom_pct * 100).toFixed(1)}}%)` : "N/A",
          s: topSurge ? `${{topSurge.name}} · 当前做空占比 ${{topSurge.short_pct_float != null ? (topSurge.short_pct_float * 100).toFixed(2) + "%" : "—"}}` : "空头正在加码风向标"
        }},
        {{
          t: "⚠️ 期权最看空 (Put/Call 最高)",
          v: topBearOpt ? `${{topBearOpt.symbol}} (P/C ${{topBearOpt.put_call_oi_ratio.toFixed(2)}})` : "N/A",
          s: topBearOpt ? `${{topBearOpt.name}} · 期权看空 ${{(topBearOpt.opt_bear_pct * 100).toFixed(0)}}% vs 看多 ${{(topBearOpt.opt_bull_pct * 100).toFixed(0)}}%` : "近两期期权未平仓合约多空比"
        }},
        {{
          t: "🏛️ 机构 13F 期权多空押注",
          v: `🐻 ${{bb.total_put_bets ?? 0}} PUT / 🐂 ${{bb.total_call_bets ?? 0}} CALL`,
          s: `PUT 看空 $${{(bb.total_put_usd_m ?? 0).toLocaleString()}}M · CALL 看多 $${{(bb.total_call_usd_m ?? 0).toLocaleString()}}M`
        }},
      ];
      document.getElementById("sentiment-kpis").innerHTML = bbKpis.map(c =>
        `<div class="card" style="margin:0;padding:12px 14px"><div class="sub">${{c.t}}</div><div class="kpi-val" style="font-size:17px">${{c.v}}</div><div class="sub">${{c.s}}</div></div>`
      ).join("");

      const renderMiniRank = (title, cls, list, valFn) => `
        <div class="alloc-item">
          <div style="font-weight:600;margin-bottom:6px" class="${{cls}}">${{title}}</div>
          ${{list.length ? list.map(r => `<div style="display:flex;justify-content:space-between;font-size:12.5px;padding:4px 0;border-bottom:1px solid var(--border)">
            <span><b class="mono">${{r.symbol}}</b> <span class="sub">${{r.name}}</span></span>
            <span class="mono">${{valFn(r)}}</span>
          </div>`).join("") : '<div class="sub">暂无数据</div>'}}
        </div>`;
      document.getElementById("sentiment-spotlights").innerHTML =
        renderMiniRank("🐻 流通股做空比例 Top 6（高轧空监控）", "neg", bb.top_shorted || [], r => `<b>${{(r.short_pct_float * 100).toFixed(2)}}%</b> <span class="sub">(${{r.short_ratio_dtc != null ? r.short_ratio_dtc.toFixed(1) + 'd' : '—'}})</span>`) +
        renderMiniRank("🚨 单月空头加仓最快 Top 6", "warn", bb.biggest_short_surge || [], r => `<span class="${{r.short_change_mom_pct >= 0 ? 'neg' : 'pos'}}"><b>${{r.short_change_mom_pct >= 0 ? '+' : ''}}${{(r.short_change_mom_pct * 100).toFixed(1)}}%</b></span> <span class="sub">(${{r.short_pct_float != null ? (r.short_pct_float * 100).toFixed(1) + '%' : '—'}})</span>`) +
        renderMiniRank("⚠️ 期权最看空 Top 6 (Put/Call OI)", "neg", bb.bearish_options || [], r => `<b>P/C ${{r.put_call_oi_ratio.toFixed(2)}}</b> <span class="sub">(空${{(r.opt_bear_pct * 100).toFixed(0)}}%)</span>`);

      let sMode = "ALL";
      let sQuery = "";
      function renderSentimentTable() {{
        document.querySelectorAll("#sentiment-filter-btns .btn").forEach(b => b.classList.toggle("active", b.dataset.smode === sMode));
        const q = sQuery.trim().toLowerCase();
        let rows = [...sStocks].filter(r =>
          !q || (r.symbol || "").toLowerCase().includes(q) || (r.name || "").toLowerCase().includes(q) || (r.group || "").toLowerCase().includes(q)
        );
        if (sMode === "HIGH_SHORT") rows = rows.filter(r => r.short_pct_float != null && r.short_pct_float >= 0.04);
        else if (sMode === "SURGE") rows = rows.filter(r => r.short_change_mom_pct != null && r.short_change_mom_pct >= 0.10);
        else if (sMode === "BEAR_OPT") rows = rows.filter(r => r.put_call_oi_ratio != null && r.put_call_oi_ratio >= 0.80);
        else if (sMode === "BEAR_SHIFT") rows = rows.filter(r => (r.anl_bear_chg_1m != null && r.anl_bear_chg_1m > 0.005) || (r.anl_bear_chg_3m != null && r.anl_bear_chg_3m > 0.005) || (r.short_change_mom_pct != null && r.short_change_mom_pct >= 0.10));
        else if (sMode === "US") rows = rows.filter(r => r.market === "US");
        else if (sMode === "HK") rows = rows.filter(r => r.market === "HK");

        const deltaPp = (v, invertColor = false) => {{
          if (v == null || Math.abs(v) < 0.0005) return '<span class="sub">0.0pp</span>';
          const cls = invertColor ? (v > 0 ? "neg" : "pos") : (v > 0 ? "pos" : "neg");
          return `<span class="${{cls}}">${{v > 0 ? "+" : ""}}${{(v * 100).toFixed(1)}}pp</span>`;
        }};

        document.getElementById("sentiment-tbody").innerHTML = rows.length ? rows.map(r => {{
          const lvlCls = r.sentiment_level === "BULL" ? "bull" : (r.sentiment_level === "BEAR" || r.sentiment_level === "SQUEEZE" ? "bear" : "neutral");
          const spPct = r.short_pct_float != null ? (r.short_pct_float * 100) : null;
          const spHtml = spPct != null
            ? `<div style="display:flex;align-items:center;gap:6px;justify-content:flex-end">
                 <div style="width:48px;height:7px;background:rgba(148,163,184,0.22);border-radius:4px;overflow:hidden">
                   <div style="width:${{Math.min(100, spPct * 4).toFixed(0)}}%;height:100%;background:${{spPct >= 8 ? 'var(--err)' : (spPct >= 4 ? 'var(--warn)' : 'var(--primary)')}}"></div>
                 </div>
                 <b class="mono">${{spPct.toFixed(2)}}%</b>
               </div>`
            : '<span class="sub">— (港股无FINRA)</span>';

          const momHtml = r.short_change_mom_pct != null
            ? `<span class="mono ${{r.short_change_mom_pct > 0.05 ? 'neg' : (r.short_change_mom_pct < -0.05 ? 'pos' : '')}}"><b>${{r.short_change_mom_pct >= 0 ? '+' : ''}}${{(r.short_change_mom_pct * 100).toFixed(1)}}%</b></span>`
            : '<span class="sub">—</span>';

          const optHtml = r.opt_bull_pct != null
            ? `<div style="min-width:135px">
                 <div class="mono" style="font-size:11.5px;display:flex;justify-content:space-between"><span class="pos">多${{(r.opt_bull_pct*100).toFixed(0)}}%</span><span class="sub">P/C ${{r.put_call_oi_ratio.toFixed(2)}}</span><span class="neg">空${{(r.opt_bear_pct*100).toFixed(0)}}%</span></div>
                 <div class="breadth-bar" style="height:6px;margin-top:3px"><div style="width:${{(r.opt_bull_pct*100).toFixed(0)}}%;background:var(--ok)"></div><div style="width:${{(r.opt_bear_pct*100).toFixed(0)}}%;background:var(--err)"></div></div>
               </div>`
            : '<span class="sub">—</span>';

          const anlHtml = r.anl_bull_0m != null
            ? `<div style="min-width:135px">
                 <div class="mono" style="font-size:11.5px;display:flex;justify-content:space-between"><span class="pos">多${{(r.anl_bull_0m*100).toFixed(0)}}%</span><span class="sub">中${{((r.anl_hold_0m||0)*100).toFixed(0)}}%</span><span class="neg">空${{((r.anl_bear_0m||0)*100).toFixed(0)}}%</span></div>
                 <div class="breadth-bar" style="height:6px;margin-top:3px">
                   <div style="width:${{(r.anl_bull_0m*100).toFixed(0)}}%;background:var(--ok)"></div>
                   <div style="width:${{((r.anl_hold_0m||0)*100).toFixed(0)}}%;background:var(--muted);opacity:0.45"></div>
                   <div style="width:${{((r.anl_bear_0m||0)*100).toFixed(0)}}%;background:var(--err)"></div>
                 </div>
               </div>`
            : '<span class="sub">—</span>';

          const chgHtml = r.anl_bull_0m != null
            ? `<div class="mono" style="font-size:11.5px;text-align:right">
                 <div>1M: 多${{deltaPp(r.anl_bull_chg_1m, false)}} · 空${{deltaPp(r.anl_bear_chg_1m, true)}}</div>
                 <div class="sub">3M: 多${{deltaPp(r.anl_bull_chg_3m, false)}} · 空${{deltaPp(r.anl_bear_chg_3m, true)}}</div>
               </div>`
            : '<span class="sub">—</span>';

          const f13Html = (r.fund_bull_cnt || r.fund_bear_cnt || r.fund_put_cnt)
            ? `<span class="mono"><span class="pos">🐂${{r.fund_bull_cnt}}</span> / <span class="neg">🐻${{r.fund_bear_cnt}}</span>${{r.fund_put_cnt ? ` <span class="badge">PUT×${{r.fund_put_cnt}}</span>` : ""}}</span>`
            : '<span class="sub">—</span>';

          return `<tr>
            <td><b class="mono">${{r.symbol}}</b> <span class="sub">${{r.name}}</span></td>
            <td style="text-align:center"><span class="pill ${{lvlCls}}">${{r.sentiment_tag}}</span></td>
            <td>${{spHtml}}</td>
            <td class="mono">${{r.short_ratio_dtc != null ? r.short_ratio_dtc.toFixed(1) + " 天" : "—"}}</td>
            <td>${{momHtml}}</td>
            <td>${{optHtml}}</td>
            <td>${{anlHtml}}</td>
            <td>${{chgHtml}}</td>
            <td style="text-align:center">${{f13Html}}</td>
          </tr>`;
        }}).join("") : `<tr><td colspan="9" style="text-align:center;color:var(--muted)">暂无符合条件的做空与多空数据</td></tr>`;
      }}
      document.querySelectorAll("#sentiment-filter-btns .btn").forEach(b => b.addEventListener("click", () => {{ sMode = b.dataset.smode; renderSentimentTable(); }}));
      const sSearch = document.getElementById("sentiment-search");
      if (sSearch) sSearch.addEventListener("input", e => {{ sQuery = e.target.value; renderSentimentTable(); }});
      renderSentimentTable();

      const optBets = bb.option_bets || [];
      document.getElementById("option-bets-tbody").innerHTML = optBets.length ? optBets.map(b => `<tr>
        <td style="font-family:sans-serif"><b>${{b.fund_name}}</b></td>
        <td style="text-align:center"><span class="pill ${{b.put_call === 'PUT' ? 'bear' : 'bull'}}">${{b.put_call === 'PUT' ? '🐻 PUT 看空' : '🐂 CALL 看多'}}</span></td>
        <td style="text-align:center"><span class="badge">${{b.action}}</span></td>
        <td><b>${{b.symbol}}</b></td>
        <td style="font-family:sans-serif">${{b.issuer_name}}</td>
        <td>${{b.report_date}}</td>
        <td><b>$${{b.value_usd_m.toLocaleString()}}M</b></td>
        <td>${{(b.weight * 100).toFixed(2)}}%</td>
      </tr>`).join("") : `<tr><td colspan="8" style="text-align:center;color:var(--muted)">当前追踪基金 13F 暂无 PUT/CALL 期权持仓</td></tr>`;

      // Render 13F Superinvestor Funds & Consensus
      const hm = DATA.holdings_monitor || {{}};
      const cBuys = hm.consensus_buys || [];
      const cSells = hm.consensus_sells || [];
      const renderConsensus = (title, cls, list) => `
        <div class="alloc-item">
          <div style="font-weight:600;margin-bottom:8px" class="${{cls}}">${{title}}</div>
          ${{list.length ? list.slice(0, 6).map(c => `
            <div style="padding:6px 0;border-bottom:1px solid var(--border);font-size:12.5px">
              <div style="display:flex;justify-content:space-between;gap:8px">
                <span><b class="mono">${{c.symbol}}</b> <span class="sub">${{c.issuer_name}}</span></span>
                <span class="mono ${{cls}}"><b>${{c.direction === "BUY_CONSENSUS" ? c.buy_funds + "家买入" : c.sell_funds + "家减持"}}</b> · ${{c.net_delta_value_m >= 0 ? "+" : ""}}$${{c.net_delta_value_m.toLocaleString()}}M</span>
              </div>
              <div class="sub" style="font-size:11.5px;margin-top:2px">${{(c.fund_details || []).join(" · ")}}</div>
            </div>`).join("") : '<div class="sub">暂无数据（运行 uv run quant holdings --sync 拉取官方 SEC 13F）</div>'}}
        </div>`;
      document.getElementById("consensus-grid").innerHTML =
        renderConsensus("📈 多家顶级机构共同新建 / 加仓共识", "pos", cBuys) +
        renderConsensus("📉 多家顶级机构共同减仓 / 清仓共识", "neg", cSells);

      const funds = hm.funds || [];
      let activeFundId = funds.length ? funds[0].fund_id : "";
      let activeFundMode = "MOVES";

      function renderFundDetail() {{
        const f = funds.find(x => x.fund_id === activeFundId);
        document.querySelectorAll("#fund-switcher .btn").forEach(b => b.classList.toggle("active", b.dataset.fid === activeFundId));
        document.querySelectorAll("#fund-filter-btns .btn").forEach(b => b.classList.toggle("active", b.dataset.fmode === activeFundMode));
        document.querySelectorAll("#fund-overview-tbody tr").forEach(tr => tr.classList.toggle("highlight-row", tr.dataset.fid === activeFundId));
        if (!f || !f.holdings || !f.holdings.length) {{
          document.getElementById("fund-detail-meta").textContent = "暂无该基金 13F 持仓数据，请运行 uv run quant holdings --sync。";
          document.getElementById("fund-detail-tbody").innerHTML = `<tr><td colspan="10" style="text-align:center;color:var(--muted)">暂无数据</td></tr>`;
          return;
        }}
        document.getElementById("fund-detail-meta").innerHTML =
          `<b>${{f.fund_name}}</b> · 报告期 <b>${{f.report_date}}</b>（对比上期 ${{f.prior_report_date || "N/A"}} · 披露日 ${{f.filing_date || "N/A"}}） · 13F 总市值 <b>$${{f.total_value_m.toLocaleString()}}M</b> · 风格: ${{f.style}}`;

        let rows = [...f.holdings];
        if (activeFundMode === "MOVES") {{
          rows = rows.filter(h => h.action !== "HOLD").sort((a, b) => Math.abs(b.delta_weight) - Math.abs(a.delta_weight));
        }} else if (activeFundMode === "BUY") {{
          rows = rows.filter(h => h.action === "NEW" || h.action === "ADD").sort((a, b) => b.delta_weight - a.delta_weight);
        }} else if (activeFundMode === "SELL") {{
          rows = rows.filter(h => h.action === "TRIM" || h.action === "EXIT").sort((a, b) => a.delta_weight - b.delta_weight);
        }} else {{
          rows.sort((a, b) => b.curr_weight - a.curr_weight);
        }}

        const badgeFor = act => {{
          if (act === "NEW") return '<span class="pill bull">🆕 新建仓</span>';
          if (act === "ADD") return '<span class="pill bull">📈 加仓</span>';
          if (act === "TRIM") return '<span class="pill bear">📉 减仓</span>';
          if (act === "EXIT") return '<span class="pill bear">🚪 清仓</span>';
          return '<span class="pill neutral">⏸ 持平</span>';
        }};

        document.getElementById("fund-detail-tbody").innerHTML = rows.length ? rows.map(h => `<tr>
          <td>${{badgeFor(h.action)}}</td>
          <td><b>${{h.ticker || h.cusip}}</b></td>
          <td style="font-family:sans-serif">${{h.issuer_name}}</td>
          <td style="text-align:center">${{h.put_call ? `<span class="badge">${{h.put_call}}</span>` : "正股"}}</td>
          <td><b>${{(h.curr_weight * 100).toFixed(2)}}%</b></td>
          <td style="color:var(--muted)">${{(h.prev_weight * 100).toFixed(2)}}%</td>
          <td>${{fmtPct(h.delta_weight)}}</td>
          <td>${{h.action === "NEW" ? '<span class="pos">NEW</span>' : (h.share_change_pct != null ? fmtPct(h.share_change_pct) : "—")}}</td>
          <td>$${{h.curr_value_m.toLocaleString()}}M</td>
          <td class="${{h.delta_value_m > 0 ? 'pos' : (h.delta_value_m < 0 ? 'neg' : '')}}">${{h.delta_value_m >= 0 ? '+' : ''}}$${{h.delta_value_m.toLocaleString()}}M</td>
        </tr>`).join("") : `<tr><td colspan="10" style="text-align:center;color:var(--muted)">当前筛选条件下无变动记录</td></tr>`;
      }}

      document.getElementById("fund-overview-tbody").innerHTML = funds.length ? funds.map(f => `
        <tr data-fid="${{f.fund_id}}" style="cursor:pointer">
          <td><b>${{f.fund_name}}</b></td>
          <td class="sub">${{f.style}}</td>
          <td class="mono">${{f.report_date || "N/A"}} <span class="sub">vs ${{f.prior_report_date || "—"}}</span></td>
          <td class="mono"><b>$${{f.total_value_m.toLocaleString()}}M</b></td>
          <td class="mono">${{f.qoq_value_change_pct != null ? fmtPct(f.qoq_value_change_pct) : "—"}}</td>
          <td class="mono">${{f.positions_count}}只 / ${{(f.top10_weight * 100).toFixed(1)}}%</td>
          <td class="mono"><span class="pos">+${{f.new_count}}新 / +${{f.add_count}}加</span> · <span class="neg">-${{f.trim_count}}减 / -${{f.exit_count}}清</span></td>
          <td style="font-size:12px;text-align:left;white-space:normal;min-width:220px">${{(f.highlights || []).join(" ｜ ") || "—"}}</td>
        </tr>`).join("") : `<tr><td colspan="8" style="text-align:center;color:var(--muted)">暂无 13F 机构持仓数据</td></tr>`;

      document.getElementById("fund-switcher").innerHTML = funds.map(f =>
        `<button class="btn" data-fid="${{f.fund_id}}">${{f.fund_name.split("·")[0].trim()}}</button>`
      ).join("");
      document.querySelectorAll("#fund-switcher .btn, #fund-overview-tbody tr[data-fid]").forEach(el => {{
        el.addEventListener("click", () => {{ activeFundId = el.dataset.fid; renderFundDetail(); }});
      }});
      document.querySelectorAll("#fund-filter-btns .btn").forEach(b => {{
        b.addEventListener("click", () => {{ activeFundMode = b.dataset.fmode; renderFundDetail(); }});
      }});
      renderFundDetail();

      // Cross-Fund Stock X-Ray Search across all 8 superinvestor funds
      const xrayInput = document.getElementById("fund-xray-search");
      const xrayBox = document.getElementById("fund-xray-result");
      if (xrayInput && xrayBox) {{
        xrayInput.addEventListener("input", e => {{
          const q = e.target.value.trim().toUpperCase();
          if (!q) {{
            xrayBox.style.display = "none";
            xrayBox.innerHTML = "";
            return;
          }}
          const matches = [];
          funds.forEach(f => {{
            (f.holdings || []).forEach(h => {{
              if ((h.ticker || "").toUpperCase().includes(q) || (h.issuer_name || "").toUpperCase().includes(q) || (h.cusip || "").toUpperCase().includes(q)) {{
                matches.push({{ fund_name: f.fund_name, report_date: f.report_date, ...h }});
              }}
            }});
          }});
          xrayBox.style.display = "block";
          if (!matches.length) {{
            xrayBox.innerHTML = `<div class="alloc-item sub">8 大机构重点持仓/变动记录中暂未搜到「${{q}}」。</div>`;
            return;
          }}
          xrayBox.innerHTML = `
            <div class="alloc-item">
              <div style="font-weight:600;margin-bottom:8px">🔎 跨机构个股穿透结果：「${{q}}」（共匹配 ${{matches.length}} 条记录）</div>
              <div class="table-wrap">
                <table>
                  <thead><tr><th>机构基金</th><th>动作</th><th>代码</th><th>公司名称</th><th>最新权重</th><th>权重变动</th><th>持股变动</th><th>最新市值 ($M)</th></tr></thead>
                  <tbody class="mono">
                    ${{matches.map(m => `<tr>
                      <td style="font-family:sans-serif"><b>${{m.fund_name}}</b></td>
                      <td><span class="pill ${{m.action === 'NEW' || m.action === 'ADD' ? 'bull' : (m.action === 'TRIM' || m.action === 'EXIT' ? 'bear' : 'neutral')}}">${{m.action}}</span></td>
                      <td><b>${{m.ticker || m.cusip}}</b></td>
                      <td style="font-family:sans-serif">${{m.issuer_name}}</td>
                      <td>${{(m.curr_weight * 100).toFixed(2)}}%</td>
                      <td>${{fmtPct(m.delta_weight)}}</td>
                      <td>${{m.action === 'NEW' ? '<span class="pos">NEW</span>' : (m.share_change_pct != null ? fmtPct(m.share_change_pct) : '—')}}</td>
                      <td>$${{m.curr_value_m.toLocaleString()}}M</td>
                    </tr>`).join("")}}
                  </tbody>
                </table>
              </div>
            </div>`;
        }});
      }}

      // Render Popular ETF Holdings & Changes
      const etfs = hm.etfs || [];
      let activeEtfSym = etfs.length ? etfs[0].symbol : "";

      function renderEtfDetail() {{
        const e = etfs.find(x => x.symbol === activeEtfSym);
        document.querySelectorAll("#etf-switcher .btn").forEach(b => b.classList.toggle("active", b.dataset.esym === activeEtfSym));
        document.querySelectorAll("#etf-overview-tbody tr").forEach(tr => tr.classList.toggle("highlight-row", tr.dataset.esym === activeEtfSym));
        if (!e || !e.holdings || !e.holdings.length) {{
          document.getElementById("etf-detail-meta").textContent = "暂无该 ETF 持仓快照，请运行 uv run quant holdings --sync。";
          document.getElementById("etf-detail-tbody").innerHTML = `<tr><td colspan="11" style="text-align:center;color:var(--muted)">暂无数据</td></tr>`;
          return;
        }}
        document.getElementById("etf-detail-meta").innerHTML =
          `<b>${{e.symbol}} ${{e.name}}</b> · 快照日期 <b>${{e.snapshot_date}}</b>${{e.prior_snapshot_date ? `（对比 ${{e.prior_snapshot_date}}）` : "（首期基准快照）"}} · Top10 集中度 <b>${{(e.top10_weight * 100).toFixed(1)}}%</b>`;

        const statusBadge = st => {{
          if (st === "NEW") return '<span class="pill bull">🆕 新进</span>';
          if (st === "UP") return '<span class="pill bull">▲ 权重升</span>';
          if (st === "DOWN") return '<span class="pill bear">▼ 权重降</span>';
          if (st === "EXIT") return '<span class="pill bear">🚪 调出</span>';
          if (st === "STEADY") return '<span class="pill neutral">持平</span>';
          return '<span class="pill neutral">基准</span>';
        }};

        document.getElementById("etf-detail-tbody").innerHTML = e.holdings.map(h => {{
          const rkMove = h.rank_change != null && h.rank_change !== 0
            ? ` <span class="${{h.rank_change > 0 ? 'pos' : 'neg'}}">(${{h.rank_change > 0 ? '↑' + h.rank_change : '↓' + Math.abs(h.rank_change)}})</span>`
            : "";
          const bpsFmt = v => v == null ? "—" : `<span class="${{v > 0 ? 'pos' : (v < 0 ? 'neg' : '')}}">${{v >= 0 ? '+' : ''}}${{v.toFixed(1)}} bps</span>`;
          const fTags = (h.fund_signals || []).length
            ? h.fund_signals.map(t => `<span class="badge" style="margin-right:4px">${{t}}</span>`).join("")
            : '<span class="sub">—</span>';
          return `<tr>
            <td style="text-align:center">${{h.rank === 99 ? "OUT" : "#" + h.rank}}${{rkMove}}</td>
            <td style="text-align:center">${{statusBadge(h.status)}}</td>
            <td><b>${{h.holding_symbol}}</b></td>
            <td style="font-family:sans-serif">${{h.holding_name}}</td>
            <td><b>${{(h.weight * 100).toFixed(2)}}%</b></td>
            <td>${{bpsFmt(h.delta_weight_bps)}}</td>
            <td>${{bpsFmt(h.implied_drift_bps)}}</td>
            <td>${{h.ret_1d != null ? fmtPct(h.ret_1d) : "—"}}</td>
            <td>${{h.ret_20d != null ? fmtPct(h.ret_20d) : "—"}}</td>
            <td>${{bpsFmt(h.contrib_20d_bps)}}</td>
            <td style="font-family:sans-serif;text-align:left;white-space:normal;min-width:160px">${{fTags}}</td>
          </tr>`;
        }}).join("");
      }}

      document.getElementById("etf-overview-tbody").innerHTML = etfs.length ? etfs.map(e => `
        <tr data-esym="${{e.symbol}}" style="cursor:pointer">
          <td><b>${{e.symbol}}</b></td>
          <td style="font-family:sans-serif">${{e.name}}</td>
          <td style="font-family:sans-serif;color:var(--muted)">${{e.category}}</td>
          <td>${{e.last_close != null ? e.last_close.toFixed(2) : "—"}}</td>
          <td>${{e.ret_1d != null ? fmtPct(e.ret_1d) : "—"}}</td>
          <td>${{e.ret_5d != null ? fmtPct(e.ret_5d) : "—"}}</td>
          <td>${{e.ret_20d != null ? fmtPct(e.ret_20d) : "—"}}</td>
          <td>${{e.vol_ratio_20d != null ? e.vol_ratio_20d.toFixed(2) + "x" : "—"}}</td>
          <td><b>${{(e.top10_weight * 100).toFixed(1)}}%</b></td>
          <td style="font-family:sans-serif;font-size:12px">${{(e.top_sectors || []).join(" · ") || "—"}}</td>
          <td style="font-family:sans-serif;font-size:12px;text-align:left;white-space:normal;min-width:200px">${{e.change_summary || "—"}}</td>
        </tr>`).join("") : `<tr><td colspan="11" style="text-align:center;color:var(--muted)">暂无热门 ETF 持仓数据</td></tr>`;

      document.getElementById("etf-switcher").innerHTML = etfs.map(e =>
        `<button class="btn" data-esym="${{e.symbol}}">${{e.symbol}}</button>`
      ).join("");
      document.querySelectorAll("#etf-switcher .btn, #etf-overview-tbody tr[data-esym]").forEach(el => {{
        el.addEventListener("click", () => {{ activeEtfSym = el.dataset.esym; renderEtfDetail(); }});
      }});
      renderEtfDetail();
    }}

    // Render Vivid Factors & Historical Win-Rate Studio Tab
    function renderFactorsTab() {{
      const corrAll = DATA.correlations || {{}};
      const tLabels = corrAll.target_labels || {{}};
      const allObj = corrAll.all || {{ targets: [], rows: [] }};
      const availTargets = allObj.targets || [];
      let activeWin = "all";
      let activeTarget = availTargets.includes("^NDX") ? "^NDX" : (availTargets[0] || "");
      let activeHorizon = 60;
      let activeRegFilter = "ALL";

      // 1. Live Factor & Regime Summary KPI Cards
      function topDriverFor(sym) {{
        const obj = corrAll.recent_3y || corrAll.all;
        if (!obj || !obj.targets) return null;
        const tIdx = obj.targets.indexOf(sym);
        if (tIdx < 0) return null;
        let best = null;
        (obj.rows || []).forEach(r => {{
          if (r.key === sym) return;
          const v = r.values[tIdx];
          if (v === null || v === undefined) return;
          if (!best || Math.abs(v) > Math.abs(best.val)) best = {{ factor: r.factor, val: v }};
        }});
        return best;
      }}
      const usTop = topDriverFor("^NDX") || topDriverFor("^GSPC");
      const hkTop = topDriverFor("^HSI");
      const condAll = DATA.conditional || [];
      const uniqRegimes = [];
      const seenReg = new Set();
      condAll.forEach(c => {{
        if (!seenReg.has(c.regime_id)) {{
          seenReg.add(c.regime_id);
          uniqRegimes.push(c);
        }}
      }});
      const activeRegs = uniqRegimes.filter(c => c.is_active_now);
      const shift = corrAll.biggest_shift;

      const verdictCards = [
        {{
          t: "🇺🇸 美股 (纳指) 近3年第一驱动因子",
          v: usTop ? `${{usTop.factor.split(" ")[0]}} (${{usTop.val >= 0 ? "+" : ""}}${{usTop.val.toFixed(2)}})` : "N/A",
          s: usTop ? (usTop.val >= 0 ? "强正相关 · 同向助推主力" : "强负相关 · 反向压制主力") : "需同步行情数据"
        }},
        {{
          t: "🇭🇰 港股 (恒指) 近3年第一驱动因子",
          v: hkTop ? `${{hkTop.factor.split(" ")[0]}} (${{hkTop.val >= 0 ? "+" : ""}}${{hkTop.val.toFixed(2)}})` : "N/A",
          s: hkTop ? (hkTop.val >= 0 ? "强正相关 · 同步联动主力" : "强负相关 · 压制港股估值") : "需同步行情数据"
        }},
        {{
          t: "⚡ 今日实时触发的历史情景",
          v: `${{activeRegs.length}} / ${{uniqRegimes.length}} 个情景正触发`,
          s: activeRegs.length ? activeRegs.map(r => `${{r.symbol}} ${{"·"}} ${{r.short_tag}}`).slice(0, 2).join(" ｜ ") : "当前无特定情景触发"
        }},
        {{
          t: "🔄 近 3 年相关性结构最大变化",
          v: shift ? `${{shift.factor.split(" ")[0]}} → ${{shift.target}}` : "N/A",
          s: shift ? `相关系数 ${{shift.all_val >= 0 ? "+" : ""}}${{shift.all_val.toFixed(2)}} → ${{shift.recent_3y_val >= 0 ? "+" : ""}}${{shift.recent_3y_val.toFixed(2)}} (${{shift.delta >= 0 ? "+" : ""}}${{shift.delta.toFixed(2)}})` : "数据积累中"
        }},
      ];
      document.getElementById("factor-live-verdict").innerHTML = verdictCards.map(c =>
        `<div class="card" style="margin:0;padding:12px 14px"><div class="sub">${{c.t}}</div><div class="kpi-val" style="font-size:17px">${{c.v}}</div><div class="sub">${{c.s}}</div></div>`
      ).join("");

      // 2. Interactive Diverging Impact Bars + Heatmap Matrix
      const tBtnWrap = document.getElementById("factor-target-btns");
      tBtnWrap.innerHTML = availTargets.map(t =>
        `<button class="btn ${{t === activeTarget ? "active" : ""}}" data-ftgt="${{t}}">${{tLabels[t] || t}}</button>`
      ).join("");

      function drawCorrViews() {{
        document.querySelectorAll("[data-cwin]").forEach(b => b.classList.toggle("active", b.dataset.cwin === activeWin));
        document.querySelectorAll("[data-ftgt]").forEach(b => b.classList.toggle("active", b.dataset.ftgt === activeTarget));
        const obj = corrAll[activeWin];
        const barsDiv = document.getElementById("factor-diverging-bars");
        const tbl = document.getElementById("corr-table");

        if (!obj || !obj.rows || !obj.rows.length) {{
          barsDiv.innerHTML = `<div class="sub">请先运行 uv run quant watch --sync 同步宏观与指数数据。</div>`;
          tbl.innerHTML = `<tr><td style="text-align:center;color:var(--muted)">暂无数据</td></tr>`;
          return;
        }}

        // Diverging bars for activeTarget sorted by |r|
        const tIdx = obj.targets.indexOf(activeTarget);
        const items = obj.rows
          .filter(r => r.key !== activeTarget && tIdx >= 0 && r.values[tIdx] !== null)
          .map(r => ({{ ...r, val: r.values[tIdx] }}))
          .sort((a, b) => Math.abs(b.val) - Math.abs(a.val));

        barsDiv.innerHTML = items.length ? items.map(it => {{
          const v = it.val;
          const pct = Math.min(50, Math.abs(v) * 50);
          const left = v >= 0 ? 50 : (50 - pct);
          const color = v >= 0 ? "var(--ok)" : "var(--err)";
          const strength = Math.abs(v) >= 0.6 ? "强驱动" : (Math.abs(v) >= 0.35 ? "中等驱动" : "弱关联");
          const dirLabel = v >= 0 ? "正相关" : "负相关";
          return `
            <div class="div-bar-row">
              <div>
                <div style="font-weight:600;font-size:13px">${{it.factor}}</div>
                <div class="sub" style="font-size:11.5px">${{it.category}} · ${{strength}} (${{dirLabel}})</div>
              </div>
              <div>
                <div class="div-bar-track" title="${{it.explain}}">
                  <div class="div-bar-zero"></div>
                  <div class="div-bar-fill" style="left:${{left.toFixed(1)}}%;width:${{pct.toFixed(1)}}%;background:${{color}}"></div>
                </div>
                <div class="sub" style="font-size:11.5px;margin-top:3px">${{it.explain}}</div>
              </div>
              <div class="mono ${{v >= 0 ? 'pos' : 'neg'}}" style="text-align:right;font-weight:700;font-size:14px">${{v >= 0 ? "+" : ""}}${{v.toFixed(3)}}</div>
            </div>`;
        }}).join("") : `<div class="sub">暂无可计算因子</div>`;

        // Heatmap table
        tbl.innerHTML = `
          <thead><tr>
            <th>驱动因子</th><th>类别</th>${{obj.targets.map(t => `<th style="text-align:center">${{tLabels[t] || t}}<br><span class="sub mono">${{t}}</span></th>`).join("")}}
          </tr></thead>
          <tbody>
            ${{obj.rows.map(r => `<tr>
              <td style="font-family:sans-serif" title="${{r.explain || ''}}"><b>${{r.factor}}</b></td>
              <td style="font-family:sans-serif;color:var(--muted)">${{r.category || "—"}}</td>
              ${{r.values.map(v => {{
                if (v === null) return `<td style="text-align:center;color:var(--muted)">N/A</td>`;
                const bg = v >= 0 ? `rgba(5,150,105,${{Math.min(0.48, Math.abs(v)*0.58).toFixed(2)}})` : `rgba(220,38,38,${{Math.min(0.48, Math.abs(v)*0.58).toFixed(2)}})`;
                return `<td style="text-align:center;font-weight:600;background:${{bg}}">${{v >= 0 ? "+" : ""}}${{v.toFixed(3)}}</td>`;
              }}).join("")}}
            </tr>`).join("")}}
          </tbody>`;
      }}
      document.querySelectorAll("[data-cwin]").forEach(b => b.addEventListener("click", () => {{ activeWin = b.dataset.cwin; drawCorrViews(); }}));
      document.querySelectorAll("[data-ftgt]").forEach(b => b.addEventListener("click", () => {{ activeTarget = b.dataset.ftgt; drawCorrViews(); }}));
      drawCorrViews();

      // 3. Vivid Win-Rate & Distribution Visual Cards + Detail Table
      function drawWinRateStudio() {{
        document.querySelectorAll("[data-hor]").forEach(b => b.classList.toggle("active", Number(b.dataset.hor) === activeHorizon));
        document.querySelectorAll("[data-rflt]").forEach(b => b.classList.toggle("active", b.dataset.rflt === activeRegFilter));

        let cards = condAll.filter(c => Number(c.horizon_days) === activeHorizon);
        if (activeRegFilter === "ACTIVE") cards = cards.filter(c => c.is_active_now);
        else if (activeRegFilter === "DRAWDOWN") cards = cards.filter(c => c.regime_type === "DRAWDOWN");
        // Show currently active regimes first, then highest win rate
        cards.sort((a, b) => (b.is_active_now - a.is_active_now) || (b.win_rate - a.win_rate));

        const cardWrap = document.getElementById("cond-cards");
        if (!cards.length) {{
          cardWrap.innerHTML = `<div class="sub" style="padding:12px">当前筛选条件下暂无匹配情景（可切换「全部情景」查看全部 8 大历史情景）。</div>`;
        }} else {{
          // Shared scale for P25..P75 visual range track (e.g., -25% to +35%)
          const loBound = -25.0;
          const hiBound = 35.0;
          const toPos = x => Math.max(2, Math.min(98, ((x - loBound) / (hiBound - loBound)) * 100));
          const zeroPos = toPos(0);

          cardWrap.innerHTML = cards.map(c => {{
            const wrColor = c.win_rate >= 65 ? "var(--ok)" : (c.win_rate >= 50 ? "var(--warn)" : "var(--err)");
            const medColor = c.median >= 0 ? "var(--ok)" : "var(--err)";
            const p25Pos = toPos(c.p25);
            const p75Pos = toPos(c.p75);
            const medPos = toPos(c.median);
            const typeBadge = c.regime_type === "BULL"
              ? '<span class="pill bull">顺势多头</span>'
              : (c.regime_type === "MACRO" ? '<span class="pill neutral">宏观约束</span>' : '<span class="pill bear">深度回撤</span>');
            const liveBadge = c.is_active_now
              ? '<span class="pill" style="background:var(--primary);color:#fff">⚡ 当前正触发</span>'
              : '<span class="pill neutral">未触发</span>';
            return `
              <div class="regime-card ${{c.is_active_now ? 'active-now' : ''}}">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px">
                  <div><b>${{c.name}}</b> <span class="sub">· ${{c.short_tag}}</span></div>
                  <div style="display:flex;gap:4px">${{typeBadge}}${{liveBadge}}</div>
                </div>
                <div class="sub" style="font-size:12px;margin-bottom:10px">条件：${{c.rule}}</div>
                <div style="display:flex;justify-content:space-between;align-items:baseline">
                  <span class="sub">未来 ${{c.horizon}} 历史胜率（样本 ${{c.samples}} 天）</span>
                  <span class="mono" style="font-size:19px;font-weight:700;color:${{wrColor}}">${{c.win_rate.toFixed(1)}}%</span>
                </div>
                <div class="win-track">
                  <div class="win-fill" style="width:${{Math.min(100, c.win_rate).toFixed(1)}}%;background:${{wrColor}}"></div>
                  <div class="win-midline" title="50% 基准线"></div>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:12px;margin-top:8px">
                  <span>中位数 <b class="mono" style="color:${{medColor}}">${{c.median >= 0 ? "+" : ""}}${{c.median.toFixed(2)}}%</b></span>
                  <span class="sub">P25 <b class="mono">${{c.p25 >= 0 ? "+" : ""}}${{c.p25.toFixed(1)}}%</b> ～ P75 <b class="mono">${{c.p75 >= 0 ? "+" : ""}}${{c.p75.toFixed(1)}}%</b></span>
                  <span class="sub">盈亏比 <b class="mono">${{c.payoff_ratio != null ? c.payoff_ratio.toFixed(2) + "x" : "—"}}</b></span>
                </div>
                <div class="range-track" title="竖线为 0%，蓝条为 P25–P75 区间，圆点为中位数">
                  <div class="range-zero" style="left:${{zeroPos.toFixed(1)}}%"></div>
                  <div class="range-span" style="left:${{p25Pos.toFixed(1)}}%;width:${{Math.max(2, p75Pos - p25Pos).toFixed(1)}}%"></div>
                  <div class="range-dot" style="left:${{medPos.toFixed(1)}}%;background:${{medColor}}"></div>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:10.5px;color:var(--muted)" class="mono">
                  <span>-25%</span><span>0%</span><span>+35%</span>
                </div>
              </div>`;
          }}).join("");
        }}

        // Full details table with inline mini win-rate bars
        let tblRows = [...condAll];
        if (activeRegFilter === "ACTIVE") tblRows = tblRows.filter(c => c.is_active_now);
        else if (activeRegFilter === "DRAWDOWN") tblRows = tblRows.filter(c => c.regime_type === "DRAWDOWN");

        document.getElementById("cond-tbody").innerHTML = tblRows.length ? tblRows.map(c => {{
          const wrColor = c.win_rate >= 65 ? "var(--ok)" : (c.win_rate >= 50 ? "var(--warn)" : "var(--err)");
          return `<tr class="${{c.is_active_now ? 'highlight-row' : ''}}">
            <td style="text-align:center">${{c.is_active_now ? '<span class="pill" style="background:var(--primary);color:#fff">⚡ 触发中</span>' : '<span class="sub">—</span>'}}</td>
            <td style="font-family:sans-serif"><b>${{c.name}}</b></td>
            <td style="font-family:sans-serif;text-align:left;white-space:normal;min-width:210px"><b>${{c.short_tag}}</b> · <span class="sub">${{c.rule}}</span></td>
            <td style="text-align:center">${{c.horizon}}</td>
            <td>${{c.samples}}</td>
            <td>
              <div style="display:flex;align-items:center;gap:6px;justify-content:flex-end">
                <div style="width:52px;height:7px;background:rgba(148,163,184,0.22);border-radius:4px;overflow:hidden">
                  <div style="width:${{Math.min(100, c.win_rate).toFixed(0)}}%;height:100%;background:${{wrColor}}"></div>
                </div>
                <b style="color:${{wrColor}}">${{c.win_rate.toFixed(1)}}%</b>
              </div>
            </td>
            <td class="${{c.median >= 0 ? 'pos' : 'neg'}}"><b>${{c.median >= 0 ? '+' : ''}}${{c.median.toFixed(2)}}%</b></td>
            <td class="${{c.p25 >= 0 ? 'pos' : 'neg'}}">${{c.p25 >= 0 ? '+' : ''}}${{c.p25.toFixed(2)}}%</td>
            <td class="${{c.p75 >= 0 ? 'pos' : 'neg'}}">${{c.p75 >= 0 ? '+' : ''}}${{c.p75.toFixed(2)}}%</td>
            <td>${{c.payoff_ratio != null ? c.payoff_ratio.toFixed(2) + "x" : "—"}}</td>
          </tr>`;
        }}).join("") : `<tr><td colspan="10" style="text-align:center;color:var(--muted)">暂无足够历史样本</td></tr>`;
      }}

      document.querySelectorAll("[data-hor]").forEach(b => b.addEventListener("click", () => {{ activeHorizon = Number(b.dataset.hor); drawWinRateStudio(); }}));
      document.querySelectorAll("[data-rflt]").forEach(b => b.addEventListener("click", () => {{ activeRegFilter = b.dataset.rflt; drawWinRateStudio(); }}));
      drawWinRateStudio();
    }}

    // Render System Data Health, Export & Archives Tab
    function renderArchivesTab() {{
      const health = DATA.data_health || [];
      const hWrap = document.getElementById("health-cards");
      if (hWrap) {{
        hWrap.innerHTML = health.map(h => `
          <div class="card" style="margin:0;padding:12px 14px">
            <div style="display:flex;justify-content:space-between;align-items:center">
              <span class="sub">${{h.name}}</span>
              <span class="pill ${{h.status === 'OK' ? 'bull' : 'bear'}}">${{h.status === 'OK' ? '正常' : '待同步'}}</span>
            </div>
            <div class="kpi-val" style="font-size:18px">${{h.count}}</div>
            <div class="sub mono">最新日期: ${{h.latest}}</div>
            <div class="sub" style="font-size:11.5px">${{h.detail}}</div>
          </div>`).join("");
      }}

      const expBtn = document.getElementById("export-json-btn");
      if (expBtn) {{
        expBtn.addEventListener("click", () => {{
          const blob = new Blob([JSON.stringify(DATA, null, 2)], {{ type: "application/json" }});
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = `quant_mvp_snapshot_${{DATA.latest_bar_date || "latest"}}.json`;
          document.body.appendChild(a);
          a.click();
          a.remove();
          URL.revokeObjectURL(url);
        }});
      }}

      const list = DATA.archives || [];
      document.getElementById("archive-tbody").innerHTML = list.length ? list.map(it => `<tr>
        <td><span class="badge">${{it.type}}</span></td>
        <td class="mono">${{it.name}}</td>
        <td><a href="${{it.href}}" target="_blank">打开文件 →</a></td>
        <td>${{it.secondary_href ? `<a href="${{it.secondary_href}}" target="_blank">summary.md</a>` : "—"}}</td>
      </tr>`).join("") : `<tr><td colspan="4" style="text-align:center;color:var(--muted)">在线版仅展示单页门户；本地运行 uv run quant compare / validate 后此处自动归档</td></tr>`;
    }}

    // Render Federal Reserve FOMC, US Macro & Four Earnings Seasons Tab
    function renderMacroTab() {{
      const mm = DATA.macro_monitor || {{}};
      const fomc = mm.fomc || {{}};
      const inf = mm.inflation || {{}};
      const lab = mm.labor_economy || {{}};
      const mkt = mm.market_macro || {{}};
      const ee = DATA.events_earnings || {{}};
      const fw = ee.fomc_window || {{}};
      const es = ee.earnings_season || {{}};
      const f = (v, s = "", sign = false) => (v == null ? "N/A" : `${{sign && v > 0 ? "+" : ""}}${{Number(v).toFixed(2)}}${{s}}`);

      const rateStr = (fomc.fed_target_low != null && fomc.fed_target_high != null)
        ? `${{fomc.fed_target_low.toFixed(2)}}% – ${{fomc.fed_target_high.toFixed(2)}}%` : "N/A";
      const sepTag = fomc.next_has_sep ? " · SEP" : "";
      const nextStocks = (ee.stocks || []).filter(s => s.days_until != null).slice(0, 2);
      const nextGlobal = (ee.global_events || []).filter(g => g.severity === "HIGH").slice(0, 2);
      const nextClash = (ee.high_vol_weeks || [])[0];
      const globalPills = nextGlobal.map(g =>
        `<span class="badge mono" style="border-color:var(--warn)">${{g.title.split("（")[0].split("(")[0].slice(0, 14)}} (<b>T-${{g.days_until}}天</b>)</span>`
      ).join("");
      const stockPills = nextStocks.map(s =>
        `<span class="badge mono" style="border-color:var(--primary)">📈 ${{s.symbol}} ${{s.next_earnings_date.slice(5)}} (<b>T-${{s.days_until}}天</b>)</span>`
      ).join("");
      const clashPill = nextClash
        ? `<span class="pill bear mono" style="cursor:pointer" onclick="activateTab('macro', true, 'radar')">🔥 下个高波动共振周 ${{nextClash.week_start.slice(5)}} (${{nextClash.catalyst_count}}催化 · T-${{nextClash.days_until}}天)</span>`
        : "";
      const jpyBanner = mkt.usdjpy_level != null
        ? ` · USDJPY ${{mkt.usdjpy_level.toFixed(2)}}${{mkt.carry_unwind_state === "ALERT" ? " 🔴套息警报" : (mkt.carry_unwind_state === "CAUTION" ? " 🟠关注" : "")}}`
        : "";
      const winBadgeCls = ee.market_window_state === "DUAL_GAP" ? "neutral" : (ee.market_window_state === "DUAL_ACTIVE" ? "bear" : "bull");

      document.getElementById("fomc-banner").innerHTML = `
        <div style="display:flex;flex-direction:column;gap:8px;font-size:13px">
          <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px">
            <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px">
              <span class="pill ${{winBadgeCls}}">${{ee.market_window_label || "事件窗口监测"}}</span>
              <span><b>🏛️ 下次 FOMC：</b><span class="mono">${{fw.next_decision_date || fomc.next_decision_date || "N/A"}}</span>（<b>T-${{fw.days_until_decision ?? fomc.days_until_next ?? "N/A"}}天</b>${{sepTag}} · 利率 <span class="mono">${{rateStr}}</span>）</span>
            </div>
            <div class="sub mono">CPI ${{f(inf.cpi_yoy, "%")}} · PCE ${{f(inf.core_pce_yoy, "%")}} · 10Y ${{f(mkt.tnx_yield, "%")}} · DXY ${{f(mkt.dxy_level)}} · VIX ${{f(mkt.vix_level)}}${{jpyBanner}}</div>
          </div>
          <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px">
            <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center">
              ${{clashPill}}
              ${{globalPills}}
              ${{stockPills}}
            </div>
            <button class="btn" id="jump-events-btn" style="padding:3px 9px;font-size:12px">查看全球事件与共振周全历 →</button>
          </div>
        </div>`;

      const jumpBtn = document.getElementById("jump-events-btn");
      if (jumpBtn) {{
        jumpBtn.addEventListener("click", () => activateTab("macro", true, "radar"));
      }}

      // Events Countdown & Blackout Center (Tab 2 Top)
      document.getElementById("window-state-pill").innerHTML = `<span class="pill ${{winBadgeCls}}" style="font-size:12.5px;padding:4px 10px">${{ee.market_window_label || "N/A"}}</span>`;
      document.getElementById("window-state-note").textContent = ee.market_window_note || "";

      const firstEv = (ee.upcoming_events || [])[0];
      const evKpis = [
        {{
          t: "📊 四大财报季 / 空窗期状态",
          v: es.is_gap ? `📭 空窗期 (剩 ${{es.days_until_next_season ?? "N/A"}} 天)` : `🔥 财报季 (剩 ${{es.days_remaining ?? "N/A"}} 天)`,
          s: es.is_gap ? `下季: ${{es.next_season_label || "N/A"}} (${{es.next_season_start || "N/A"}})` : `${{es.current_label || ""}} (${{es.current_start}} → ${{es.current_end}})`
        }},
        {{
          t: "🏛️ FOMC 议息与静默期状态",
          v: fw.is_gap ? `📭 议息空窗 (T-${{fw.days_until_decision ?? "N/A"}}天)` : (fw.is_blackout ? `🔇 静默/议息 (T-${{fw.days_until_decision ?? "N/A"}}天)` : `⏰ 临近静默 (T-${{fw.days_until_decision ?? "N/A"}}天)`),
          s: `决议 ${{fw.next_decision_date || "N/A"}} · 静默期 ${{fw.blackout_start || "N/A"}} → ${{fw.blackout_end || "N/A"}}`
        }},
        {{
          t: "🔥 重点龙头财报密度",
          v: `7天内 ${{ee.upcoming_7d_count ?? 0}} 家 · 21天内 ${{ee.upcoming_21d_count ?? 0}} 家`,
          s: `共监测 ${{(ee.stocks || []).length}} 只美/港股核心龙头财报排期`
        }},
        {{
          t: "⚡ 下一个打破空窗的重磅节点",
          v: firstEv ? `T-${{firstEv.days_until}} 天 (${{firstEv.event_date}})` : "暂无排期",
          s: firstEv ? firstEv.title : "请先同步财报日历"
        }},
      ];
      document.getElementById("events-kpi-cards").innerHTML = evKpis.map(c =>
        `<div class="card" style="margin:0;padding:12px 14px"><div class="sub">${{c.t}}</div><div class="kpi-val" style="font-size:17px">${{c.v}}</div><div class="sub">${{c.s}}</div></div>`
      ).join("");

      const evList = ee.upcoming_events || [];
      const clashWeeks = ee.high_vol_weeks || [];
      const hvWrap = document.getElementById("high-vol-weeks-box");
      if (hvWrap) {{
        hvWrap.innerHTML = clashWeeks.length ? `
          <div style="font-weight:600;font-size:13px;margin-bottom:8px">🔥 未来高波动事件共振周预警（单周 ≥ 2 项一级宏观/央行/四巫日/龙头财报撞车）</div>
          <div class="alloc-grid" style="grid-template-columns:repeat(auto-fit,minmax(300px,1fr));margin-bottom:0">
            ${{clashWeeks.slice(0, 6).map(cw => {{
              const isExt = cw.risk_level === "EXTREME";
              const bdr = isExt ? "var(--err)" : "var(--warn)";
              const chips = (cw.events || []).map(x => `<span class="badge" style="margin:2px 4px 2px 0">${{x}}</span>`).join("");
              return `<div class="alloc-item" style="border-left:3px solid ${{bdr}}">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px">
                  <span class="pill ${{isExt ? 'bear' : 'neutral'}}">${{cw.risk_label}}</span>
                  <span class="mono sub"><b>T-${{cw.days_until}}天</b> · ${{cw.week_start}} ~ ${{cw.week_end.slice(5)}}</span>
                </div>
                <div style="display:flex;flex-wrap:wrap;margin:4px 0">${{chips}}</div>
                <div class="sub" style="font-size:11.5px">${{cw.summary}}</div>
              </div>`;
            }}).join("")}}
          </div>` : "";
      }}

      document.getElementById("upcoming-events-list").innerHTML = evList.length
        ? evList.slice(0, 12).map(ev => {{
            const border = ev.severity === "HIGH"
              ? "var(--err)"
              : (ev.days_until <= 7 ? "var(--warn)" : "var(--primary)");
            return `<li style="border-left:3px solid ${{border}};display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px">
              <span><span class="pill ${{ev.days_until <= 7 ? 'bear' : (ev.days_until <= 21 ? 'bull' : 'neutral')}} mono">T-${{ev.days_until}}天</span> <b class="mono">${{ev.event_date}}</b> · <b>${{ev.title}}</b></span>
              <span class="sub">${{ev.detail}}</span>
            </li>`;
          }}).join("")
        : `<li>暂无即将发布的事件排期。</li>`;

      // Render 2027 7-Category Global Events Full Calendar with Filter Buttons
      const allGlobalEvs = ee.global_events || [];
      let activeGeCat = "ALL";
      function renderGlobalEventsTable() {{
        document.querySelectorAll("#global-event-filters .btn").forEach(b => b.classList.toggle("active", b.dataset.gecat === activeGeCat));
        let rows = [...allGlobalEvs];
        if (activeGeCat === "HIGH_ONLY") rows = rows.filter(r => r.severity === "HIGH");
        else if (activeGeCat !== "ALL") rows = rows.filter(r => r.category === activeGeCat);

        const tbody = document.getElementById("global-events-tbody");
        if (!tbody) return;
        tbody.innerHTML = rows.length ? rows.map(r => {{
          const dtRange = r.end_date && r.end_date !== r.event_date ? `${{r.event_date}} ~ ${{r.end_date.slice(5)}}` : r.event_date;
          const cdBadge = r.is_ongoing
            ? '<span class="pill bear">🔥 进行中</span>'
            : `<span class="pill ${{r.days_until <= 14 ? 'bear' : (r.days_until <= 45 ? 'bull' : 'neutral')}} mono">T-${{r.days_until}}天</span>`;
          const sevBadge = r.severity === "HIGH"
            ? '<span class="pill bear">HIGH</span>'
            : (r.severity === "MEDIUM" ? '<span class="pill neutral">MED</span>' : '<span class="sub">INFO</span>');
          const mktTag = r.market_impact === "ALL" ? "美+港" : (r.market_impact === "US" ? "美股" : "港股");
          return `<tr>
            <td style="text-align:center">${{cdBadge}}</td>
            <td class="mono"><b>${{dtRange}}</b></td>
            <td><span class="badge">${{r.category_label}}</span></td>
            <td style="text-align:center">${{mktTag}}</td>
            <td style="text-align:center">${{sevBadge}}</td>
            <td style="text-align:left;white-space:normal;min-width:210px"><b>${{r.title}}</b></td>
            <td style="text-align:left;white-space:normal;min-width:260px;color:var(--muted);font-size:12px">${{r.detail}}</td>
          </tr>`;
        }}).join("") : `<tr><td colspan="7" style="text-align:center;color:var(--muted)">当前类别下暂无后续事件</td></tr>`;
      }}
      document.querySelectorAll("#global-event-filters .btn").forEach(b => {{
        b.addEventListener("click", () => {{ activeGeCat = b.dataset.gecat; renderGlobalEventsTable(); }});
      }});
      renderGlobalEventsTable();

      // Render 2027 Top-3 Risk Radar (Tab 2)
      const rr = DATA.risk_radar_2027 || {{}};
      const lvlCls = l => l === "HIGH" ? "bear" : (l === "ELEVATED" ? "neutral" : "bull");
      const lvlColor = l => l === "HIGH" ? "var(--err)" : (l === "ELEVATED" ? "var(--warn)" : "var(--ok)");
      document.getElementById("radar-overall-badge").innerHTML = rr.overall_label
        ? `<span class="pill ${{lvlCls(rr.overall_level)}}" style="font-size:12.5px;padding:4px 10px">综合风险：${{rr.overall_label}} (${{rr.overall_score}}/100)</span>`
        : "";

      const pillars = rr.pillars || [];
      document.getElementById("radar-pillars-grid").innerHTML = pillars.map(p => {{
        const c = lvlColor(p.level);
        const mHtml = (p.metrics || []).map(m => {{
          const dot = m.status === "HIGH" ? "🔴" : (m.status === "ELEVATED" ? "🟠" : "🟢");
          return `<div style="display:flex;justify-content:space-between;gap:8px;padding:4px 0;border-bottom:1px solid var(--border);font-size:12px">
            <span class="sub">${{dot}} ${{m.label}}</span>
            <span class="mono" style="font-weight:600" title="${{m.note}}">${{m.value}}</span>
          </div>`;
        }}).join("");
        const trigHtml = (p.triggers || []).length
          ? `<div style="margin-top:8px;font-size:12px;color:${{c}}"><b>⚡ 当前触发：</b>${{p.triggers.slice(0, 2).join("；")}}</div>`
          : `<div class="sub" style="margin-top:8px;font-size:12px">✅ 当前暂未触发高危预警阈值</div>`;
        return `
          <div class="regime-card" style="border-top:3px solid ${{c}}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px">
              <div style="font-weight:700;font-size:13.5px">${{p.title}}</div>
              <span class="pill ${{lvlCls(p.level)}} mono">${{p.level_label}} · ${{p.score}}</span>
            </div>
            <div class="win-track" style="margin:6px 0 10px">
              <div class="win-fill" style="width:${{p.score}}%;background:${{c}}"></div>
            </div>
            <div style="font-size:12.5px;margin-bottom:8px">${{p.headline}}</div>
            ${{mHtml}}
            ${{trigHtml}}
            <div class="sub" style="margin-top:6px;font-size:11.5px">👁️ 盯盘要点：${{p.watch_focus}}</div>
          </div>`;
      }}).join("");

      const capRows = rr.capex_rows || [];
      if (rr.total_latest_capex_b) {{
        document.getElementById("radar-capex-title").textContent =
          `🖥️ 五大云厂商季度 AI 资本开支 (CapEx) 追踪（最近单季合计 $${{rr.total_latest_capex_b.toFixed(1)}}B · 年化 $${{rr.annualized_capex_b.toFixed(0)}}B）`;
      }}
      document.getElementById("radar-capex-tbody").innerHTML = capRows.length ? capRows.map(c => `<tr>
        <td style="font-family:sans-serif"><b>${{c.symbol}}</b> <span class="sub">${{c.name}}</span></td>
        <td>${{c.latest_quarter}}</td>
        <td><b>$${{c.latest_capex_b.toFixed(2)}}B</b></td>
        <td style="color:var(--muted)">${{c.prior_capex_b != null ? '$' + c.prior_capex_b.toFixed(2) + 'B' : '—'}}</td>
        <td>${{c.qoq_pct != null ? fmtPct(c.qoq_pct) : '—'}}</td>
        <td>${{c.yoy_pct != null ? fmtPct(c.yoy_pct) : '—'}}</td>
        <td>${{c.capex_to_rev != null ? (c.capex_to_rev * 100).toFixed(1) + '%' : '—'}}</td>
        <td style="text-align:center"><span class="pill ${{c.status === 'DECEL' ? 'bear' : (c.status === 'ACCEL' ? 'bull' : 'neutral')}}">${{c.status_label}}</span></td>
      </tr>`).join("") : `<tr><td colspan="8" style="text-align:center;color:var(--muted)">暂无云厂 CapEx 数据（运行 uv run quant radar --sync 拉取）</td></tr>`;

      const chips = rr.chip_chain || [];
      document.getElementById("radar-chip-chain").innerHTML = chips.length ? `
        <div style="font-weight:600;font-size:12.5px;margin-bottom:6px">🔌 芯片与存储链条实时温度计（20日涨跌 / 相对标普超额 / MA200 状态）</div>
        <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px">
          ${{chips.map(ch => {{
            const v = ch.ret_20d || 0;
            const bg = v >= 0 ? `rgba(5,150,105,${{Math.min(0.32, 0.08 + Math.abs(v)*1.2).toFixed(2)}})` : `rgba(220,38,38,${{Math.min(0.32, 0.08 + Math.abs(v)*1.2).toFixed(2)}})`;
            return `<div style="padding:8px 10px;border-radius:8px;border:1px solid var(--border);background:${{bg}}">
              <div style="display:flex;justify-content:space-between;font-weight:700" class="mono"><span>${{ch.symbol}}</span><span>${{ch.above_ma200 === false ? '⚠️破200' : '✓多头'}}</span></div>
              <div class="mono" style="font-size:13.5px;margin:2px 0">20日 ${{fmtPct(ch.ret_20d)}}</div>
              <div class="sub mono" style="font-size:11px">相对标普 ${{ch.rel_sp500_20d != null ? (ch.rel_sp500_20d >= 0 ? '+' : '') + (ch.rel_sp500_20d*100).toFixed(1) + '%' : '—'}}</div>
            </div>`;
          }}).join("")}}
        </div>` : "";

      const mls = rr.milestones || [];
      document.getElementById("radar-milestones-tbody").innerHTML = mls.length ? mls.map(m => `<tr>
        <td class="mono" style="text-align:center"><span class="pill ${{m.days_until <= 14 ? 'bear' : (m.days_until <= 35 ? 'bull' : 'neutral')}}">T-${{m.days_until}}天</span></td>
        <td class="mono"><b>${{m.event_date}}</b></td>
        <td style="text-align:center"><span class="badge">${{m.pillar_label}}</span></td>
        <td><b>${{m.title}}</b></td>
        <td style="text-align:left;white-space:normal;min-width:220px;color:var(--muted);font-size:12px">${{m.detail}}</td>
      </tr>`).join("") : `<tr><td colspan="5" style="text-align:center;color:var(--muted)">暂无排期</td></tr>`;

      // Four Seasons + Four Gaps Rolling Table
      const sched = es.schedule || [];
      document.getElementById("seasons-tbody").innerHTML = sched.length ? sched.map(w => {{
        const curBadge = w.is_current
          ? (w.kind === "GAP" ? '<span class="pill neutral">◀ 当前所处 (空窗期)</span>' : '<span class="pill bear">◀ 当前所处 (财报季)</span>')
          : '<span class="sub">后续排期</span>';
        const kindBadge = w.kind === "GAP"
          ? '<span class="pill neutral">📭 空窗期</span>'
          : '<span class="pill bull">🔥 财报季</span>';
        const cdStr = w.is_current
          ? `距结束 <b>${{w.days_until_end}} 天</b>`
          : (w.days_until_start >= 0 ? `<b>T-${{w.days_until_start}} 天</b>后开启` : "已结束");
        return `<tr class="${{w.is_current ? 'highlight-row' : ''}}">
          <td style="text-align:center">${{curBadge}}</td>
          <td style="text-align:center">${{kindBadge}}</td>
          <td><b>${{w.label}}</b></td>
          <td class="mono">${{w.start_date}} → ${{w.end_date}}</td>
          <td class="mono">${{w.duration_days}} 天</td>
          <td class="mono">${{cdStr}}</td>
          <td style="text-align:left;white-space:normal;min-width:220px;color:var(--muted);font-size:12px">${{w.note}}</td>
        </tr>`;
      }}).join("") : `<tr><td colspan="7" style="text-align:center;color:var(--muted)">暂无财报季排期</td></tr>`;

      // Priority Stocks Earnings Calendar with Filters
      let erFilter = "ALL";
      function renderEarningsTable() {{
        document.querySelectorAll("#earnings-filter-btns .btn").forEach(b => b.classList.toggle("active", b.dataset.eflt === erFilter));
        let rows = [...(ee.stocks || [])];
        if (erFilter === "US") rows = rows.filter(r => r.market === "US");
        else if (erFilter === "HK") rows = rows.filter(r => r.market === "HK");
        else if (erFilter === "SOON30") rows = rows.filter(r => r.days_until != null && r.days_until <= 30);
        else if (erFilter === "P1") rows = rows.filter(r => r.priority === 1);

        document.getElementById("earnings-tbody").innerHTML = rows.length ? rows.map(r => {{
          const pillCls = r.countdown_status === "THIS_WEEK" ? "bear" : (r.countdown_status === "UPCOMING_21D" ? "bull" : "neutral");
          const surpHtml = r.last_surprise_pct == null
            ? "—"
            : `<span class="${{r.last_surprise_pct >= 0 ? 'pos' : 'neg'}}">${{r.last_surprise_pct >= 0 ? 'Beat +' : 'Miss '}}${{r.last_surprise_pct.toFixed(1)}}%</span>`;
          return `<tr>
            <td style="text-align:center"><span class="pill ${{pillCls}}">${{r.countdown_label}}</span></td>
            <td><b>${{r.next_earnings_date || "待定"}}</b></td>
            <td style="font-family:sans-serif;color:var(--muted)">${{r.season_tag || "—"}}</td>
            <td><b>${{r.symbol}}</b></td>
            <td style="font-family:sans-serif">${{r.name}}</td>
            <td style="font-family:sans-serif;text-align:center">${{r.market}} · ${{r.sector}}</td>
            <td>${{r.eps_estimate != null ? r.eps_estimate.toFixed(2) : "—"}}</td>
            <td>${{surpHtml}}</td>
            <td style="color:var(--muted)">${{r.last_report_date || "—"}}</td>
            <td>${{r.ret_5d != null ? fmtPct(r.ret_5d) : "—"}}</td>
            <td>${{r.ret_20d != null ? fmtPct(r.ret_20d) : "—"}}</td>
          </tr>`;
        }}).join("") : `<tr><td colspan="11" style="text-align:center;color:var(--muted)">当前筛选条件下无财报记录</td></tr>`;
      }}
      document.querySelectorAll("#earnings-filter-btns .btn").forEach(b => {{
        b.addEventListener("click", () => {{ erFilter = b.dataset.eflt; renderEarningsTable(); }});
      }});
      renderEarningsTable();

      // Render Guidance + Management Demand & Gross Margin Commentary (Tab 2)
      const sg = DATA.sec_guidance || {{}};
      const gRows = sg.guidance_rows || [];
      const gKpis = [
        {{ t: "🚀 指引强上修公司数", v: `${{sg.beat_raise_count ?? 0}} 家`, s: "近30日机构上修显著多于下修 (Beat & Raise)" }},
        {{ t: "📉 指引下修承压公司数", v: `${{sg.cut_count ?? 0}} 家`, s: "近30日机构一致预期下调，需警惕估值回吐" }},
        {{ t: "📄 含 SEC 8-K 业绩原文", v: `${{gRows.filter(r => r.guidance_excerpt || r.demand_excerpt || r.margin_excerpt).length}} 家`, s: "自动抽取官方业绩发布稿中的指引/需求/毛利率原句" }},
        {{ t: "💎 监测平均毛利率", v: (() => {{ const gms = gRows.map(r => r.gross_margin).filter(v => v != null); return gms.length ? ((gms.reduce((a,b)=>a+b,0)/gms.length)*100).toFixed(1) + "%" : "N/A"; }})(), s: "美/港股核心龙头最新财报毛利率均值" }},
      ];
      document.getElementById("guidance-kpis").innerHTML = gKpis.map(c =>
        `<div class="card" style="margin:0;padding:12px 14px"><div class="sub">${{c.t}}</div><div class="kpi-val" style="font-size:17px">${{c.v}}</div><div class="sub">${{c.s}}</div></div>`
      ).join("");

      let gFilter = "ALL";
      function renderGuidanceTable() {{
        document.querySelectorAll("#guidance-filter-btns .btn").forEach(b => b.classList.toggle("active", b.dataset.gflt === gFilter));
        let rows = [...gRows];
        if (gFilter === "BEAT_RAISE") rows = rows.filter(r => r.revision_status === "BEAT_RAISE");
        else if (gFilter === "DOWN") rows = rows.filter(r => r.revision_status === "DOWN");
        else if (gFilter === "QUOTES") rows = rows.filter(r => r.guidance_excerpt || r.demand_excerpt || r.margin_excerpt);
        else if (gFilter === "US") rows = rows.filter(r => r.market === "US");
        else if (gFilter === "HK") rows = rows.filter(r => r.market === "HK");

        document.getElementById("guidance-tbody").innerHTML = rows.length ? rows.map(r => {{
          const revCls = r.revision_status === "BEAT_RAISE" || r.revision_status === "UP" ? "bull" : (r.revision_status === "DOWN" ? "bear" : "neutral");
          const ccyTag = r.currency && r.currency !== "USD" ? ` ${{r.currency}}` : "";
          const nqRev = r.next_q_rev_est_b != null ? `${{r.next_q_rev_est_b.toFixed(1)}}B${{ccyTag}}` : "—";
          const fyRev = r.fy_rev_est_b != null ? `${{r.fy_rev_est_b.toFixed(1)}}B${{ccyTag}}` : "—";
          const gmS = r.gross_margin != null ? `${{(r.gross_margin * 100).toFixed(1)}}%` : "—";
          const omS = r.operating_margin != null ? `${{(r.operating_margin * 100).toFixed(1)}}%` : "—";
          const quotes = [];
          if (r.guidance_excerpt) quotes.push(`<div><b>[指引]</b> ${{r.guidance_excerpt}}</div>`);
          if (r.demand_excerpt) quotes.push(`<div><b>[需求]</b> ${{r.demand_excerpt}}</div>`);
          if (r.margin_excerpt) quotes.push(`<div><b>[毛利]</b> ${{r.margin_excerpt}}</div>`);
          const linkHtml = r.release_url ? ` <a href="${{r.release_url}}" target="_blank" rel="noopener">SEC 8-K 业绩稿 (${{r.release_date}}) →</a>` : "";
          return `<tr>
            <td><b class="mono">${{r.symbol}}</b> <span class="sub">${{r.name}}</span></td>
            <td style="text-align:center"><span class="pill ${{revCls}}">${{r.revision_label}}</span></td>
            <td class="mono"><b>${{nqRev}}</b> <span class="sub">(${{r.next_q_rev_growth != null ? fmtPct(r.next_q_rev_growth) : "—"}})</span></td>
            <td class="mono"><b>${{fyRev}}</b> <span class="sub">(${{r.fy_rev_growth != null ? fmtPct(r.fy_rev_growth) : "—"}})</span></td>
            <td class="mono" style="text-align:center"><span class="pos">${{r.rev_up_30d}}↑</span> / <span class="neg">${{r.rev_down_30d}}↓</span></td>
            <td class="mono"><b>${{gmS}}</b> <span class="sub">/ ${{omS}}</span></td>
            <td style="text-align:left;white-space:normal;min-width:300px;font-size:12px">
              <div style="margin-bottom:3px">${{r.management_summary}}${{linkHtml}}</div>
              ${{quotes.length ? `<div class="sub" style="font-size:11.5px;line-height:1.45;border-left:2px solid var(--border);padding-left:8px;margin-top:4px">${{quotes.join("")}}</div>` : ""}}
            </td>
          </tr>`;
        }}).join("") : `<tr><td colspan="7" style="text-align:center;color:var(--muted)">暂无符合条件的业绩指引记录</td></tr>`;
      }}
      document.querySelectorAll("#guidance-filter-btns .btn").forEach(b => b.addEventListener("click", () => {{ gFilter = b.dataset.gflt; renderGuidanceTable(); }}));
      renderGuidanceTable();

      // Render SEC Official Disclosures Hub (8-K / Form 4 / 10-K & 10-Q / 13F Cross-Link)
      const sKpis = [
        {{ t: "🚨 8-K 重大突发公告", v: `${{(sg.eight_k_events || []).length}} 条 (高优 ${{sg.high_sev_8k_count ?? 0}})`, s: "自动识别高管离职 5.02、增发 3.02、并购 2.01、重述 4.02" }},
        {{ t: "🟢 Form 4 高管公开增持 (P)", v: `${{sg.insider_buy_count ?? 0}} 笔 ($${{(sg.insider_buy_usd_m ?? 0).toFixed(2)}}M)`, s: "内部人真金白银公开市场买入（强看多信号）" }},
        {{ t: "🔴 Form 4 高管公开减持 (S)", v: `${{sg.insider_sell_count ?? 0}} 笔 ($${{(sg.insider_sell_usd_m ?? 0).toFixed(1)}}M)`, s: "近 120 天高管与董事公开市场卖出汇总" }},
        {{ t: "📘 10-K / 10-Q / 20-F 年季报", v: `${{(sg.periodic_reports || []).length}} 份最新官方原件`, s: "一键直达 SEC EDGAR 官方完整年报与季报" }},
      ];
      document.getElementById("sec-kpis").innerHTML = sKpis.map(c =>
        `<div class="card" style="margin:0;padding:12px 14px"><div class="sub">${{c.t}}</div><div class="kpi-val" style="font-size:16.5px">${{c.v}}</div><div class="sub">${{c.s}}</div></div>`
      ).join("");

      const sAlerts = sg.alerts || [];
      document.getElementById("sec-alert-list").innerHTML = sAlerts.length
        ? sAlerts.slice(0, 8).map(a => `<li style="border-left:3px solid ${{a.severity === 'HIGH' ? 'var(--err)' : (a.severity === 'MEDIUM' ? 'var(--warn)' : 'var(--ok)')}}"><b>[${{a.event_type}} · ${{a.date}}]</b> ${{a.message}}${{a.url ? ` <a href="${{a.url}}" target="_blank" rel="noopener">查看原文 →</a>` : ""}}</li>`).join("")
        : `<li>近期无高危 SEC 披露警报（运行 uv run quant sec --sync 刷新）。</li>`;

      let secView = "8K";
      let kFilter = "ALL";
      let f4Filter = "ALL";
      function renderSecTables() {{
        document.querySelectorAll("#sec-view-btns .btn[data-sview]").forEach(b => b.classList.toggle("active", b.dataset.sview === secView));
        ["8K", "FORM4", "PERIODIC"].forEach(v => {{
          const el = document.getElementById("sec-panel-" + v);
          if (el) el.style.display = (v === secView) ? "block" : "none";
        }});

        document.querySelectorAll("#sec-8k-filters .btn").forEach(b => b.classList.toggle("active", b.dataset.kflt === kFilter));
        let kRows = [...(sg.eight_k_events || [])];
        if (kFilter === "HIGH") kRows = kRows.filter(r => r.severity === "HIGH" || r.severity === "MEDIUM");
        else if (kFilter === "2.02") kRows = kRows.filter(r => (r.items || "").includes("2.02"));
        document.getElementById("sec-8k-tbody").innerHTML = kRows.length ? kRows.map(r => {{
          const sevCls = r.severity === "HIGH" ? "bear" : (r.severity === "MEDIUM" ? "neutral" : "bull");
          return `<tr>
            <td class="mono">${{r.filing_date}}</td>
            <td style="text-align:center"><span class="pill ${{sevCls}}">${{r.severity}}</span></td>
            <td class="mono"><b>${{r.symbol}}</b></td>
            <td>${{r.name}}</td>
            <td class="mono">${{r.form}} ${{r.items ? '(' + r.items + ')' : ''}}</td>
            <td><b>${{r.category}}</b></td>
            <td style="text-align:left;white-space:normal;min-width:220px;font-size:12px">${{r.summary}}</td>
            <td><a href="${{r.doc_url}}" target="_blank" rel="noopener">SEC 原文 →</a></td>
          </tr>`;
        }}).join("") : `<tr><td colspan="8" style="text-align:center;color:var(--muted)">暂无 8-K 披露记录</td></tr>`;

        document.querySelectorAll("#sec-f4-filters .btn").forEach(b => b.classList.toggle("active", b.dataset.f4flt === f4Filter));
        let f4Rows = [...(sg.form4_trades || [])];
        if (f4Filter === "BUY") f4Rows = f4Rows.filter(r => r.action === "BUY");
        else if (f4Filter === "SELL") f4Rows = f4Rows.filter(r => r.action === "SELL");
        document.getElementById("sec-f4-tbody").innerHTML = f4Rows.length ? f4Rows.map(r => `<tr>
          <td>${{r.trade_date}}</td>
          <td style="text-align:center"><span class="pill ${{r.action === 'BUY' ? 'bull' : 'bear'}}">${{r.action === 'BUY' ? '🟢 增持 P' : '🔴 减持 S'}}</span></td>
          <td><b>${{r.symbol}}</b></td>
          <td style="font-family:sans-serif">${{r.insider_name}}</td>
          <td style="font-family:sans-serif;color:var(--muted)">${{r.insider_title}}</td>
          <td>${{Math.round(r.shares).toLocaleString()}}</td>
          <td>$${{r.price.toFixed(2)}}</td>
          <td class="${{r.action === 'BUY' ? 'pos' : 'neg'}}"><b>$${{r.value_usd_m.toFixed(2)}}M</b></td>
          <td><a href="${{r.doc_url}}" target="_blank" rel="noopener">XML →</a></td>
        </tr>`).join("") : `<tr><td colspan="9" style="text-align:center;color:var(--muted)">暂无 Form 4 公开市场交易记录</td></tr>`;

        const pRows = sg.periodic_reports || [];
        document.getElementById("sec-periodic-tbody").innerHTML = pRows.length ? pRows.map(r => `<tr>
          <td>${{r.filing_date}}</td>
          <td>${{r.report_date}}</td>
          <td style="text-align:center"><span class="pill ${{r.form === '10-K' || r.form === '20-F' ? 'bull' : 'neutral'}}">${{r.form}}</span></td>
          <td><b>${{r.symbol}}</b></td>
          <td style="font-family:sans-serif">${{r.name}}</td>
          <td style="font-family:sans-serif">${{r.category}}</td>
          <td><a href="${{r.doc_url}}" target="_blank" rel="noopener">打开官方 ${{r.form}} 原文 →</a></td>
        </tr>`).join("") : `<tr><td colspan="7" style="text-align:center;color:var(--muted)">暂无年季报记录</td></tr>`;
      }}
      document.querySelectorAll("#sec-view-btns .btn[data-sview]").forEach(b => b.addEventListener("click", () => {{ secView = b.dataset.sview; renderSecTables(); }}));
      document.querySelectorAll("#sec-8k-filters .btn").forEach(b => b.addEventListener("click", () => {{ kFilter = b.dataset.kflt; renderSecTables(); }}));
      document.querySelectorAll("#sec-f4-filters .btn").forEach(b => b.addEventListener("click", () => {{ f4Filter = b.dataset.f4flt; renderSecTables(); }}));
      const jump13fBtn = document.getElementById("jump-13f-btn");
      if (jump13fBtn) jump13fBtn.addEventListener("click", () => activateTab("signals", true, "funds"));
      renderSecTables();

      const cards = [
        {{
          title: "🏛️ 美联储 FOMC 利率与议息",
          val: rateStr,
          sub: `下次决议: ${{fomc.next_decision_date || "N/A"}} (剩 ${{fomc.days_until_next ?? "N/A"}} 天${{sepTag}}) · 有效利率 ${{f(fomc.fed_funds_eff, "%")}}`
        }},
        {{
          title: "🔥 美国通胀 (对比 2% 目标)",
          val: `PCE ${{f(inf.core_pce_yoy, "%")}} / CPI ${{f(inf.cpi_yoy, "%")}}`,
          sub: `状态: ${{inf.status || "N/A"}} · 核心CPI ${{f(inf.core_cpi_yoy, "%")}} · 截至 ${{inf.cpi_date || "N/A"}}`
        }},
        {{
          title: "👷 就业与经济增长",
          val: `失业 ${{f(lab.unemployment_rate, "%")}} · 非农 ${{lab.nfp_change_k != null ? (lab.nfp_change_k >= 0 ? "+" : "") + lab.nfp_change_k.toFixed(0) + "k" : "N/A"}}`,
          sub: `状态: ${{lab.status || "N/A"}} · 初请 ${{lab.initial_claims_k != null ? lab.initial_claims_k.toFixed(1) + "k" : "N/A"}} · 实际GDP ${{f(lab.gdp_qoq_saar, "%", true)}}`
        }},
        {{
          title: "📈 10Y 美债 & 10Y-2Y 利差",
          val: `${{f(mkt.tnx_yield, "%")}} (${{mkt.yield_curve_state || "N/A"}})`,
          sub: `20日变动 ${{mkt.tnx_20d_bps != null ? (mkt.tnx_20d_bps >= 0 ? "+" : "") + mkt.tnx_20d_bps.toFixed(0) + " bps" : "N/A"}} · 10Y-2Y 利差 ${{f(mkt.yield_spread_10y2y, "%", true)}}`
        }},
        {{
          title: "💵 美元指数 (DXY)",
          val: f(mkt.dxy_level),
          sub: `趋势: ${{mkt.dxy_trend || "N/A"}} · 20日 ${{mkt.dxy_20d_pct != null ? f(mkt.dxy_20d_pct * 100, "%", true) : "N/A"}} · 截至 ${{mkt.dxy_date || "N/A"}}`
        }},
        {{
          title: "🇯🇵 美元兑日元 (USDJPY · 套息预警)",
          val: `${{f(mkt.usdjpy_level)}} (${{mkt.carry_unwind_state === "ALERT" ? "🔴平仓警报" : (mkt.carry_unwind_state === "CAUTION" ? "🟠关注" : "🟢平稳")}})`,
          sub: `1日 ${{mkt.usdjpy_1d_pct != null ? f(mkt.usdjpy_1d_pct * 100, "%", true) : "N/A"}} · 5日 ${{mkt.usdjpy_5d_pct != null ? f(mkt.usdjpy_5d_pct * 100, "%", true) : "N/A"}} · 20日 ${{mkt.usdjpy_20d_pct != null ? f(mkt.usdjpy_20d_pct * 100, "%", true) : "N/A"}}`
        }},
        {{
          title: "⚡ VIX 恐慌指数 & 期限结构",
          val: `${{f(mkt.vix_level)}} (${{mkt.vix_state || "N/A"}})`,
          sub: `VIX3M ${{f(mkt.vix3m_level)}} · VIX/VIX3M ${{mkt.vix_term_ratio != null ? mkt.vix_term_ratio.toFixed(3) : "N/A"}} (${{mkt.vix_backwardation ? "⚠️ 倒挂" : "正常升水"}})`
        }},
      ];
      document.getElementById("macro-detail-cards").innerHTML = cards.map(c =>
        `<div class="card" style="margin:0"><div class="sub">${{c.title}}</div><div class="kpi-val" style="font-size:18px">${{c.val}}</div><div class="sub">${{c.sub}}</div></div>`
      ).join("");

      const malerts = mm.alerts || [];
      document.getElementById("macro-alert-list").innerHTML = malerts.length
        ? malerts.map(a => `<li style="border-left:3px solid ${{a.severity === 'HIGH' ? 'var(--err)' : 'var(--warn)'}}"><b>[${{a.severity}} / ${{a.symbol}}]</b> ${{a.message}}</li>`).join("")
        : `<li>当前宏观指标处于温和常态区间，无新增宏观警报。</li>`;

      const upcoming = (fw.upcoming_meetings && fw.upcoming_meetings.length) ? fw.upcoming_meetings : (fomc.upcoming_meetings || []);
      document.getElementById("fomc-tbody").innerHTML = upcoming.length ? upcoming.map(m => `<tr>
        <td>${{m.start_date}} → ${{m.decision_date}}</td>
        <td><b>${{m.decision_date}}</b></td>
        <td><b>T-${{m.days_away}} 天</b></td>
        <td>${{m.blackout_start ? `${{m.blackout_start}} → ${{m.blackout_end}}` : "—"}}</td>
        <td style="text-align:center"><span class="pill neutral">${{m.status_label || "排期中"}}</span></td>
        <td style="text-align:center">${{m.has_sep ? '<span class="pill bear">含点阵图 SEP</span>' : '<span class="pill neutral">常规会议</span>'}}</td>
        <td style="font-family:sans-serif">${{m.note}}</td>
      </tr>`).join("") : `<tr><td colspan="7" style="text-align:center;color:var(--muted)">暂无后续排期</td></tr>`;
    }}

    // Render Institutional Backtest & NAV Studio Tab
    function renderOverviewTab() {{
      const bt = DATA.backtest || {{}};
      const order = bt.order || [];
      const strats = bt.strategies || {{}};
      if (!order.length) return;
      let activeStrat = order[0];

      const sw = document.getElementById("bt-switcher");
      sw.innerHTML = order.map(k => `<button class="btn ${{k === activeStrat ? 'active' : ''}}" data-btstrat="${{k}}">${{k}}</button>`).join("");

      // Macro Overlay A/B Cards
      const abList = bt.macro_ab || [];
      document.getElementById("bt-macro-ab").innerHTML = abList.length ? abList.map(p => `
        <div class="alloc-item">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
            <b>⚖️ 宏观风控 A/B：${{p.base}} vs +macro</b>
            <span class="pill ${{p.dd_saved >= 0 ? 'bull' : 'neutral'}}">回撤收窄 ${{p.dd_saved >= 0 ? '+' : ''}}${{p.dd_saved.toFixed(2)}}%</span>
          </div>
          <div class="sub mono" style="font-size:12px">
            CAGR ${{p.base_cagr.toFixed(2)}}% → <b>${{p.macro_cagr.toFixed(2)}}%</b> (${{p.delta_cagr >= 0 ? '+' : ''}}${{p.delta_cagr.toFixed(2)}}%) ·
            MaxDD ${{p.base_dd.toFixed(2)}}% → <b>${{p.macro_dd.toFixed(2)}}%</b> ·
            Sharpe ${{p.base_sharpe.toFixed(2)}} → <b>${{p.macro_sharpe.toFixed(2)}}</b>
          </div>
          <div class="sub" style="margin-top:3px;font-size:12px">${{p.verdict}}</div>
        </div>`).join("") : "";

      // Calendar Year Comparison Matrix
      const ym = bt.yearly_matrix || {{ years: [], rows: [] }};
      const yTbl = document.getElementById("bt-yearly-table");
      if (ym.years && ym.years.length) {{
        yTbl.innerHTML = `
          <thead><tr>
            <th>策略 Strategy</th>${{ym.years.map(y => `<th style="text-align:center">${{y}}</th>`).join("")}}<th>CAGR</th><th>总回报</th>
          </tr></thead>
          <tbody>
            ${{ym.rows.map((r, i) => `<tr class="${{i === 0 ? 'highlight-row' : ''}}">
              <td><b>${{r.strategy}}</b></td>
              ${{r.values.map(v => {{
                if (v === null || v === undefined) return `<td style="text-align:center;color:var(--muted)">—</td>`;
                const bg = v >= 0 ? `rgba(5,150,105,${{Math.min(0.42, 0.06 + Math.abs(v)/45).toFixed(2)}})` : `rgba(220,38,38,${{Math.min(0.42, 0.06 + Math.abs(v)/45).toFixed(2)}})`;
                return `<td style="text-align:center;font-weight:600;background:${{bg}}">${{v >= 0 ? '+' : ''}}${{v.toFixed(1)}}%</td>`;
              }}).join("")}}
              <td><b>${{r.cagr.toFixed(2)}}%</b></td>
              <td><b>${{r.total_return.toFixed(1)}}%</b></td>
            </tr>`).join("")}}
          </tbody>`;
      }}

      function showStrat(name) {{
        activeStrat = name;
        sw.querySelectorAll(".btn").forEach(b => b.classList.toggle("active", b.dataset.btstrat === name));
        const s = strats[name];
        if (!s) return;

        // 6 KPI Cards
        const kpis = [
          {{ t: "📈 年化收益 CAGR / 总回报", v: `${{s.cagr.toFixed(2)}}% / ${{s.total_return.toFixed(1)}}%`, s: `YTD ${{s.ytd_return >= 0 ? '+' : ''}}${{s.ytd_return.toFixed(2)}}% · 近1年 ${{s.ret_1y != null ? (s.ret_1y >= 0 ? '+' : '') + s.ret_1y.toFixed(2) + '%' : 'N/A'}}` }},
          {{ t: "🏅 风险调整收益 (Sharpe / Calmar)", v: `${{s.sharpe.toFixed(2)}} / ${{s.calmar.toFixed(2)}}`, s: `Sortino ${{s.sortino.toFixed(2)}} · 年化波动率 ${{s.ann_vol.toFixed(2)}}%` }},
          {{ t: "🛡️ 最大回撤 / 当前水下深度", v: `${{s.max_dd.toFixed(2)}}% / ${{s.curr_dd.toFixed(2)}}%`, s: `最长水下修复 ${{s.max_dd_duration_days}} 天（距历史新高 ${{s.curr_dd.toFixed(2)}}%）` }},
          {{ t: "🎯 月度胜率 & 月盈亏比", v: `${{s.win_rate_monthly.toFixed(1)}}% · ${{s.monthly_payoff != null ? s.monthly_payoff.toFixed(2) + 'x' : '—'}}`, s: `最佳单月 ${{s.best_month != null ? '+' + s.best_month.toFixed(1) + '%' : '—'}} · 最差单月 ${{s.worst_month != null ? s.worst_month.toFixed(1) + '%' : '—'}}` }},
          {{ t: "⚡ 相对 60/40 超额 & 牛熊捕获", v: `Alpha ${{s.excess_cagr >= 0 ? '+' : ''}}${{s.excess_cagr.toFixed(2)}}% (IR ${{s.info_ratio != null ? s.info_ratio.toFixed(2) : '—'}})`, s: `上行捕获 ${{s.up_capture != null ? s.up_capture.toFixed(0) + '%' : '—'}} · 下行捕获 ${{s.down_capture != null ? s.down_capture.toFixed(0) + '%' : '—'}}（越低越抗跌）` }},
          {{ t: "⚙️ 换手、摩擦成本与汇率贡献", v: `换手 ${{s.annual_turnover.toFixed(1)}}% · ${{s.n_trades}} 笔`, s: `累计成本拖累 ${{s.total_cost_drag.toFixed(2)}}% · 汇率 FX 贡献 ${{s.fx_return_contrib >= 0 ? '+' : ''}}${{s.fx_return_contrib.toFixed(2)}}%` }},
        ];
        document.getElementById("bt-kpi-cards").innerHTML = kpis.map(c =>
          `<div class="card" style="margin:0;padding:12px 14px"><div class="sub">${{c.t}}</div><div class="kpi-val" style="font-size:17px">${{c.v}}</div><div class="sub">${{c.s}}</div></div>`
        ).join("");

        // Monthly Return Heatmap
        document.getElementById("bt-monthly-title").textContent = `🗓️ 月度收益热力日历（${{name}}）`;
        const mh = s.monthly_heatmap || [];
        const monthsHdr = ["1月","2月","3月","4月","5月","6月","7月","8月","9月","10月","11月","12月"];
        document.getElementById("bt-monthly-heatmap").innerHTML = `
          <thead><tr><th>年份</th>${{monthsHdr.map(m => `<th style="text-align:center">${{m}}</th>`).join("")}}<th>全年</th></tr></thead>
          <tbody>
            ${{mh.map(row => `<tr>
              <td><b>${{row.year}}</b></td>
              ${{row.months.map(v => {{
                if (v === null || v === undefined) return `<td style="text-align:center;color:var(--muted)">—</td>`;
                const bg = v >= 0 ? `rgba(5,150,105,${{Math.min(0.45, 0.06 + Math.abs(v)/14).toFixed(2)}})` : `rgba(220,38,38,${{Math.min(0.45, 0.06 + Math.abs(v)/14).toFixed(2)}})`;
                return `<td style="text-align:center;background:${{bg}}">${{v >= 0 ? '+' : ''}}${{v.toFixed(1)}}%</td>`;
              }}).join("")}}
              <td class="${{row.ytd >= 0 ? 'pos' : 'neg'}}"><b>${{row.ytd >= 0 ? '+' : ''}}${{row.ytd.toFixed(1)}}%</b></td>
            </tr>`).join("")}}
          </tbody>`;

        // Market & FX Attribution Diverging Bars
        document.getElementById("bt-attrib-title").textContent = `🌍 跨市场收益归因与汇率贡献（${{name}}）`;
        const attr = (s.attribution || []).slice().sort((a, b) => b.value - a.value);
        const maxAbs = Math.max(5.0, ...attr.map(a => Math.abs(a.value)));
        document.getElementById("bt-attribution-bars").innerHTML = attr.map(a => {{
          const pct = Math.min(50, (Math.abs(a.value) / maxAbs) * 48);
          const left = a.value >= 0 ? 50 : (50 - pct);
          const color = a.value >= 0 ? "var(--ok)" : "var(--err)";
          return `
            <div class="div-bar-row">
              <div style="font-weight:600">${{a.label}}</div>
              <div class="div-bar-track">
                <div class="div-bar-zero"></div>
                <div class="div-bar-fill" style="left:${{left.toFixed(1)}}%;width:${{pct.toFixed(1)}}%;background:${{color}}"></div>
              </div>
              <div class="mono ${{a.value >= 0 ? 'pos' : 'neg'}}" style="text-align:right;font-weight:700">${{a.value >= 0 ? '+' : ''}}${{a.value.toFixed(2)}}%</div>
            </div>`;
        }}).join("");

        // Top 5 Drawdown Episodes
        document.getElementById("bt-dd-title").textContent = `🛡️ 历史前 5 大深度回撤期拆解（${{name}} vs 同期 60/40 基准）`;
        const dds = s.top_drawdowns || [];
        document.getElementById("bt-dd-tbody").innerHTML = dds.length ? dds.map((d, i) => `<tr>
          <td style="text-align:center">#${{i + 1}}</td>
          <td>${{d.peak_date}}</td>
          <td>${{d.trough_date}}</td>
          <td>${{d.recovery_date === "尚未修复" ? '<span class="pill bear">尚未修复</span>' : d.recovery_date}}</td>
          <td class="neg"><b>${{d.max_dd.toFixed(2)}}%</b></td>
          <td>${{d.decline_days}} 天</td>
          <td>${{d.total_days}} 天</td>
          <td class="${{d.bench_same_window != null && d.bench_same_window < d.max_dd ? 'neg' : ''}}">${{d.bench_same_window != null ? (d.bench_same_window >= 0 ? '+' : '') + d.bench_same_window.toFixed(2) + '%' : '—'}}</td>
        </tr>`).join("") : `<tr><td colspan="8" style="text-align:center;color:var(--muted)">无显著回撤记录</td></tr>`;

        // Recent 15 Trades
        document.getElementById("bt-trades-title").textContent = `🧾 近期 15 笔因果模拟调仓流水（${{name}}）`;
        const trs = s.recent_trades || [];
        document.getElementById("bt-trades-tbody").innerHTML = trs.length ? trs.map(t => `<tr>
          <td>${{t.decision_date}}</td>
          <td>${{t.exec_date}}</td>
          <td style="text-align:center"><span class="pill ${{t.side === 'BUY' ? 'bull' : 'bear'}}">${{t.side}}</span></td>
          <td><b>${{t.symbol}}</b></td>
          <td style="text-align:center">${{t.market}}</td>
          <td>${{t.notional_base >= 0 ? '+' : ''}}${{Math.round(t.notional_base).toLocaleString()}}</td>
          <td style="color:var(--muted)">${{t.cost_base.toFixed(1)}}</td>
          <td>${{t.target_weight.toFixed(1)}}%</td>
        </tr>`).join("") : `<tr><td colspan="8" style="text-align:center;color:var(--muted)">暂无交易流水</td></tr>`;
      }}

      sw.querySelectorAll(".btn").forEach(b => b.addEventListener("click", () => showStrat(b.dataset.btstrat)));
      showStrat(activeStrat);
    }}

    renderDailyBriefing();
    renderWatchTab();
    renderMacroTab();
    renderOverviewTab();
    renderSignalsTab();
    renderFactorsTab();
    renderArchivesTab();
  </script>
</body>
</html>
"""
    index_path = out_dir / "index.html"
    index_path.write_text(html_doc, encoding="utf-8")
    return index_path
