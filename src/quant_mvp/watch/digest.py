from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant_mvp.config import WatchAlertConfig, WatchItemConfig, WatchlistConfig, project_root


class WatchQuoteRow(BaseModel):
    symbol: str
    name: str
    market: str
    category: str
    sector: str = ""
    last_date: str
    last_close: float
    ret_1d: float | None = None
    ret_5d: float | None = None
    ret_20d: float | None = None
    ret_60d: float | None = None
    vol_20d: float | None = None
    pos_52w: float | None = None
    vol_ratio_20d: float | None = None
    trend_state: Literal["BULL", "NEUTRAL", "BEAR"] = "NEUTRAL"
    ma60_cross: Literal["UP", "DOWN", "NONE"] = "NONE"


class SectorPerformanceRow(BaseModel):
    market: str
    sector: str
    symbol: str          # ETF symbol for US sectors, or representative leader symbol for HK aggregated sectors
    source_type: Literal["ETF", "GROUP"] = "ETF"
    ret_1d: float
    ret_5d: float | None = None
    ret_20d: float | None = None
    leader_symbol: str = ""
    leader_ret_1d: float | None = None
    member_count: int = 1
    trend_state: Literal["BULL", "NEUTRAL", "BEAR"] = "NEUTRAL"


class MarketAlert(BaseModel):
    severity: Literal["HIGH", "MEDIUM", "INFO"]
    symbol: str
    market: str
    category: str
    alert_type: Literal["DAILY_GAIN", "MOVE", "VOLUME", "TREND", "MACRO", "CARRY_UNWIND"] = "MOVE"
    message: str


class MacroRegimeSnapshot(BaseModel):
    vix_level: float | None = None
    vix_ret_1d: float | None = None
    vix_state: str = "UNKNOWN"
    tnx_yield: float | None = None
    tnx_change_20d_bps: float | None = None
    dxy_level: float | None = None
    dxy_ret_20d: float | None = None
    usdjpy_level: float | None = None
    usdjpy_ret_1d: float | None = None
    usdjpy_ret_5d: float | None = None
    usdjpy_ret_20d: float | None = None
    carry_unwind_state: str = "UNKNOWN"
    credit_ratio: float | None = None
    credit_state: str = "UNKNOWN"


class MarketWatchDigest(BaseModel):
    generated_at_utc: str
    session: str
    rows: list[WatchQuoteRow] = Field(default_factory=list)
    us_top_sectors: list[SectorPerformanceRow] = Field(default_factory=list)
    hk_top_sectors: list[SectorPerformanceRow] = Field(default_factory=list)
    us_top_stocks: list[WatchQuoteRow] = Field(default_factory=list)
    hk_top_stocks: list[WatchQuoteRow] = Field(default_factory=list)
    us_top_gainers: list[WatchQuoteRow] = Field(default_factory=list)
    hk_top_gainers: list[WatchQuoteRow] = Field(default_factory=list)
    gain_alerts: list[MarketAlert] = Field(default_factory=list)
    macro: MacroRegimeSnapshot = Field(default_factory=MacroRegimeSnapshot)
    alerts: list[MarketAlert] = Field(default_factory=list)
    markdown_summary: str = ""
    gains_markdown: str = ""


def _safe_ret(series: pd.Series, lookback: int) -> float | None:
    if len(series) <= lookback:
        return None
    prev = float(series.iloc[-1 - lookback])
    curr = float(series.iloc[-1])
    if prev <= 0 or not np.isfinite(prev) or not np.isfinite(curr):
        return None
    return curr / prev - 1.0


def build_market_watch_digest(
    bars_df: pd.DataFrame,
    watchlist: WatchlistConfig,
    alert_cfg: WatchAlertConfig,
    session: Literal["all", "us", "hk"] = "all",
    archive_dir: Path | None = None,
) -> MarketWatchDigest:
    """Compute daily US & HK market snapshot, macro regime status, and anomaly alerts."""
    now_utc = datetime.now(UTC)
    markets_filter = {"US"} if session == "us" else ({"HK"} if session == "hk" else None)
    items: list[WatchItemConfig] = watchlist.filter_markets(markets_filter)

    grouped: dict[str, pd.DataFrame] = {}
    if not bars_df.empty:
        for sym, grp in bars_df.groupby("symbol"):
            grouped[str(sym)] = grp.sort_values("trade_date").drop_duplicates("trade_date", keep="last")

    rows: list[WatchQuoteRow] = []
    alerts: list[MarketAlert] = []
    gain_alerts: list[MarketAlert] = []

    for item in items:
        grp = grouped.get(item.symbol)
        if grp is None or grp.empty:
            continue

        close_s = pd.to_numeric(grp["adj_close"], errors="coerce").dropna()
        raw_close_s = pd.to_numeric(grp["close"], errors="coerce").dropna()
        vol_s = pd.to_numeric(grp["volume"], errors="coerce").fillna(0.0)
        if close_s.empty:
            continue

        last_dt = pd.Timestamp(grp["trade_date"].iloc[-1]).strftime("%Y-%m-%d")
        last_close = float(raw_close_s.iloc[-1]) if not raw_close_s.empty else float(close_s.iloc[-1])

        ret_1d = _safe_ret(close_s, 1)
        ret_5d = _safe_ret(close_s, 5)
        ret_20d = _safe_ret(close_s, 20)
        ret_60d = _safe_ret(close_s, 60)

        daily_ret = close_s.pct_change().dropna()
        vol_20d = (
            float(daily_ret.tail(20).std(ddof=1) * np.sqrt(252.0))
            if len(daily_ret) >= 15
            else None
        )

        # 52-week High-Low position (0.0 = 52w low, 1.0 = 52w high)
        w252 = close_s.tail(252)
        hi, lo = float(w252.max()), float(w252.min())
        pos_52w = (float(close_s.iloc[-1]) - lo) / (hi - lo) if hi > lo else None

        # Volume ratio vs 20d average (ignore zero-volume indices)
        vol_ratio_20d: float | None = None
        if len(vol_s) >= 21 and float(vol_s.iloc[-1]) > 0:
            avg_vol = float(vol_s.iloc[-21:-1].mean())
            if avg_vol > 0:
                vol_ratio_20d = float(vol_s.iloc[-1]) / avg_vol

        # Trend state & fresh MA60 cross
        trend_state: Literal["BULL", "NEUTRAL", "BEAR"] = "NEUTRAL"
        ma60_cross: Literal["UP", "DOWN", "NONE"] = "NONE"
        if len(close_s) >= 60:
            ma20 = float(close_s.tail(20).mean())
            ma60 = float(close_s.tail(60).mean())
            curr_adj = float(close_s.iloc[-1])
            if curr_adj > ma20 and curr_adj > ma60:
                trend_state = "BULL"
            elif curr_adj < ma20 and curr_adj < ma60:
                trend_state = "BEAR"

            if len(close_s) >= 61:
                prev_adj = float(close_s.iloc[-2])
                prev_ma60 = float(close_s.iloc[-61:-1].mean())
                if prev_adj <= prev_ma60 and curr_adj > ma60:
                    ma60_cross = "UP"
                elif prev_adj >= prev_ma60 and curr_adj < ma60:
                    ma60_cross = "DOWN"

        row = WatchQuoteRow(
            symbol=item.symbol,
            name=item.name,
            market=item.market,
            category=item.category,
            sector=item.sector,
            last_date=last_dt,
            last_close=last_close,
            ret_1d=ret_1d,
            ret_5d=ret_5d,
            ret_20d=ret_20d,
            ret_60d=ret_60d,
            vol_20d=vol_20d,
            pos_52w=pos_52w,
            vol_ratio_20d=vol_ratio_20d,
            trend_state=trend_state,
            ma60_cross=ma60_cross,
        )
        rows.append(row)

        # --- Anomaly alert evaluation ---
        if item.category != "macro":
            # Focused US & HK single-day gain surge detection
            if item.market in {"US", "HK"} and ret_1d is not None and ret_1d > 0:
                gain_thresh = (
                    alert_cfg.index_gain_alert_pct
                    if item.category == "index"
                    else (alert_cfg.us_gain_alert_pct if item.market == "US" else alert_cfg.hk_gain_alert_pct)
                )
                if ret_1d >= gain_thresh:
                    vol_note = f"（量比 {vol_ratio_20d:.1f}x）" if (vol_ratio_20d is not None and vol_ratio_20d >= 1.5) else ""
                    is_high = ret_1d >= gain_thresh * 1.6 or (vol_ratio_20d is not None and vol_ratio_20d >= alert_cfg.volume_surge_ratio)
                    g_alert = MarketAlert(
                        severity="HIGH" if is_high else "MEDIUM",
                        symbol=item.symbol,
                        market=item.market,
                        category=item.category,
                        alert_type="DAILY_GAIN",
                        message=f"{item.name} ({item.symbol}) 单日上涨 {ret_1d * 100:+.2f}%{vol_note}（阈值 +{gain_thresh * 100:.1f}%）",
                    )
                    gain_alerts.append(g_alert)
                    alerts.append(g_alert)

            move_thresh = (
                alert_cfg.index_move_pct
                if item.category == "index"
                else (alert_cfg.leader_move_pct if item.category == "leader" else alert_cfg.etf_move_pct)
            )
            if ret_1d is not None and ret_1d <= -move_thresh:
                alerts.append(
                    MarketAlert(
                        severity="HIGH" if abs(ret_1d) >= move_thresh * 1.5 else "MEDIUM",
                        symbol=item.symbol,
                        market=item.market,
                        category=item.category,
                        alert_type="MOVE",
                        message=f"{item.name} ({item.symbol}) 单日大跌 {ret_1d * 100:+.2f}%",
                    )
                )
            elif ret_1d is not None and ret_1d >= move_thresh and item.market not in {"US", "HK"}:
                alerts.append(
                    MarketAlert(
                        severity="HIGH" if abs(ret_1d) >= move_thresh * 1.5 else "MEDIUM",
                        symbol=item.symbol,
                        market=item.market,
                        category=item.category,
                        alert_type="MOVE",
                        message=f"{item.name} ({item.symbol}) 单日大涨 {ret_1d * 100:+.2f}%",
                    )
                )
            if vol_ratio_20d is not None and vol_ratio_20d >= alert_cfg.volume_surge_ratio and ret_1d is not None and abs(ret_1d) >= 0.02:
                alerts.append(
                    MarketAlert(
                        severity="MEDIUM",
                        symbol=item.symbol,
                        market=item.market,
                        category=item.category,
                        alert_type="VOLUME",
                        message=f"{item.symbol} 放量异动（量比 {vol_ratio_20d:.1f}x，涨跌 {ret_1d * 100:+.2f}%）",
                    )
                )
            if ma60_cross == "UP":
                alerts.append(
                    MarketAlert(
                        severity="INFO",
                        symbol=item.symbol,
                        market=item.market,
                        category=item.category,
                        alert_type="TREND",
                        message=f"{item.symbol} 向上突破 60 日均线",
                    )
                )
            elif ma60_cross == "DOWN":
                alerts.append(
                    MarketAlert(
                        severity="MEDIUM",
                        symbol=item.symbol,
                        market=item.market,
                        category=item.category,
                        alert_type="TREND",
                        message=f"{item.symbol} 跌破 60 日均线",
                    )
                )
            if pos_52w is not None and pos_52w >= 0.99:
                alerts.append(
                    MarketAlert(
                        severity="INFO",
                        symbol=item.symbol,
                        market=item.market,
                        category=item.category,
                        alert_type="TREND",
                        message=f"{item.symbol} 创 52 周新高",
                    )
                )
            elif pos_52w is not None and pos_52w <= 0.01:
                alerts.append(
                    MarketAlert(
                        severity="MEDIUM",
                        symbol=item.symbol,
                        market=item.market,
                        category=item.category,
                        alert_type="TREND",
                        message=f"{item.symbol} 创 52 周新低",
                    )
                )

    us_top_sectors = _compute_sector_rankings(rows, market="US")
    hk_top_sectors = _compute_sector_rankings(rows, market="HK")

    us_top_stocks = sorted(
        [r for r in rows if r.market == "US" and r.category == "leader" and r.ret_1d is not None],
        key=lambda r: float(r.ret_1d or -999.0),
        reverse=True,
    )[: max(alert_cfg.gain_top_n, 6)]
    hk_top_stocks = sorted(
        [r for r in rows if r.market == "HK" and r.category == "leader" and r.ret_1d is not None],
        key=lambda r: float(r.ret_1d or -999.0),
        reverse=True,
    )[: max(alert_cfg.gain_top_n, 6)]

    us_top_gainers = sorted(
        [r for r in rows if r.market == "US" and r.category != "macro" and r.ret_1d is not None],
        key=lambda r: float(r.ret_1d or -999.0),
        reverse=True,
    )[: alert_cfg.gain_top_n]
    hk_top_gainers = sorted(
        [r for r in rows if r.market == "HK" and r.category != "macro" and r.ret_1d is not None],
        key=lambda r: float(r.ret_1d or -999.0),
        reverse=True,
    )[: alert_cfg.gain_top_n]
    gain_alerts.sort(key=lambda a: (0 if a.severity == "HIGH" else 1, a.market, a.symbol))

    macro = _compute_macro_snapshot(grouped, alert_cfg, alerts)
    gains_md = _render_gains_section(
        us_top_sectors=us_top_sectors,
        hk_top_sectors=hk_top_sectors,
        us_top_stocks=us_top_stocks,
        hk_top_stocks=hk_top_stocks,
        gain_alerts=gain_alerts,
        alert_cfg=alert_cfg,
    )
    md = _render_markdown(now_utc, session, rows, macro, alerts, gains_md)

    digest = MarketWatchDigest(
        generated_at_utc=now_utc.isoformat(),
        session=session,
        rows=rows,
        us_top_sectors=us_top_sectors,
        hk_top_sectors=hk_top_sectors,
        us_top_stocks=us_top_stocks,
        hk_top_stocks=hk_top_stocks,
        us_top_gainers=us_top_gainers,
        hk_top_gainers=hk_top_gainers,
        gain_alerts=gain_alerts,
        macro=macro,
        alerts=alerts,
        markdown_summary=md,
        gains_markdown=gains_md,
    )

    out_dir = archive_dir or (project_root() / "reports" / "market_watch")
    out_dir.mkdir(parents=True, exist_ok=True)
    day_tag = now_utc.strftime("%Y-%m-%d")
    (out_dir / f"{day_tag}_{session}.md").write_text(md, encoding="utf-8")
    (out_dir / f"{day_tag}_{session}.json").write_text(
        json.dumps(digest.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return digest


def _compute_macro_snapshot(
    grouped: dict[str, pd.DataFrame],
    alert_cfg: WatchAlertConfig,
    alerts: list[MarketAlert],
) -> MacroRegimeSnapshot:
    snap = MacroRegimeSnapshot()

    vix_grp = grouped.get("^VIX")
    if vix_grp is not None and not vix_grp.empty:
        vix_s = pd.to_numeric(vix_grp["close"], errors="coerce").dropna()
        if not vix_s.empty:
            vix_val = float(vix_s.iloc[-1])
            vix_r1 = _safe_ret(vix_s, 1)
            snap.vix_level = vix_val
            snap.vix_ret_1d = vix_r1
            if vix_val >= alert_cfg.vix_stress:
                snap.vix_state = "STRESS"
                alerts.append(
                    MarketAlert(
                        severity="HIGH",
                        symbol="^VIX",
                        market="US",
                        category="macro",
                        message=f"恐慌指数 VIX 处于高压区 ({vix_val:.2f} >= {alert_cfg.vix_stress:.0f})",
                    )
                )
            elif vix_val >= alert_cfg.vix_elevated:
                snap.vix_state = "ELEVATED"
            elif vix_val < 15.0:
                snap.vix_state = "CALM"
            else:
                snap.vix_state = "NORMAL"

            if vix_r1 is not None and vix_r1 >= alert_cfg.vix_1d_jump_pct:
                alerts.append(
                    MarketAlert(
                        severity="HIGH",
                        symbol="^VIX",
                        market="US",
                        category="macro",
                        message=f"VIX 单日飙升 {vix_r1 * 100:+.1f}% 至 {vix_val:.2f}",
                    )
                )

    tnx_grp = grouped.get("^TNX")
    if tnx_grp is not None and not tnx_grp.empty:
        tnx_s = pd.to_numeric(tnx_grp["close"], errors="coerce").dropna()
        if not tnx_s.empty:
            snap.tnx_yield = float(tnx_s.iloc[-1])
            if len(tnx_s) > 20:
                # ^TNX on Yahoo Finance is quoted in percentage points (e.g. 4.25 = 4.25%)
                snap.tnx_change_20d_bps = (float(tnx_s.iloc[-1]) - float(tnx_s.iloc[-21])) * 100.0

    dxy_grp = grouped.get("DX-Y.NYB")
    if dxy_grp is not None and not dxy_grp.empty:
        dxy_s = pd.to_numeric(dxy_grp["close"], errors="coerce").dropna()
        if not dxy_s.empty:
            snap.dxy_level = float(dxy_s.iloc[-1])
            snap.dxy_ret_20d = _safe_ret(dxy_s, 20)

    jpy_grp = grouped.get("USDJPY")
    if jpy_grp is not None and not jpy_grp.empty:
        jpy_s = pd.to_numeric(jpy_grp["close"], errors="coerce").dropna()
        if not jpy_s.empty:
            jpy_val = float(jpy_s.iloc[-1])
            jpy_r1 = _safe_ret(jpy_s, 1)
            jpy_r5 = _safe_ret(jpy_s, 5)
            jpy_r20 = _safe_ret(jpy_s, 20)
            snap.usdjpy_level = round(jpy_val, 3)
            snap.usdjpy_ret_1d = jpy_r1
            snap.usdjpy_ret_5d = jpy_r5
            snap.usdjpy_ret_20d = jpy_r20
            if (
                (jpy_r1 is not None and jpy_r1 <= alert_cfg.usdjpy_1d_drop_pct)
                or (jpy_r5 is not None and jpy_r5 <= alert_cfg.usdjpy_5d_drop_pct)
                or (jpy_r20 is not None and jpy_r20 <= alert_cfg.usdjpy_20d_drop_pct)
            ):
                snap.carry_unwind_state = "ALERT"
                alerts.append(
                    MarketAlert(
                        severity="HIGH",
                        symbol="USDJPY",
                        market="US",
                        category="macro",
                        alert_type="CARRY_UNWIND",
                        message=(
                            f"日元套息平仓高危预警：USDJPY 急跌至 {jpy_val:.2f} "
                            f"(1日 {_fmt_pct(jpy_r1)} · 5日 {_fmt_pct(jpy_r5)} · 20日 {_fmt_pct(jpy_r20)})，"
                            f"警惕全球高杠杆资金去杠杆冲击纳指与半导体"
                        ),
                    )
                )
            elif (jpy_r5 is not None and jpy_r5 <= -0.015) or (jpy_r20 is not None and jpy_r20 <= -0.025):
                snap.carry_unwind_state = "CAUTION"
                alerts.append(
                    MarketAlert(
                        severity="MEDIUM",
                        symbol="USDJPY",
                        market="US",
                        category="macro",
                        alert_type="CARRY_UNWIND",
                        message=(
                            f"日元走强关注：USDJPY 回落至 {jpy_val:.2f} "
                            f"(5日 {_fmt_pct(jpy_r5)} · 20日 {_fmt_pct(jpy_r20)})，密切盯防 BOJ 与套息资金波动"
                        ),
                    )
                )
            else:
                snap.carry_unwind_state = "CALM"

    hyg_grp = grouped.get("HYG")
    ief_grp = grouped.get("IEF")
    if hyg_grp is not None and ief_grp is not None and not hyg_grp.empty and not ief_grp.empty:
        h = hyg_grp.set_index("trade_date")["adj_close"].astype(float)
        i = ief_grp.set_index("trade_date")["adj_close"].astype(float)
        ratio = (h / i).dropna()
        if len(ratio) >= 60:
            curr_ratio = float(ratio.iloc[-1])
            ma60_ratio = float(ratio.tail(60).mean())
            snap.credit_ratio = curr_ratio
            snap.credit_state = "RISK-ON" if curr_ratio >= ma60_ratio else "RISK-OFF"
            if snap.credit_state == "RISK-OFF":
                alerts.append(
                    MarketAlert(
                        severity="MEDIUM",
                        symbol="HYG/IEF",
                        market="US",
                        category="macro",
                        message=f"高收益债信用利差比 HYG/IEF ({curr_ratio:.4f}) 低于 60 日均线 ({ma60_ratio:.4f})，信用环境偏谨慎",
                    )
                )

    return snap


def _fmt_pct(v: float | None) -> str:
    return f"{v * 100:+.2f}%" if v is not None else "N/A"


def _compute_sector_rankings(rows: list[WatchQuoteRow], market: str) -> list[SectorPerformanceRow]:
    """Rank daily sector performance for US (GICS & thematic ETFs) and HK (sector ETFs + grouped stock sectors)."""
    out: list[SectorPerformanceRow] = []

    # 1. Direct sector ETFs (excluding broad HSI tracker 2800.HK so sector rankings stay pure)
    etf_rows = [
        r
        for r in rows
        if r.market == market
        and r.category == "sector_etf"
        and r.ret_1d is not None
        and r.symbol != "2800.HK"
    ]
    for r in etf_rows:
        out.append(
            SectorPerformanceRow(
                market=market,
                sector=r.sector or r.name,
                symbol=r.symbol,
                source_type="ETF",
                ret_1d=float(r.ret_1d),
                ret_5d=r.ret_5d,
                ret_20d=r.ret_20d,
                leader_symbol=r.symbol,
                leader_ret_1d=r.ret_1d,
                member_count=1,
                trend_state=r.trend_state,
            )
        )

    # 2. For HK (or if a market has few sector ETFs), also compute equal-weighted sector breadth from stocks
    if market == "HK" or not etf_rows:
        by_sec: dict[str, list[WatchQuoteRow]] = {}
        for r in rows:
            if r.market == market and r.category == "leader" and r.sector and r.ret_1d is not None:
                by_sec.setdefault(r.sector, []).append(r)
        existing_names = {s.sector for s in out}
        for sec_name, members in by_sec.items():
            if sec_name in existing_names:
                continue
            avg_1d = float(np.mean([float(m.ret_1d) for m in members]))
            r5s = [float(m.ret_5d) for m in members if m.ret_5d is not None]
            r20s = [float(m.ret_20d) for m in members if m.ret_20d is not None]
            best = max(members, key=lambda m: float(m.ret_1d or -999.0))
            bull_n = sum(1 for m in members if m.trend_state == "BULL")
            bear_n = sum(1 for m in members if m.trend_state == "BEAR")
            t_state: Literal["BULL", "NEUTRAL", "BEAR"] = (
                "BULL" if bull_n > len(members) / 2 else ("BEAR" if bear_n > len(members) / 2 else "NEUTRAL")
            )
            out.append(
                SectorPerformanceRow(
                    market=market,
                    sector=sec_name,
                    symbol=f"{best.symbol} 等{len(members)}股",
                    source_type="GROUP",
                    ret_1d=avg_1d,
                    ret_5d=float(np.mean(r5s)) if r5s else None,
                    ret_20d=float(np.mean(r20s)) if r20s else None,
                    leader_symbol=best.symbol,
                    leader_ret_1d=best.ret_1d,
                    member_count=len(members),
                    trend_state=t_state,
                )
            )

    out.sort(key=lambda s: s.ret_1d, reverse=True)
    return out


def _render_gains_section(
    us_top_sectors: list[SectorPerformanceRow],
    hk_top_sectors: list[SectorPerformanceRow],
    us_top_stocks: list[WatchQuoteRow],
    hk_top_stocks: list[WatchQuoteRow],
    gain_alerts: list[MarketAlert],
    alert_cfg: WatchAlertConfig,
) -> str:
    lines = [
        "#### 🚀 美股 & 港股单日涨幅重点检测（板块 + 个股）",
        (
            f"- **触发阈值**：核心指数 ≥ `+{alert_cfg.index_gain_alert_pct * 100:.1f}%` ｜ "
            f"美股板块/个股 ≥ `+{alert_cfg.us_gain_alert_pct * 100:.1f}%` ｜ "
            f"港股板块/个股 ≥ `+{alert_cfg.hk_gain_alert_pct * 100:.1f}%`"
        ),
    ]
    if gain_alerts:
        sev_icon = {"HIGH": "🔥", "MEDIUM": "🚀", "INFO": "📈"}
        for a in gain_alerts:
            lines.append(f"- {sev_icon.get(a.severity, '🚀')} `[{a.market}]` {a.message}")
    else:
        lines.append("- 今日美/港股暂未触发显著单日涨幅阈值预警。")

    for label, secs in [("美股涨幅居前板块", us_top_sectors[:6]), ("港股涨幅居前板块", hk_top_sectors[:6])]:
        if not secs:
            continue
        lines.extend(
            [
                "",
                f"**{label} (Top {len(secs)})**",
                "| 板块 | 代表标的 | 单日涨幅 | 5日 | 20日 | 领涨/成分 | 趋势 |",
                "| :--- | :--- | ---: | ---: | ---: | :--- | :---: |",
            ]
        )
        for s in secs:
            ldr = f"`{s.leader_symbol}` ({_fmt_pct(s.leader_ret_1d)})" if s.source_type == "GROUP" else "ETF"
            lines.append(
                f"| **{s.sector}** | `{s.symbol}` | **{_fmt_pct(s.ret_1d)}** | "
                f"{_fmt_pct(s.ret_5d)} | {_fmt_pct(s.ret_20d)} | {ldr} | {s.trend_state} |"
            )

    for label, sub in [("美股涨幅居前个股", us_top_stocks[:6]), ("港股涨幅居前个股", hk_top_stocks[:6])]:
        if not sub:
            continue
        lines.extend(
            [
                "",
                f"**{label} (Top {len(sub)})**",
                "| Symbol | 名称 | 所属板块 | 收盘价 | 单日涨幅 | 5日 | 量比 | 趋势 |",
                "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for r in sub:
            vr = f"{r.vol_ratio_20d:.1f}x" if r.vol_ratio_20d is not None else "—"
            lines.append(
                f"| `{r.symbol}` | {r.name} | {r.sector or '—'} | {r.last_close:,.2f} | "
                f"**{_fmt_pct(r.ret_1d)}** | {_fmt_pct(r.ret_5d)} | {vr} | {r.trend_state} |"
            )
    return "\n".join(lines)


def _render_markdown(
    now_utc: datetime,
    session: str,
    rows: list[WatchQuoteRow],
    macro: MacroRegimeSnapshot,
    alerts: list[MarketAlert],
    gains_md: str = "",
) -> str:
    title_map = {"all": "港股 & 美股每日行情监控简报", "us": "隔夜美股与宏观行情速览", "hk": "港股收盘行情速览"}
    lines = [
        f"### {title_map.get(session, '每日行情监控简报')}",
        f"- **生成时间 (UTC)**: `{now_utc.strftime('%Y-%m-%d %H:%M UTC')}`",
        "",
        "#### 1. 宏观风险风向标",
        (
            f"- **VIX 恐慌指数**: `{f'{macro.vix_level:.2f}' if macro.vix_level is not None else 'N/A'}` "
            f"({_fmt_pct(macro.vix_ret_1d)}) — 状态: **{macro.vix_state}**"
        ),
        (
            f"- **美国 10Y 国债收益率 (^TNX)**: `{f'{macro.tnx_yield:.2f}%' if macro.tnx_yield is not None else 'N/A'}` "
            f"(20日变动: `{f'{macro.tnx_change_20d_bps:+.0f} bps' if macro.tnx_change_20d_bps is not None else 'N/A'}`)"
        ),
        (
            f"- **美元指数 (DXY)**: `{f'{macro.dxy_level:.2f}' if macro.dxy_level is not None else 'N/A'}` "
            f"(20日: {_fmt_pct(macro.dxy_ret_20d)}) | **信用利差 (HYG/IEF)**: **{macro.credit_state}**"
        ),
        (
            f"- **美元兑日元 (USDJPY · 套息风向标)**: `{f'{macro.usdjpy_level:.2f}' if macro.usdjpy_level is not None else 'N/A'}` "
            f"(1日: {_fmt_pct(macro.usdjpy_ret_1d)} · 5日: {_fmt_pct(macro.usdjpy_ret_5d)} · 20日: {_fmt_pct(macro.usdjpy_ret_20d)}) "
            f"— 套息状态: **{macro.carry_unwind_state}**"
        ),
    ]

    if gains_md:
        lines.extend(["", gains_md])

    other_alerts = [a for a in alerts if a.alert_type != "DAILY_GAIN"]
    if other_alerts:
        lines.extend(["", f"#### 2. 其他异动预警 ({len(other_alerts)} 条)"])
        sev_icon = {"HIGH": "🔴", "MEDIUM": "🟠", "INFO": "🔵"}
        for a in other_alerts[:12]:
            lines.append(f"- {sev_icon.get(a.severity, '•')} `[{a.market}]` {a.message}")
    else:
        lines.extend(["", "#### 2. 其他异动预警", "- 今日无其他显著大跌/均线/波动异动。"])

    sections = [
        ("index", "3. 美/港核心大盘指数"),
        ("sector_etf", "4. 行业与信用 ETF"),
        ("leader", "5. 港美龙头自选股"),
    ]
    for cat, heading in sections:
        sub = [r for r in rows if r.category == cat]
        if not sub:
            continue
        lines.extend(
            [
                "",
                f"#### {heading}",
                "| Symbol | 名称 | 市场 | 最新日期 | 收盘价 | 1日 | 5日 | 20日 | 60日 | 52W位置 | 趋势 |",
                "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for r in sub:
            pos_str = f"{r.pos_52w * 100:.0f}%" if r.pos_52w is not None else "N/A"
            lines.append(
                f"| `{r.symbol}` | {r.name} | {r.market} | {r.last_date} | {r.last_close:,.2f} | "
                f"{_fmt_pct(r.ret_1d)} | {_fmt_pct(r.ret_5d)} | {_fmt_pct(r.ret_20d)} | {_fmt_pct(r.ret_60d)} | "
                f"{pos_str} | **{r.trend_state}** |"
            )

    return "\n".join(lines) + "\n"
