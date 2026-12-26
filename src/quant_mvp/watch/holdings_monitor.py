from __future__ import annotations

import json
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant_mvp.config import InstitutionalConfig

# Cross-listing alias map so HK ETF holdings match US 13F ADR holdings and vice versa
CROSS_LIST_ALIASES: dict[str, str] = {
    "9988.HK": "BABA",
    "BABA": "BABA",
    "9618.HK": "JD",
    "JD": "JD",
    "9888.HK": "BIDU",
    "BIDU": "BIDU",
    "9999.HK": "NTES",
    "NTES": "NTES",
    "9961.HK": "TCOM",
    "TCOM": "TCOM",
    "2423.HK": "BEKE",
    "BEKE": "BEKE",
    "2015.HK": "LI",
    "LI": "LI",
    "9868.HK": "XPEV",
    "XPEV": "XPEV",
    "9866.HK": "NIO",
    "NIO": "NIO",
    "GOOG": "GOOGL",
    "GOOGL": "GOOGL",
}

SECTOR_LABELS_ZH: dict[str, str] = {
    "technology": "科技",
    "communication_services": "通信服务",
    "consumer_cyclical": "可选消费",
    "consumer_defensive": "必选消费",
    "financial_services": "金融",
    "healthcare": "医疗健康",
    "industrials": "工业",
    "energy": "能源",
    "utilities": "公用事业",
    "realestate": "房地产",
    "basic_materials": "基础材料",
}


class Fund13FHoldingChange(BaseModel):
    cusip: str
    ticker: str = ""
    issuer_name: str
    put_call: str = ""
    action: str  # NEW | ADD | TRIM | EXIT | HOLD
    curr_weight: float = 0.0
    prev_weight: float = 0.0
    delta_weight: float = 0.0
    curr_shares: float = 0.0
    prev_shares: float = 0.0
    share_change_pct: float | None = None
    curr_value_m: float = 0.0
    prev_value_m: float = 0.0
    delta_value_m: float = 0.0


class Fund13FSummary(BaseModel):
    fund_id: str
    fund_name: str
    manager: str = ""
    style: str = ""
    cik: str = ""
    report_date: str | None = None
    filing_date: str | None = None
    prior_report_date: str | None = None
    total_value_m: float = 0.0
    prior_value_m: float = 0.0
    qoq_value_change_pct: float | None = None
    positions_count: int = 0
    top10_weight: float = 0.0
    new_count: int = 0
    add_count: int = 0
    trim_count: int = 0
    exit_count: int = 0
    highlights: list[str] = Field(default_factory=list)
    holdings: list[Fund13FHoldingChange] = Field(default_factory=list)


class ConsensusMove(BaseModel):
    symbol: str
    issuer_name: str
    direction: str  # BUY_CONSENSUS | SELL_CONSENSUS
    buy_funds: int = 0
    sell_funds: int = 0
    holders_count: int = 0
    net_delta_value_m: float = 0.0
    fund_details: list[str] = Field(default_factory=list)


class EtfHoldingChange(BaseModel):
    rank: int
    prev_rank: int | None = None
    rank_change: int | None = None  # positive = moved up
    holding_symbol: str
    holding_name: str
    weight: float
    prev_weight: float | None = None
    delta_weight_bps: float | None = None
    status: str  # NEW | UP | DOWN | STEADY | EXIT | SNAPSHOT
    ret_1d: float | None = None
    ret_20d: float | None = None
    contrib_20d_bps: float | None = None
    implied_drift_bps: float | None = None
    fund_signals: list[str] = Field(default_factory=list)


class EtfHoldingsSummary(BaseModel):
    symbol: str
    name: str
    market: str
    category: str
    snapshot_date: str | None = None
    prior_snapshot_date: str | None = None
    has_snapshot_diff: bool = False
    top10_weight: float = 0.0
    top_sectors: list[str] = Field(default_factory=list)
    last_close: float | None = None
    ret_1d: float | None = None
    ret_5d: float | None = None
    ret_20d: float | None = None
    vol_ratio_20d: float | None = None
    change_summary: str = ""
    holdings: list[EtfHoldingChange] = Field(default_factory=list)


class HoldingsMonitorReport(BaseModel):
    as_of_date: str
    funds: list[Fund13FSummary] = Field(default_factory=list)
    consensus_buys: list[ConsensusMove] = Field(default_factory=list)
    consensus_sells: list[ConsensusMove] = Field(default_factory=list)
    etfs: list[EtfHoldingsSummary] = Field(default_factory=list)
    markdown_summary: str = ""


def _short_fund_label(fund_name: str) -> str:
    return fund_name.split("·")[0].strip() if "·" in fund_name else fund_name[:10]


def _canonical_symbol(sym: str) -> str:
    s = str(sym or "").strip().upper()
    return CROSS_LIST_ALIASES.get(s, s)


def _compute_price_stats(price_df: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    """Compute latest close, 1D/5D/20D return, and 20D volume ratio from local bars."""
    stats: dict[str, dict[str, float | None]] = {}
    if price_df.empty:
        return stats

    for sym, grp in price_df.groupby("symbol"):
        g = grp.sort_values("trade_date").drop_duplicates("trade_date", keep="last")
        adj = g["adj_close"].astype(float).dropna()
        raw = g["close"].astype(float).dropna()
        if adj.empty or raw.empty:
            continue

        def _ret(n: int, s: pd.Series = adj) -> float | None:
            if len(s) <= n:
                return None
            prev = float(s.iloc[-1 - n])
            if prev <= 0 or not np.isfinite(prev):
                return None
            return float(s.iloc[-1] / prev - 1.0)

        vol_ratio: float | None = None
        if "volume" in g.columns:
            vols = g["volume"].astype(float).dropna()
            if len(vols) >= 21:
                avg20 = float(vols.iloc[-21:-1].mean())
                if avg20 > 0:
                    vol_ratio = float(vols.iloc[-1] / avg20)

        stats[str(sym).upper()] = {
            "last_close": float(raw.iloc[-1]),
            "ret_1d": _ret(1),
            "ret_5d": _ret(5),
            "ret_20d": _ret(20),
            "vol_ratio_20d": vol_ratio,
        }
    return stats


def _format_action_zh(action: str, share_chg: float | None) -> str:
    if action == "NEW":
        return "新建"
    if action == "EXIT":
        return "清仓"
    if action == "ADD":
        return f"加仓{share_chg * 100:+.0f}%" if share_chg is not None else "加仓"
    if action == "TRIM":
        return f"减仓{share_chg * 100:+.0f}%" if share_chg is not None else "减仓"
    return "持平"


def build_holdings_monitor_report(
    inst_cfg: InstitutionalConfig,
    fund_13f_df: pd.DataFrame,
    etf_holdings_df: pd.DataFrame,
    price_df: pd.DataFrame | None = None,
    reference_date: date | None = None,
) -> HoldingsMonitorReport:
    """Build complete institutional 13F QoQ diff + cross-fund consensus + ETF holdings change report."""
    ref_dt = reference_date or datetime.now(UTC).date()
    price_stats = _compute_price_stats(price_df if price_df is not None else pd.DataFrame())

    # 1. Process each 13F fund (latest quarter vs prior quarter)
    fund_summaries: list[Fund13FSummary] = []
    # Consensus tracking keyed by canonical equity symbol (ticker or cusip)
    consensus_map: dict[str, dict[str, object]] = {}
    # Symbol -> list of notable fund actions for ETF cross-tagging
    symbol_fund_tags: dict[str, list[str]] = {}

    for fund_cfg in inst_cfg.funds:
        sub = (
            fund_13f_df[fund_13f_df["fund_id"] == fund_cfg.fund_id].copy()
            if not fund_13f_df.empty
            else pd.DataFrame()
        )
        if sub.empty:
            fund_summaries.append(
                Fund13FSummary(
                    fund_id=fund_cfg.fund_id,
                    fund_name=fund_cfg.name,
                    manager=fund_cfg.manager,
                    style=fund_cfg.style,
                    cik=fund_cfg.cik,
                )
            )
            continue

        sub["report_date"] = pd.to_datetime(sub["report_date"])
        sub["filing_date"] = pd.to_datetime(sub["filing_date"])
        # Defensive unit guard for any legacy $1,000s cached rows
        eq_sub = sub[(sub["put_call"].fillna("") == "") & (sub["shares"] > 0)]
        if not eq_sub.empty:
            med_px = float((eq_sub["value_usd"] / eq_sub["shares"]).median())
            if 0 < med_px < 1.0:
                sub["value_usd"] = sub["value_usd"] * 1000.0
        dates = sorted(sub["report_date"].dropna().unique(), reverse=True)
        latest_dt = dates[0]
        prior_dt = dates[1] if len(dates) >= 2 else None

        curr_df = sub[sub["report_date"] == latest_dt].copy()
        prev_df = sub[sub["report_date"] == prior_dt].copy() if prior_dt is not None else pd.DataFrame()

        curr_total_usd = float(curr_df["value_usd"].sum())
        prev_total_usd = float(prev_df["value_usd"].sum()) if not prev_df.empty else 0.0
        qoq_val_chg = (
            (curr_total_usd / prev_total_usd - 1.0) if prev_total_usd > 0 else None
        )
        filing_dt_str = (
            pd.Timestamp(curr_df["filing_date"].max()).strftime("%Y-%m-%d")
            if not curr_df["filing_date"].isna().all()
            else None
        )

        curr_map: dict[tuple[str, str], pd.Series] = {
            (str(r["cusip"]), str(r["put_call"] or "")): r for _, r in curr_df.iterrows()
        }
        prev_map: dict[tuple[str, str], pd.Series] = {
            (str(r["cusip"]), str(r["put_call"] or "")): r for _, r in prev_df.iterrows()
        } if not prev_df.empty else {}

        all_keys = set(curr_map.keys()) | set(prev_map.keys())
        changes: list[Fund13FHoldingChange] = []
        new_cnt = add_cnt = trim_cnt = exit_cnt = 0
        short_label = _short_fund_label(fund_cfg.name)
        # Per-fund rollup by canonical symbol (prevents double-counting dual share classes like GOOG + GOOGL)
        fund_canon_rollup: dict[str, dict[str, object]] = {}

        for key in all_keys:
            cusip, put_call = key
            c_row = curr_map.get(key)
            p_row = prev_map.get(key)

            c_val = float(c_row["value_usd"]) if c_row is not None else 0.0
            p_val = float(p_row["value_usd"]) if p_row is not None else 0.0
            c_sh = float(c_row["shares"]) if c_row is not None else 0.0
            p_sh = float(p_row["shares"]) if p_row is not None else 0.0
            c_w = (c_val / curr_total_usd) if curr_total_usd > 0 else 0.0
            p_w = (p_val / prev_total_usd) if prev_total_usd > 0 else 0.0
            ticker = str(
                (c_row["ticker"] if c_row is not None and str(c_row["ticker"]).strip() else "")
                or (p_row["ticker"] if p_row is not None and str(p_row["ticker"]).strip() else "")
            ).strip()
            issuer = str(
                (c_row["issuer_name"] if c_row is not None else "")
                or (p_row["issuer_name"] if p_row is not None else "")
            ).strip()

            share_chg_pct: float | None = None
            if prior_dt is None:
                action = "HOLD"
            elif p_sh <= 0 and c_sh > 0:
                action = "NEW"
                new_cnt += 1
            elif c_sh <= 0 and p_sh > 0:
                action = "EXIT"
                share_chg_pct = -1.0
                exit_cnt += 1
            else:
                share_chg_pct = (c_sh / p_sh - 1.0) if p_sh > 0 else None
                if share_chg_pct is not None and share_chg_pct >= 0.05:
                    action = "ADD"
                    add_cnt += 1
                elif share_chg_pct is not None and share_chg_pct <= -0.05:
                    action = "TRIM"
                    trim_cnt += 1
                else:
                    action = "HOLD"

            item = Fund13FHoldingChange(
                cusip=cusip,
                ticker=ticker,
                issuer_name=issuer,
                put_call=put_call,
                action=action,
                curr_weight=round(c_w, 6),
                prev_weight=round(p_w, 6),
                delta_weight=round(c_w - p_w, 6),
                curr_shares=c_sh,
                prev_shares=p_sh,
                share_change_pct=round(share_chg_pct, 4) if share_chg_pct is not None else None,
                curr_value_m=round(c_val / 1e6, 2),
                prev_value_m=round(p_val / 1e6, 2),
                delta_value_m=round((c_val - p_val) / 1e6, 2),
            )
            changes.append(item)

            if put_call == "":
                canon = _canonical_symbol(ticker) if ticker else cusip
                rec = fund_canon_rollup.setdefault(
                    canon,
                    {
                        "symbol": canon if ticker else cusip,
                        "ticker": canon if ticker else "",
                        "issuer_name": issuer,
                        "c_val": 0.0,
                        "p_val": 0.0,
                        "c_sh": 0.0,
                        "p_sh": 0.0,
                        "c_w": 0.0,
                        "p_w": 0.0,
                    },
                )
                rec["c_val"] = float(rec["c_val"]) + c_val
                rec["p_val"] = float(rec["p_val"]) + p_val
                rec["c_sh"] = float(rec["c_sh"]) + c_sh
                rec["p_sh"] = float(rec["p_sh"]) + p_sh
                rec["c_w"] = float(rec["c_w"]) + c_w
                rec["p_w"] = float(rec["p_w"]) + p_w

        # Feed deduplicated per-fund positions into cross-fund consensus & ETF cross-tags
        for canon, rec in fund_canon_rollup.items():
            rc_val = float(rec["c_val"])  # type: ignore[arg-type]
            rp_val = float(rec["p_val"])  # type: ignore[arg-type]
            rc_sh = float(rec["c_sh"])  # type: ignore[arg-type]
            rp_sh = float(rec["p_sh"])  # type: ignore[arg-type]
            rc_w = float(rec["c_w"])  # type: ignore[arg-type]
            rp_w = float(rec["p_w"])  # type: ignore[arg-type]
            r_ticker = str(rec["ticker"])
            r_issuer = str(rec["issuer_name"])

            r_sh_chg: float | None = None
            if prior_dt is None:
                r_act = "HOLD"
            elif rp_sh <= 0 and rc_sh > 0:
                r_act = "NEW"
            elif rc_sh <= 0 and rp_sh > 0:
                r_act = "EXIT"
                r_sh_chg = -1.0
            else:
                r_sh_chg = (rc_sh / rp_sh - 1.0) if rp_sh > 0 else None
                if r_sh_chg is not None and r_sh_chg >= 0.05:
                    r_act = "ADD"
                elif r_sh_chg is not None and r_sh_chg <= -0.05:
                    r_act = "TRIM"
                else:
                    r_act = "HOLD"

            is_meaningful = max(rc_w, rp_w) >= 0.002 or max(rc_val, rp_val) >= 5e6
            if is_meaningful:
                entry = consensus_map.setdefault(
                    canon,
                    {
                        "symbol": str(rec["symbol"]),
                        "issuer_name": r_issuer,
                        "buy_funds": 0,
                        "sell_funds": 0,
                        "holders_count": 0,
                        "net_delta_value_m": 0.0,
                        "buy_details": [],
                        "sell_details": [],
                    },
                )
                if rc_sh > 0:
                    entry["holders_count"] = int(entry["holders_count"]) + 1
                entry["net_delta_value_m"] = float(entry["net_delta_value_m"]) + (rc_val - rp_val) / 1e6
                tag_txt = f"{short_label}({_format_action_zh(r_act, r_sh_chg)})"
                if r_act in {"NEW", "ADD"}:
                    entry["buy_funds"] = int(entry["buy_funds"]) + 1
                    entry["buy_details"].append(tag_txt)  # type: ignore[union-attr]
                elif r_act in {"TRIM", "EXIT"}:
                    entry["sell_funds"] = int(entry["sell_funds"]) + 1
                    entry["sell_details"].append(tag_txt)  # type: ignore[union-attr]

            if r_ticker and r_act in {"NEW", "ADD", "TRIM", "EXIT"} and max(rc_w, rp_w) >= 0.003:
                symbol_fund_tags.setdefault(canon, []).append(
                    f"{short_label}:{_format_action_zh(r_act, r_sh_chg)}"
                )

        # Keep top 20 current holdings + top 12 largest active moves (NEW/ADD/TRIM/EXIT) so dashboard stays snappy
        curr_sorted = sorted(
            [c for c in changes if c.curr_value_m > 0],
            key=lambda x: x.curr_value_m,
            reverse=True,
        )
        top10_weight = float(sum(c.curr_weight for c in curr_sorted[:10]))

        kept_keys: set[tuple[str, str]] = set()
        kept: list[Fund13FHoldingChange] = []
        for c in curr_sorted[:20]:
            kept_keys.add((c.cusip, c.put_call))
            kept.append(c)

        movers = sorted(
            [c for c in changes if c.action in {"NEW", "ADD", "TRIM", "EXIT"}],
            key=lambda x: abs(x.delta_weight) + abs(x.delta_value_m) / max(curr_total_usd / 1e6, 1.0),
            reverse=True,
        )
        for c in movers[:15]:
            if (c.cusip, c.put_call) not in kept_keys:
                kept_keys.add((c.cusip, c.put_call))
                kept.append(c)

        # Build concise fund highlights
        highlights: list[str] = []
        top_new_add = [c for c in movers if c.action in {"NEW", "ADD"}][:3]
        top_trim_exit = [c for c in movers if c.action in {"TRIM", "EXIT"}][:3]
        if top_new_add:
            lbls = [
                f"{c.ticker or c.issuer_name[:12]}({_format_action_zh(c.action, c.share_change_pct)})"
                for c in top_new_add
            ]
            highlights.append("重点新进/加仓: " + " · ".join(lbls))
        if top_trim_exit:
            lbls = [
                f"{c.ticker or c.issuer_name[:12]}({_format_action_zh(c.action, c.share_change_pct)})"
                for c in top_trim_exit
            ]
            highlights.append("重点减仓/清仓: " + " · ".join(lbls))

        fund_summaries.append(
            Fund13FSummary(
                fund_id=fund_cfg.fund_id,
                fund_name=fund_cfg.name,
                manager=fund_cfg.manager,
                style=fund_cfg.style,
                cik=fund_cfg.cik,
                report_date=pd.Timestamp(latest_dt).strftime("%Y-%m-%d"),
                filing_date=filing_dt_str,
                prior_report_date=pd.Timestamp(prior_dt).strftime("%Y-%m-%d") if prior_dt is not None else None,
                total_value_m=round(curr_total_usd / 1e6, 1),
                prior_value_m=round(prev_total_usd / 1e6, 1),
                qoq_value_change_pct=round(qoq_val_chg, 4) if qoq_val_chg is not None else None,
                positions_count=len(curr_sorted),
                top10_weight=round(top10_weight, 4),
                new_count=new_cnt,
                add_count=add_cnt,
                trim_count=trim_cnt,
                exit_count=exit_cnt,
                highlights=highlights,
                holdings=kept,
            )
        )

    # 2. Build cross-fund consensus buy / sell lists
    consensus_buys: list[ConsensusMove] = []
    consensus_sells: list[ConsensusMove] = []
    for data in consensus_map.values():
        b_cnt = int(data["buy_funds"])  # type: ignore[arg-type]
        s_cnt = int(data["sell_funds"])  # type: ignore[arg-type]
        if b_cnt >= 2 and b_cnt > s_cnt:
            consensus_buys.append(
                ConsensusMove(
                    symbol=str(data["symbol"]),
                    issuer_name=str(data["issuer_name"]),
                    direction="BUY_CONSENSUS",
                    buy_funds=b_cnt,
                    sell_funds=s_cnt,
                    holders_count=int(data["holders_count"]),  # type: ignore[arg-type]
                    net_delta_value_m=round(float(data["net_delta_value_m"]), 1),  # type: ignore[arg-type]
                    fund_details=list(data["buy_details"])[:5],  # type: ignore[arg-type]
                )
            )
        if s_cnt >= 2 and s_cnt > b_cnt:
            consensus_sells.append(
                ConsensusMove(
                    symbol=str(data["symbol"]),
                    issuer_name=str(data["issuer_name"]),
                    direction="SELL_CONSENSUS",
                    buy_funds=b_cnt,
                    sell_funds=s_cnt,
                    holders_count=int(data["holders_count"]),  # type: ignore[arg-type]
                    net_delta_value_m=round(float(data["net_delta_value_m"]), 1),  # type: ignore[arg-type]
                    fund_details=list(data["sell_details"])[:5],  # type: ignore[arg-type]
                )
            )

    consensus_buys.sort(key=lambda x: (-x.buy_funds, -x.net_delta_value_m))
    consensus_sells.sort(key=lambda x: (-x.sell_funds, x.net_delta_value_m))
    consensus_buys = consensus_buys[:10]
    consensus_sells = consensus_sells[:10]

    # 3. Process popular ETF holdings snapshots + diffs + 20D return contribution + 13F cross-tags
    etf_summaries: list[EtfHoldingsSummary] = []
    for etf_cfg in inst_cfg.etfs:
        sub = (
            etf_holdings_df[etf_holdings_df["etf_symbol"] == etf_cfg.symbol].copy()
            if not etf_holdings_df.empty
            else pd.DataFrame()
        )
        etf_px = price_stats.get(etf_cfg.symbol.upper(), {})
        etf_ret_20d = etf_px.get("ret_20d")

        if sub.empty:
            etf_summaries.append(
                EtfHoldingsSummary(
                    symbol=etf_cfg.symbol,
                    name=etf_cfg.name,
                    market=etf_cfg.market,
                    category=etf_cfg.category,
                    last_close=etf_px.get("last_close"),
                    ret_1d=etf_px.get("ret_1d"),
                    ret_5d=etf_px.get("ret_5d"),
                    ret_20d=etf_ret_20d,
                    vol_ratio_20d=etf_px.get("vol_ratio_20d"),
                )
            )
            continue

        sub["snapshot_date"] = pd.to_datetime(sub["snapshot_date"])
        snap_dates = sorted(sub["snapshot_date"].dropna().unique(), reverse=True)
        latest_snap = snap_dates[0]
        prior_snap = snap_dates[1] if len(snap_dates) >= 2 else None

        curr_etf = sub[sub["snapshot_date"] == latest_snap].sort_values("rank")
        prev_etf = (
            sub[sub["snapshot_date"] == prior_snap].sort_values("rank")
            if prior_snap is not None
            else pd.DataFrame()
        )
        prev_lookup = (
            {str(r["holding_symbol"]): r for _, r in prev_etf.iterrows()}
            if not prev_etf.empty
            else {}
        )

        # Decode top sector weights
        top_sectors: list[str] = []
        raw_sec_json = str(curr_etf["top_sectors_json"].iloc[0] or "[]")
        try:
            sec_list = json.loads(raw_sec_json)
            for item in sec_list[:3]:
                k = str(item.get("sector", ""))
                w = float(item.get("weight", 0.0))
                top_sectors.append(f"{SECTOR_LABELS_ZH.get(k, k)} {w * 100:.1f}%")
        except Exception:  # noqa: BLE001
            top_sectors = []

        etf_changes: list[EtfHoldingChange] = []
        seen_syms: set[str] = set()
        for _, r in curr_etf.iterrows():
            h_sym = str(r["holding_symbol"])
            seen_syms.add(h_sym)
            w = float(r["weight"])
            rk = int(r["rank"])
            p_row = prev_lookup.get(h_sym)

            prev_w: float | None = None
            prev_rk: int | None = None
            rk_chg: int | None = None
            delta_bps: float | None = None
            if prior_snap is None:
                status = "SNAPSHOT"
            elif p_row is None:
                status = "NEW"
                delta_bps = round(w * 10_000.0, 1)
            else:
                prev_w = float(p_row["weight"])
                prev_rk = int(p_row["rank"])
                rk_chg = prev_rk - rk
                delta_bps = round((w - prev_w) * 10_000.0, 1)
                if delta_bps >= 5.0:
                    status = "UP"
                elif delta_bps <= -5.0:
                    status = "DOWN"
                else:
                    status = "STEADY"

            canon_h = _canonical_symbol(h_sym)
            h_px = price_stats.get(h_sym.upper()) or price_stats.get(canon_h, {})
            h_r1 = h_px.get("ret_1d")
            h_r20 = h_px.get("ret_20d")
            contrib_bps = round(w * h_r20 * 10_000.0, 1) if h_r20 is not None else None
            drift_bps = (
                round(w * (h_r20 - etf_ret_20d) * 10_000.0, 1)
                if (h_r20 is not None and etf_ret_20d is not None)
                else None
            )

            f_tags = symbol_fund_tags.get(canon_h, [])[:3]
            etf_changes.append(
                EtfHoldingChange(
                    rank=rk,
                    prev_rank=prev_rk,
                    rank_change=rk_chg,
                    holding_symbol=h_sym,
                    holding_name=str(r["holding_name"]),
                    weight=round(w, 6),
                    prev_weight=round(prev_w, 6) if prev_w is not None else None,
                    delta_weight_bps=delta_bps,
                    status=status,
                    ret_1d=round(h_r1, 4) if h_r1 is not None else None,
                    ret_20d=round(h_r20, 4) if h_r20 is not None else None,
                    contrib_20d_bps=contrib_bps,
                    implied_drift_bps=drift_bps,
                    fund_signals=f_tags,
                )
            )

        # Include holdings dropped out of Top-10 when comparing two snapshots
        if prior_snap is not None:
            for p_sym, p_row in prev_lookup.items():
                if p_sym not in seen_syms:
                    pw = float(p_row["weight"])
                    etf_changes.append(
                        EtfHoldingChange(
                            rank=99,
                            prev_rank=int(p_row["rank"]),
                            rank_change=None,
                            holding_symbol=p_sym,
                            holding_name=str(p_row["holding_name"]),
                            weight=0.0,
                            prev_weight=round(pw, 6),
                            delta_weight_bps=round(-pw * 10_000.0, 1),
                            status="EXIT",
                            fund_signals=symbol_fund_tags.get(_canonical_symbol(p_sym), [])[:3],
                        )
                    )

        top10_w = float(curr_etf["weight"].sum())
        # Build readable change highlight for the overview table
        if prior_snap is not None:
            new_h = [h.holding_symbol for h in etf_changes if h.status == "NEW"]
            exit_h = [h.holding_symbol for h in etf_changes if h.status == "EXIT"]
            big_mv = sorted(
                [h for h in etf_changes if h.delta_weight_bps is not None and abs(h.delta_weight_bps) >= 5.0],
                key=lambda x: abs(x.delta_weight_bps or 0.0),
                reverse=True,
            )[:2]
            parts: list[str] = []
            if new_h:
                parts.append(f"新进: {','.join(new_h)}")
            if exit_h:
                parts.append(f"调出: {','.join(exit_h)}")
            if big_mv:
                parts.append(
                    "权重变动: "
                    + " · ".join(f"{h.holding_symbol}({h.delta_weight_bps:+.0f}bps)" for h in big_mv)
                )
            change_summary = " ｜ ".join(parts) if parts else "较上期快照权重稳定"
        else:
            drifts = sorted(
                [h for h in etf_changes if h.implied_drift_bps is not None],
                key=lambda x: abs(x.implied_drift_bps or 0.0),
                reverse=True,
            )[:2]
            if drifts:
                change_summary = (
                    "20日价格漂移: "
                    + " · ".join(f"{h.holding_symbol}({h.implied_drift_bps:+.0f}bps)" for h in drifts)
                )
            else:
                change_summary = "已建首期基准快照（下次同步起自动对比权重变动）"

        etf_summaries.append(
            EtfHoldingsSummary(
                symbol=etf_cfg.symbol,
                name=etf_cfg.name,
                market=etf_cfg.market,
                category=etf_cfg.category,
                snapshot_date=pd.Timestamp(latest_snap).strftime("%Y-%m-%d"),
                prior_snapshot_date=pd.Timestamp(prior_snap).strftime("%Y-%m-%d") if prior_snap is not None else None,
                has_snapshot_diff=prior_snap is not None,
                top10_weight=round(top10_w, 4),
                top_sectors=top_sectors,
                last_close=etf_px.get("last_close"),
                ret_1d=etf_px.get("ret_1d"),
                ret_5d=etf_px.get("ret_5d"),
                ret_20d=etf_ret_20d,
                vol_ratio_20d=etf_px.get("vol_ratio_20d"),
                change_summary=change_summary,
                holdings=etf_changes,
            )
        )

    # 4. Build concise Markdown summary for CLI & optional webhook notifications
    md_lines = [
        "### 🏛️ 顶级基金 13F 持仓变动 & 热门 ETF 持仓追踪",
        f"- **监测日期**: `{ref_dt.isoformat()}`",
        "",
        "#### 1. 跨机构 13F 共识变动（最新一季 vs 上一季）",
    ]
    if consensus_buys:
        md_lines.append("- **📈 多家机构共同新建/加仓**:")
        for c in consensus_buys[:5]:
            md_lines.append(
                f"  - `{c.symbol}` ({c.issuer_name}): **{c.buy_funds} 家买入** ｜ "
                f"{' · '.join(c.fund_details)} ｜ 净值变动 `${c.net_delta_value_m:+,.1f}M`"
            )
    if consensus_sells:
        md_lines.append("- **📉 多家机构共同减仓/清仓**:")
        for c in consensus_sells[:5]:
            md_lines.append(
                f"  - `{c.symbol}` ({c.issuer_name}): **{c.sell_funds} 家减持** ｜ "
                f"{' · '.join(c.fund_details)} ｜ 净值变动 `${c.net_delta_value_m:+,.1f}M`"
            )
    if not consensus_buys and not consensus_sells:
        md_lines.append("- 暂无跨机构共识数据（请先运行 `uv run quant holdings --sync`）。")

    md_lines.extend(["", "#### 2. 各大顶级基金最新 13F 调仓摘要"])
    for f in fund_summaries:
        if f.report_date is None:
            continue
        hl = " ｜ ".join(f.highlights) if f.highlights else "持股整体稳定"
        md_lines.append(
            f"- **{f.fund_name}** (`{f.report_date}` · `${f.total_value_m:,.0f}M` · "
            f"新建 {f.new_count} / 加仓 {f.add_count} / 减仓 {f.trim_count} / 清仓 {f.exit_count}): {hl}"
        )

    md_lines.extend(["", "#### 3. 热门 ETF 前十大重仓与变动摘要"])
    for e in etf_summaries:
        if not e.holdings:
            continue
        top3 = " · ".join(f"{h.holding_symbol}({h.weight * 100:.1f}%)" for h in e.holdings[:3])
        r20_s = f"{e.ret_20d * 100:+.2f}%" if e.ret_20d is not None else "N/A"
        md_lines.append(
            f"- **`{e.symbol}` {e.name}** (`Top10={e.top10_weight * 100:.1f}%`, 20日 `{r20_s}`): "
            f"前三 {top3} ｜ {e.change_summary}"
        )

    return HoldingsMonitorReport(
        as_of_date=ref_dt.isoformat(),
        funds=fund_summaries,
        consensus_buys=consensus_buys,
        consensus_sells=consensus_sells,
        etfs=etf_summaries,
        markdown_summary="\n".join(md_lines),
    )
