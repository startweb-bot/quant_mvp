from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd
from pydantic import BaseModel, Field

from quant_mvp.config import InstitutionalConfig
from quant_mvp.watch.holdings_monitor import CROSS_LIST_ALIASES


class FundOptionBet(BaseModel):
    fund_id: str
    fund_name: str
    fund_stance: str  # short_contrarian | long_short | long_biased
    report_date: str
    put_call: str  # PUT | CALL
    symbol: str
    issuer_name: str
    value_usd_m: float
    weight: float
    action: str  # NEW | ADD | TRIM | HOLD


class StockBullBearRow(BaseModel):
    symbol: str
    name: str
    market: str
    group: str
    snapshot_date: str | None = None
    # Short Interest (FINRA)
    short_pct_float: float | None = None
    short_ratio_dtc: float | None = None
    short_change_mom_pct: float | None = None
    short_interest_date: str = ""
    delta_short_pct_snap: float | None = None
    short_risk_level: str = "LOW"  # HIGH | ELEVATED | LOW
    # Options Put/Call Bull vs Bear Ratio
    opt_bull_pct: float | None = None
    opt_bear_pct: float | None = None
    put_call_oi_ratio: float | None = None
    put_call_vol_ratio: float | None = None
    delta_pc_oi_snap: float | None = None
    # Analyst 4-month Bull / Hold / Bear Ratio & Changes
    anl_bull_0m: float | None = None
    anl_hold_0m: float | None = None
    anl_bear_0m: float | None = None
    anl_total_0m: int = 0
    anl_bull_chg_1m: float | None = None
    anl_bear_chg_1m: float | None = None
    anl_bull_chg_3m: float | None = None
    anl_bear_chg_3m: float | None = None
    # Institutional 13F Bull vs Bear Overlay
    fund_bull_cnt: int = 0
    fund_bear_cnt: int = 0
    fund_put_cnt: int = 0
    sentiment_tag: str = "⚖️ 多空均衡"
    sentiment_level: str = "NEUTRAL"  # BULL | BEAR | SQUEEZE | NEUTRAL


class BullBearShortReport(BaseModel):
    as_of_date: str
    stocks: list[StockBullBearRow] = Field(default_factory=list)
    option_bets: list[FundOptionBet] = Field(default_factory=list)
    top_shorted: list[StockBullBearRow] = Field(default_factory=list)
    biggest_short_surge: list[StockBullBearRow] = Field(default_factory=list)
    bearish_options: list[StockBullBearRow] = Field(default_factory=list)
    total_put_bets: int = 0
    total_call_bets: int = 0
    total_put_usd_m: float = 0.0
    total_call_usd_m: float = 0.0
    markdown_summary: str = ""


def _opt_float(val: object) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _canon(sym: str) -> str:
    s = str(sym or "").strip().upper()
    return CROSS_LIST_ALIASES.get(s, s)


def build_bull_bear_report(
    inst_cfg: InstitutionalConfig,
    sentiment_df: pd.DataFrame,
    fund_13f_df: pd.DataFrame,
    reference_date: date | None = None,
) -> BullBearShortReport:
    """Build consolidated Big Shorts/Bulls 13F option bets, Stock Short Interest, and Bull/Bear ratio changes."""
    ref_dt = reference_date or datetime.now(UTC).date()
    fund_cfg_map = inst_cfg.fund_by_id()

    # 1. Extract 13F PUT (Big Short) & CALL (Bull) option bets + per-stock bull/bear fund counts
    option_bets: list[FundOptionBet] = []
    sym_bull_funds: dict[str, set[str]] = {}
    sym_bear_funds: dict[str, set[str]] = {}
    sym_put_funds: dict[str, set[str]] = {}

    if not fund_13f_df.empty:
        f13 = fund_13f_df.copy()
        f13["report_date"] = pd.to_datetime(f13["report_date"])
        for fid, grp in f13.groupby("fund_id"):
            fid_s = str(fid)
            f_cfg = fund_cfg_map.get(fid_s)
            f_name = f_cfg.name if f_cfg else str(grp["fund_name"].iloc[0])
            f_stance = f_cfg.stance if f_cfg else "long_biased"

            # Defensive $1000s unit guard
            eq_g = grp[(grp["put_call"].fillna("") == "") & (grp["shares"] > 0)]
            if not eq_g.empty:
                med_px = float((eq_g["value_usd"] / eq_g["shares"]).median())
                if 0 < med_px < 1.0:
                    grp = grp.copy()
                    grp["value_usd"] = grp["value_usd"] * 1000.0

            dts = sorted(grp["report_date"].dropna().unique(), reverse=True)
            if not dts:
                continue
            lat_dt = dts[0]
            prev_dt = dts[1] if len(dts) >= 2 else None
            curr = grp[grp["report_date"] == lat_dt]
            prev = grp[grp["report_date"] == prev_dt] if prev_dt is not None else pd.DataFrame()
            prev_sh = {
                (str(r["cusip"]), str(r["put_call"] or "")): float(r["shares"])
                for _, r in prev.iterrows()
            } if not prev.empty else {}
            tot_val = float(curr["value_usd"].sum())

            for _, r in curr.iterrows():
                pc = str(r.get("put_call") or "").upper()
                cusip = str(r["cusip"])
                ticker = str(r.get("ticker") or "").strip()
                issuer = str(r.get("issuer_name") or "").strip()
                c_sh = float(r.get("shares") or 0.0)
                p_sh = prev_sh.get((cusip, pc), 0.0)
                val_m = round(float(r.get("value_usd") or 0.0) / 1e6, 2)
                w = float(r.get("value_usd") or 0.0) / tot_val if tot_val > 0 else 0.0

                if prev_dt is None:
                    act = "HOLD"
                elif p_sh <= 0 and c_sh > 0:
                    act = "NEW"
                elif p_sh > 0 and (c_sh / p_sh - 1.0) >= 0.05:
                    act = "ADD"
                elif p_sh > 0 and (c_sh / p_sh - 1.0) <= -0.05:
                    act = "TRIM"
                else:
                    act = "HOLD"

                canon_t = _canon(ticker) if ticker else ""
                if pc in {"PUT", "CALL"} and val_m >= 1.0:
                    option_bets.append(
                        FundOptionBet(
                            fund_id=fid_s,
                            fund_name=f_name,
                            fund_stance=f_stance,
                            report_date=pd.Timestamp(lat_dt).strftime("%Y-%m-%d"),
                            put_call=pc,
                            symbol=ticker or cusip,
                            issuer_name=issuer,
                            value_usd_m=val_m,
                            weight=round(w, 5),
                            action=act,
                        )
                    )
                    if canon_t:
                        if pc == "PUT":
                            sym_bear_funds.setdefault(canon_t, set()).add(fid_s)
                            sym_put_funds.setdefault(canon_t, set()).add(fid_s)
                        else:
                            sym_bull_funds.setdefault(canon_t, set()).add(fid_s)
                elif pc == "" and canon_t:
                    if act in {"NEW", "ADD"}:
                        sym_bull_funds.setdefault(canon_t, set()).add(fid_s)
                    elif act == "TRIM":
                        sym_bear_funds.setdefault(canon_t, set()).add(fid_s)

            # Exited common stock positions count toward bear funds
            if not prev.empty:
                curr_keys = {(str(r["cusip"]), str(r.get("put_call") or "")) for _, r in curr.iterrows()}
                for _, pr in prev.iterrows():
                    if str(pr.get("put_call") or "") == "" and (str(pr["cusip"]), "") not in curr_keys:
                        t_ex = str(pr.get("ticker") or "").strip()
                        if t_ex:
                            sym_bear_funds.setdefault(_canon(t_ex), set()).add(fid_s)

    option_bets.sort(key=lambda b: (0 if b.put_call == "PUT" else 1, -b.value_usd_m))
    tot_puts = sum(1 for b in option_bets if b.put_call == "PUT")
    tot_calls = sum(1 for b in option_bets if b.put_call == "CALL")
    tot_put_m = round(sum(b.value_usd_m for b in option_bets if b.put_call == "PUT"), 1)
    tot_call_m = round(sum(b.value_usd_m for b in option_bets if b.put_call == "CALL"), 1)

    # 2. Process per-stock Short Interest, Options Put/Call ratio, and 4M Analyst Bull/Bear changes
    stock_rows: list[StockBullBearRow] = []
    for st in inst_cfg.sentiment_stocks:
        sub = (
            sentiment_df[sentiment_df["symbol"] == st.symbol].sort_values("snapshot_date", ascending=False)
            if not sentiment_df.empty
            else pd.DataFrame()
        )
        if sub.empty:
            continue
        cur = sub.iloc[0]
        prv = sub.iloc[1] if len(sub) >= 2 else None

        sp = _opt_float(cur.get("short_pct_float"))
        dtc = _opt_float(cur.get("short_ratio_dtc"))
        smom = _opt_float(cur.get("short_change_mom_pct"))
        pc_oi = _opt_float(cur.get("put_call_oi_ratio"))
        pc_vol = _opt_float(cur.get("put_call_vol_ratio"))
        obull = _opt_float(cur.get("opt_bull_pct"))
        obear = _opt_float(cur.get("opt_bear_pct"))
        ab0 = _opt_float(cur.get("anl_bull_0m"))
        ah0 = _opt_float(cur.get("anl_hold_0m"))
        abr0 = _opt_float(cur.get("anl_bear_0m"))
        atot = int(cur.get("anl_total_0m") or 0)
        ab_c1 = _opt_float(cur.get("anl_bull_chg_1m"))
        abr_c1 = _opt_float(cur.get("anl_bear_chg_1m"))
        ab_c3 = _opt_float(cur.get("anl_bull_chg_3m"))
        abr_c3 = _opt_float(cur.get("anl_bear_chg_3m"))

        d_sp = None
        d_pc = None
        if prv is not None:
            p_sp = _opt_float(prv.get("short_pct_float"))
            p_pc = _opt_float(prv.get("put_call_oi_ratio"))
            if sp is not None and p_sp is not None:
                d_sp = round(sp - p_sp, 5)
            if pc_oi is not None and p_pc is not None:
                d_pc = round(pc_oi - p_pc, 4)

        if (sp is not None and sp >= 0.08) or (dtc is not None and dtc >= 4.0):
            s_risk = "HIGH"
        elif (sp is not None and sp >= 0.04) or (smom is not None and smom >= 0.15):
            s_risk = "ELEVATED"
        else:
            s_risk = "LOW"

        c_key = _canon(st.symbol)
        fb_cnt = len(sym_bull_funds.get(c_key, set()))
        fr_cnt = len(sym_bear_funds.get(c_key, set()))
        fp_cnt = len(sym_put_funds.get(c_key, set()))

        if s_risk == "HIGH":
            s_tag, s_lvl = "🔥 高做空/轧空区", "SQUEEZE"
        elif (smom is not None and smom >= 0.15) or (abr_c1 is not None and abr_c1 >= 0.03):
            s_tag, s_lvl = "🐻 空头加码警戒", "BEAR"
        elif pc_oi is not None and pc_oi >= 1.0:
            s_tag, s_lvl = "⚠️ 期权偏空对冲", "BEAR"
        elif (ab0 is not None and ab0 >= 0.78) and (pc_oi is None or pc_oi <= 0.75):
            s_tag, s_lvl = "🐂 强多头一致", "BULL"
        else:
            s_tag, s_lvl = "⚖️ 多空均衡", "NEUTRAL"

        stock_rows.append(
            StockBullBearRow(
                symbol=st.symbol,
                name=st.name,
                market=st.market,
                group=st.group,
                snapshot_date=pd.Timestamp(cur["snapshot_date"]).strftime("%Y-%m-%d"),
                short_pct_float=sp,
                short_ratio_dtc=dtc,
                short_change_mom_pct=smom,
                short_interest_date=str(cur.get("short_interest_date") or ""),
                delta_short_pct_snap=d_sp,
                short_risk_level=s_risk,
                opt_bull_pct=obull,
                opt_bear_pct=obear,
                put_call_oi_ratio=pc_oi,
                put_call_vol_ratio=pc_vol,
                delta_pc_oi_snap=d_pc,
                anl_bull_0m=ab0,
                anl_hold_0m=ah0,
                anl_bear_0m=abr0,
                anl_total_0m=atot,
                anl_bull_chg_1m=ab_c1,
                anl_bear_chg_1m=abr_c1,
                anl_bull_chg_3m=ab_c3,
                anl_bear_chg_3m=abr_c3,
                fund_bull_cnt=fb_cnt,
                fund_bear_cnt=fr_cnt,
                fund_put_cnt=fp_cnt,
                sentiment_tag=s_tag,
                sentiment_level=s_lvl,
            )
        )

    stock_rows.sort(key=lambda r: (-(r.short_pct_float if r.short_pct_float is not None else -1.0), r.symbol))
    top_shorted = [r for r in stock_rows if r.short_pct_float is not None][:6]
    short_surge = sorted(
        [r for r in stock_rows if r.short_change_mom_pct is not None],
        key=lambda r: float(r.short_change_mom_pct or 0.0),
        reverse=True,
    )[:6]
    bear_opts = sorted(
        [r for r in stock_rows if r.put_call_oi_ratio is not None],
        key=lambda r: float(r.put_call_oi_ratio or 0.0),
        reverse=True,
    )[:6]

    md_lines = [
        "### 🐂🐻 大空头与多头动向 · 个股做空比例 & 多空比例变化",
        f"- **监测日期**: `{ref_dt.isoformat()}` ｜ 13F 期权押注: **PUT 看空 `{tot_puts}` 笔 (`${tot_put_m:.1f}M`)** vs **CALL 看多 `{tot_calls}` 笔 (`${tot_call_m:.1f}M`)**",
        "",
        "#### 1. 流通股做空比例最高 Top 6（含回补天数 & 单月做空变动）",
    ]
    for r in top_shorted:
        mom_s = f"{r.short_change_mom_pct * 100:+.1f}%" if r.short_change_mom_pct is not None else "—"
        pc_s = f"{r.put_call_oi_ratio:.2f}" if r.put_call_oi_ratio is not None else "—"
        md_lines.append(
            f"- **`{r.symbol}` {r.name}**: 做空比例 **{(r.short_pct_float or 0) * 100:.2f}%** ｜ "
            f"回补 `{r.short_ratio_dtc or 0:.1f}天` ｜ 单月做空变动 `{mom_s}` ｜ 期权 P/C `{pc_s}` ｜ {r.sentiment_tag}"
        )

    md_lines.extend(["", "#### 2. 单月做空仓位激增 Top 6（空头正在加码）"])
    for r in short_surge:
        md_lines.append(
            f"- **`{r.symbol}` {r.name}**: 单月做空股数 **{(r.short_change_mom_pct or 0) * 100:+.1f}%** "
            f"（当前做空占比 `{(r.short_pct_float or 0) * 100:.2f}%`）"
        )

    if option_bets:
        md_lines.extend(["", "#### 3. 顶级基金 13F PUT(看空) / CALL(看多) 期权押注"])
        for b in option_bets[:10]:
            tag = "🐻 PUT看空" if b.put_call == "PUT" else "🐂 CALL看多"
            md_lines.append(
                f"- **{b.fund_name}** (`{b.report_date}`): {tag} **`{b.symbol}`** ({b.issuer_name}) — `${b.value_usd_m:.1f}M` (`{b.action}`)"
            )

    return BullBearShortReport(
        as_of_date=ref_dt.isoformat(),
        stocks=stock_rows,
        option_bets=option_bets[:30],
        top_shorted=top_shorted,
        biggest_short_surge=short_surge,
        bearish_options=bear_opts,
        total_put_bets=tot_puts,
        total_call_bets=tot_calls,
        total_put_usd_m=tot_put_m,
        total_call_usd_m=tot_call_m,
        markdown_summary="\n".join(md_lines),
    )
