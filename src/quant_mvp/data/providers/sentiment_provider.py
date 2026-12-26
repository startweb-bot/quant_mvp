from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import yfinance as yf

SENTIMENT_COLUMNS = [
    "snapshot_date",
    "symbol",
    "short_pct_float",
    "short_ratio_dtc",
    "shares_short",
    "shares_short_prior",
    "short_change_mom_pct",
    "short_interest_date",
    "call_oi",
    "put_oi",
    "put_call_oi_ratio",
    "call_vol",
    "put_vol",
    "put_call_vol_ratio",
    "opt_bull_pct",
    "opt_bear_pct",
    "anl_bull_0m",
    "anl_hold_0m",
    "anl_bear_0m",
    "anl_total_0m",
    "anl_bull_1m",
    "anl_bear_1m",
    "anl_bull_2m",
    "anl_bear_2m",
    "anl_bull_3m",
    "anl_bear_3m",
    "anl_bull_chg_1m",
    "anl_bear_chg_1m",
    "anl_bull_chg_3m",
    "anl_bear_chg_3m",
    "updated_at",
]


def _safe_float(val: object) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _parse_rec_period(rec_df: pd.DataFrame | None, period: str) -> tuple[float | None, float | None, float | None, int]:
    """Return (bull_pct, hold_pct, bear_pct, total_analysts) for a given period like '0m', '-1m'."""
    if rec_df is None or rec_df.empty or "period" not in rec_df.columns:
        return (None, None, None, 0)
    sub = rec_df[rec_df["period"] == period]
    if sub.empty:
        return (None, None, None, 0)
    r = sub.iloc[0]
    sb = int(r.get("strongBuy") or 0)
    b = int(r.get("buy") or 0)
    h = int(r.get("hold") or 0)
    s = int(r.get("sell") or 0)
    ss = int(r.get("strongSell") or 0)
    tot = sb + b + h + s + ss
    if tot <= 0:
        return (None, None, None, 0)
    return (
        round((sb + b) / tot, 4),
        round(h / tot, 4),
        round((s + ss) / tot, 4),
        tot,
    )


class StockSentimentProvider:
    """Zero-API-key short interest, options Put/Call bull-bear ratio, and 4-month rating trend provider."""

    def fetch_snapshot(
        self,
        symbol: str,
        market: str = "US",
        snapshot_date: date | None = None,
    ) -> pd.DataFrame:
        t = yf.Ticker(symbol)
        now_ts = pd.Timestamp(datetime.now(UTC))
        snap_dt = snapshot_date or now_ts.date()

        short_pct = short_dtc = sh_short = sh_prior = short_mom = None
        short_dt_str = ""
        try:
            info = t.info or {}
            short_pct = _safe_float(info.get("shortPercentOfFloat"))
            short_dtc = _safe_float(info.get("shortRatio"))
            sh_short = _safe_float(info.get("sharesShort"))
            sh_prior = _safe_float(info.get("sharesShortPriorMonth"))
            if sh_short is not None and sh_prior is not None and sh_prior > 0:
                short_mom = round(sh_short / sh_prior - 1.0, 4)
            dsi = info.get("dateShortInterest")
            if dsi is not None and isinstance(dsi, (int, float)) and dsi > 0:
                short_dt_str = datetime.fromtimestamp(int(dsi), tz=UTC).date().isoformat()
        except Exception:  # noqa: BLE001
            pass

        # Options Put/Call OI & Volume (US equities with listed options, nearest 2 expiries)
        call_oi = put_oi = call_vol = put_vol = 0
        pc_oi_ratio = pc_vol_ratio = opt_bull = opt_bear = None
        if market == "US":
            try:
                exps = list(t.options or [])[:2]
                for exp in exps:
                    ch = t.option_chain(exp)
                    if ch.calls is not None and not ch.calls.empty:
                        call_oi += int(ch.calls["openInterest"].fillna(0).sum())
                        call_vol += int(ch.calls["volume"].fillna(0).sum())
                    if ch.puts is not None and not ch.puts.empty:
                        put_oi += int(ch.puts["openInterest"].fillna(0).sum())
                        put_vol += int(ch.puts["volume"].fillna(0).sum())
                if call_oi > 0:
                    pc_oi_ratio = round(put_oi / call_oi, 4)
                if call_vol > 0:
                    pc_vol_ratio = round(put_vol / call_vol, 4)
                if call_oi + put_oi > 0:
                    opt_bull = round(call_oi / (call_oi + put_oi), 4)
                    opt_bear = round(put_oi / (call_oi + put_oi), 4)
            except Exception:  # noqa: BLE001
                pass

        # Analyst Bull / Hold / Bear ratio over last 4 months (0m, -1m, -2m, -3m)
        try:
            rec_df = t.recommendations_summary
        except Exception:  # noqa: BLE001
            rec_df = None
        b0, h0, br0, tot0 = _parse_rec_period(rec_df, "0m")
        b1, _, br1, _ = _parse_rec_period(rec_df, "-1m")
        b2, _, br2, _ = _parse_rec_period(rec_df, "-2m")
        b3, _, br3, _ = _parse_rec_period(rec_df, "-3m")

        row = {
            "snapshot_date": pd.Timestamp(snap_dt),
            "symbol": symbol,
            "short_pct_float": round(short_pct, 5) if short_pct is not None else None,
            "short_ratio_dtc": round(short_dtc, 2) if short_dtc is not None else None,
            "shares_short": sh_short,
            "shares_short_prior": sh_prior,
            "short_change_mom_pct": short_mom,
            "short_interest_date": short_dt_str,
            "call_oi": int(call_oi),
            "put_oi": int(put_oi),
            "put_call_oi_ratio": pc_oi_ratio,
            "call_vol": int(call_vol),
            "put_vol": int(put_vol),
            "put_call_vol_ratio": pc_vol_ratio,
            "opt_bull_pct": opt_bull,
            "opt_bear_pct": opt_bear,
            "anl_bull_0m": b0,
            "anl_hold_0m": h0,
            "anl_bear_0m": br0,
            "anl_total_0m": int(tot0),
            "anl_bull_1m": b1,
            "anl_bear_1m": br1,
            "anl_bull_2m": b2,
            "anl_bear_2m": br2,
            "anl_bull_3m": b3,
            "anl_bear_3m": br3,
            "anl_bull_chg_1m": round(b0 - b1, 4) if (b0 is not None and b1 is not None) else None,
            "anl_bear_chg_1m": round(br0 - br1, 4) if (br0 is not None and br1 is not None) else None,
            "anl_bull_chg_3m": round(b0 - b3, 4) if (b0 is not None and b3 is not None) else None,
            "anl_bear_chg_3m": round(br0 - br3, 4) if (br0 is not None and br3 is not None) else None,
            "updated_at": now_ts,
        }
        return pd.DataFrame([row])[SENTIMENT_COLUMNS]
