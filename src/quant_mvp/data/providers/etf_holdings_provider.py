from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pandas as pd
import yfinance as yf

ETF_HOLDINGS_COLUMNS = [
    "snapshot_date",
    "etf_symbol",
    "holding_symbol",
    "holding_name",
    "weight",
    "rank",
    "top_sectors_json",
]


def _normalize_holding_symbol(sym: str) -> str:
    s = str(sym or "").strip().upper()
    if s.startswith("0") and s.endswith(".HK") and len(s) == 7:
        # Already 4-digit HK format like 0700.HK
        return s
    return s


class EtfHoldingsProvider:
    """Zero-API-key popular ETF holdings & sector breakdown provider via yfinance funds_data."""

    def fetch_snapshot(
        self,
        etf_symbol: str,
        provider_symbol: str | None = None,
        snapshot_date: date | None = None,
    ) -> pd.DataFrame:
        snap_dt = snapshot_date or datetime.now(UTC).date()
        ticker = yf.Ticker(provider_symbol or etf_symbol)
        fd = ticker.funds_data
        top_df = fd.top_holdings
        if top_df is None or top_df.empty:
            return pd.DataFrame(columns=ETF_HOLDINGS_COLUMNS)

        sectors_raw = fd.sector_weightings or {}
        top_sectors = sorted(
            [(str(k), float(v)) for k, v in sectors_raw.items() if v is not None and float(v) > 0.001],
            key=lambda kv: kv[1],
            reverse=True,
        )[:4]
        sectors_json = json.dumps(
            [{"sector": k, "weight": round(v, 4)} for k, v in top_sectors],
            ensure_ascii=False,
        )

        rows: list[dict[str, object]] = []
        for rank_idx, (hold_sym, row) in enumerate(top_df.iterrows(), start=1):
            w_val = row.get("Holding Percent")
            if w_val is None or pd.isna(w_val):
                continue
            rows.append(
                {
                    "snapshot_date": pd.Timestamp(snap_dt),
                    "etf_symbol": etf_symbol,
                    "holding_symbol": _normalize_holding_symbol(str(hold_sym)),
                    "holding_name": str(row.get("Name") or hold_sym).strip(),
                    "weight": float(w_val),
                    "rank": int(rank_idx),
                    "top_sectors_json": sectors_json,
                }
            )
        if not rows:
            return pd.DataFrame(columns=ETF_HOLDINGS_COLUMNS)
        return pd.DataFrame(rows)[ETF_HOLDINGS_COLUMNS]
