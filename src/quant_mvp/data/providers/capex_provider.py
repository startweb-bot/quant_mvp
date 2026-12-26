from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import yfinance as yf

CAPEX_COLUMNS = [
    "symbol",
    "quarter_end",
    "capex_usd_b",
    "revenue_usd_b",
    "capex_to_rev",
    "updated_at",
]


def _pick_row_label(df: pd.DataFrame | None, keywords: tuple[str, ...]) -> object | None:
    if df is None or df.empty:
        return None
    for kw in keywords:
        for idx in df.index:
            if kw in str(idx).lower():
                return idx
    return None


class HyperscalerCapExProvider:
    """Zero-API-key quarterly Capital Expenditure & Revenue provider for cloud hyperscalers via yfinance."""

    def fetch_quarterly_capex(self, symbol: str) -> pd.DataFrame:
        t = yf.Ticker(symbol)
        now_ts = pd.Timestamp(datetime.now(UTC))

        try:
            cf = t.quarterly_cashflow
        except Exception:  # noqa: BLE001
            cf = None
        try:
            inc = t.quarterly_income_stmt
        except Exception:  # noqa: BLE001
            inc = None

        capex_lbl = _pick_row_label(cf, ("capital expenditure", "purchase of property", "capex"))
        if capex_lbl is None or cf is None:
            return pd.DataFrame(columns=CAPEX_COLUMNS)

        rev_lbl = _pick_row_label(inc, ("total revenue", "operating revenue", "revenue"))
        rev_map: dict[str, float] = {}
        if rev_lbl is not None and inc is not None:
            for col in inc.columns:
                val = inc.loc[rev_lbl, col]
                if pd.notna(val) and np.isfinite(float(val)) and float(val) > 0:
                    rev_map[pd.Timestamp(col).strftime("%Y-%m-%d")] = float(val) / 1e9

        rows: list[dict[str, object]] = []
        for col in cf.columns:
            raw_v = cf.loc[capex_lbl, col]
            if pd.isna(raw_v) or not np.isfinite(float(raw_v)):
                continue
            capex_b = round(abs(float(raw_v)) / 1e9, 3)
            if capex_b <= 0:
                continue
            q_dt = pd.Timestamp(col)
            q_key = q_dt.strftime("%Y-%m-%d")
            rev_b = round(rev_map[q_key], 3) if q_key in rev_map else None
            ratio = round(capex_b / rev_b, 4) if (rev_b is not None and rev_b > 0) else None
            rows.append(
                {
                    "symbol": symbol,
                    "quarter_end": q_dt,
                    "capex_usd_b": capex_b,
                    "revenue_usd_b": rev_b,
                    "capex_to_rev": ratio,
                    "updated_at": now_ts,
                }
            )

        if not rows:
            return pd.DataFrame(columns=CAPEX_COLUMNS)
        return pd.DataFrame(rows)[CAPEX_COLUMNS].sort_values("quarter_end", ascending=False).reset_index(drop=True)
