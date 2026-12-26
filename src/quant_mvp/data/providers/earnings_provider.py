from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import yfinance as yf

EARNINGS_COLUMNS = [
    "symbol",
    "earnings_date",
    "eps_estimate",
    "reported_eps",
    "surprise_pct",
    "is_upcoming",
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


class EarningsCalendarProvider:
    """Zero-API-key US & HK earnings date, EPS consensus, and surprise provider via yfinance."""

    def fetch_stock_earnings(
        self,
        symbol: str,
        provider_symbol: str | None = None,
        limit: int = 8,
    ) -> pd.DataFrame:
        ticker = yf.Ticker(provider_symbol or symbol)
        now_ts = pd.Timestamp(datetime.now(UTC))
        today_dt = now_ts.date()

        rows: list[dict[str, object]] = []
        seen_dates: set[str] = set()

        # Primary source: get_earnings_dates (contains both upcoming & historical EPS / surprise)
        try:
            ed = ticker.get_earnings_dates(limit=limit)
        except Exception:  # noqa: BLE001
            ed = None

        if ed is not None and not ed.empty:
            for idx_ts, row in ed.iterrows():
                dt = pd.Timestamp(idx_ts).date()
                dt_str = dt.isoformat()
                if dt_str in seen_dates:
                    continue
                seen_dates.add(dt_str)
                eps_est = _safe_float(row.get("EPS Estimate"))
                rep_eps = _safe_float(row.get("Reported EPS"))
                surp = _safe_float(row.get("Surprise(%)"))
                is_up = bool(rep_eps is None and dt >= today_dt)
                rows.append(
                    {
                        "symbol": symbol,
                        "earnings_date": pd.Timestamp(dt),
                        "eps_estimate": eps_est,
                        "reported_eps": rep_eps,
                        "surprise_pct": surp,
                        "is_upcoming": is_up,
                        "updated_at": now_ts,
                    }
                )

        # Fallback / supplement: ticker.calendar upcoming Earnings Date
        has_future = any(bool(r["is_upcoming"]) for r in rows)
        if not has_future:
            try:
                cal = ticker.calendar
            except Exception:  # noqa: BLE001
                cal = None
            if isinstance(cal, dict):
                cal_dates = cal.get("Earnings Date") or []
                if not isinstance(cal_dates, list):
                    cal_dates = [cal_dates]
                for d_item in cal_dates:
                    if d_item is None:
                        continue
                    dt = pd.Timestamp(d_item).date()
                    dt_str = dt.isoformat()
                    if dt >= today_dt and dt_str not in seen_dates:
                        seen_dates.add(dt_str)
                        rows.append(
                            {
                                "symbol": symbol,
                                "earnings_date": pd.Timestamp(dt),
                                "eps_estimate": _safe_float(cal.get("Earnings Average")),
                                "reported_eps": None,
                                "surprise_pct": None,
                                "is_upcoming": True,
                                "updated_at": now_ts,
                            }
                        )
                        break

        if not rows:
            return pd.DataFrame(columns=EARNINGS_COLUMNS)
        df = pd.DataFrame(rows)[EARNINGS_COLUMNS]
        return df.sort_values("earnings_date", ascending=False).reset_index(drop=True)
