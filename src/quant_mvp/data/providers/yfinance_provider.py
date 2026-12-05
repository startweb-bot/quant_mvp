from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from quant_mvp.config import FxPairConfig, InstrumentConfig
from quant_mvp.data.models import BAR_COLUMNS, FX_COLUMNS
from quant_mvp.data.providers.base import retry_call


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [col[0] for col in df.columns]
    return df


class YFinanceProvider:
    name = "yfinance"

    def fetch_bars(
        self,
        instrument: InstrumentConfig,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        # yfinance `end` is exclusive; add 1 day so end_date is included
        end_exclusive = end_date + timedelta(days=1)

        def _download() -> pd.DataFrame:
            raw = yf.download(
                instrument.provider_symbol,
                start=start_date.isoformat(),
                end=end_exclusive.isoformat(),
                auto_adjust=False,
                actions=False,
                progress=False,
                threads=False,
            )
            if raw is None or raw.empty:
                return pd.DataFrame(columns=BAR_COLUMNS)
            return _flatten_columns(raw)

        df = retry_call(_download, retries=3, initial_delay=1.0)
        if df.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)

        df = df.reset_index()
        date_col = "Date" if "Date" in df.columns else df.columns[0]
        trade_dates = pd.to_datetime(df[date_col]).dt.date

        close_s = pd.to_numeric(df["Close"], errors="coerce")
        if "Adj Close" in df.columns:
            adj_close_s = pd.to_numeric(df["Adj Close"], errors="coerce")
        else:
            adj_close_s = close_s.copy()

        adj_factor_s = np.where(close_s > 0, adj_close_s / close_s, 1.0)
        close_utc_s = [instrument.close_utc_for_date(d) for d in trade_dates]

        out = pd.DataFrame(
            {
                "symbol": instrument.symbol,
                "market": instrument.market,
                "currency": instrument.currency,
                "trade_date": pd.to_datetime(trade_dates),
                "close_utc": pd.to_datetime(close_utc_s, utc=True),
                "open": pd.to_numeric(df["Open"], errors="coerce"),
                "high": pd.to_numeric(df["High"], errors="coerce"),
                "low": pd.to_numeric(df["Low"], errors="coerce"),
                "close": close_s,
                "adj_close": adj_close_s,
                "adj_factor": adj_factor_s.astype(float),
                "volume": pd.to_numeric(df.get("Volume", 0.0), errors="coerce").fillna(0.0),
                "source": self.name,
            }
        )
        out = out.dropna(subset=["open", "close", "adj_close"])
        out = out[out["close"] > 0].sort_values("trade_date").drop_duplicates("trade_date")
        return out[BAR_COLUMNS].reset_index(drop=True)

    def fetch_fx(
        self,
        pair: FxPairConfig,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        end_exclusive = end_date + timedelta(days=1)

        def _download() -> pd.DataFrame:
            raw = yf.download(
                pair.provider_symbol,
                start=start_date.isoformat(),
                end=end_exclusive.isoformat(),
                auto_adjust=False,
                actions=False,
                progress=False,
                threads=False,
            )
            if raw is None or raw.empty:
                return pd.DataFrame(columns=FX_COLUMNS)
            return _flatten_columns(raw)

        df = retry_call(_download, retries=3, initial_delay=1.0)
        if df.empty:
            return pd.DataFrame(columns=FX_COLUMNS)

        df = df.reset_index()
        date_col = "Date" if "Date" in df.columns else df.columns[0]
        trade_dates = pd.to_datetime(df[date_col]).dt.date
        rate_s = pd.to_numeric(df["Close"], errors="coerce")
        close_utc_s = [pair.close_utc_for_date(d) for d in trade_dates]

        out = pd.DataFrame(
            {
                "symbol": pair.symbol,
                "base_currency": pair.base_currency,
                "quote_currency": pair.quote_currency,
                "trade_date": pd.to_datetime(trade_dates),
                "close_utc": pd.to_datetime(close_utc_s, utc=True),
                "rate": rate_s,
                "source": self.name,
            }
        )
        out = out.dropna(subset=["rate"])
        out = out[out["rate"] > 0].sort_values("trade_date").drop_duplicates("trade_date")
        return out[FX_COLUMNS].reset_index(drop=True)
