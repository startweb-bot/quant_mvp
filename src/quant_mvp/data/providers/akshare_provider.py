from __future__ import annotations

import time
from datetime import date

import akshare as ak
import numpy as np
import pandas as pd

from quant_mvp.config import InstrumentConfig
from quant_mvp.data.models import BAR_COLUMNS
from quant_mvp.data.providers.base import retry_call


def _sina_symbol(instrument: InstrumentConfig) -> str:
    suffix = instrument.symbol.split(".")[-1].lower()
    if suffix in {"sh", "sz"}:
        return f"{suffix}{instrument.provider_symbol}"
    prefix = "sh" if instrument.provider_symbol.startswith(("5", "6")) else "sz"
    return f"{prefix}{instrument.provider_symbol}"


class AKShareProvider:
    name = "akshare"

    def __init__(self, polite_sleep: float = 0.25) -> None:
        self.polite_sleep = polite_sleep

    def fetch_bars(
        self,
        instrument: InstrumentConfig,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        start_str = start_date.strftime("%Y%m%d")
        end_str = end_date.strftime("%Y%m%d")

        try:
            df = self._fetch_em(instrument, start_str, end_str)
            if not df.empty:
                return df
        except Exception:  # noqa: BLE001
            pass

        # Fallback 1: Sina ETF history (unadjusted; adj_factor=1.0)
        try:
            df = self._fetch_sina(instrument, start_date, end_date)
            if not df.empty:
                return df
        except Exception:  # noqa: BLE001
            pass

        # Fallback 2: Yahoo Finance (.SS / .SZ) — ensures reliable A-share ETF sync on overseas CI/Pages runners
        return self._fetch_yfinance_fallback(instrument, start_date, end_date)

    def _fetch_yfinance_fallback(
        self,
        instrument: InstrumentConfig,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        from quant_mvp.data.providers.yfinance_provider import YFinanceProvider

        yf_sym = (
            instrument.symbol.replace(".SH", ".SS")
            if instrument.symbol.endswith(".SH")
            else instrument.symbol
        )
        proxy_inst = instrument.model_copy(update={"provider_symbol": yf_sym, "provider": "yfinance"})
        df = YFinanceProvider().fetch_bars(proxy_inst, start_date, end_date)
        if not df.empty:
            df = df.copy()
            df["symbol"] = instrument.symbol
            df["source"] = "yfinance_cn_fallback"
        return df

    def _fetch_em(
        self,
        instrument: InstrumentConfig,
        start_str: str,
        end_str: str,
    ) -> pd.DataFrame:
        def _dl_raw() -> pd.DataFrame:
            return ak.fund_etf_hist_em(
                symbol=instrument.provider_symbol,
                period="daily",
                start_date=start_str,
                end_date=end_str,
                adjust="",
            )

        def _dl_hfq() -> pd.DataFrame:
            return ak.fund_etf_hist_em(
                symbol=instrument.provider_symbol,
                period="daily",
                start_date=start_str,
                end_date=end_str,
                adjust="hfq",
            )

        raw = retry_call(_dl_raw, retries=3, initial_delay=0.8)
        time.sleep(self.polite_sleep)
        if raw is None or raw.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)

        try:
            hfq = retry_call(_dl_hfq, retries=2, initial_delay=0.8)
            time.sleep(self.polite_sleep)
        except Exception:  # noqa: BLE001
            hfq = pd.DataFrame()

        raw = raw.rename(
            columns={
                "日期": "trade_date",
                "开盘": "open",
                "收盘": "close",
                "最高": "high",
                "最低": "low",
                "成交量": "volume",
            }
        )
        raw["trade_date"] = pd.to_datetime(raw["trade_date"])

        if hfq is not None and not hfq.empty and "收盘" in hfq.columns:
            hfq_sub = hfq[["日期", "收盘"]].rename(
                columns={"日期": "trade_date", "收盘": "adj_close"}
            )
            hfq_sub["trade_date"] = pd.to_datetime(hfq_sub["trade_date"])
            merged = raw.merge(hfq_sub, on="trade_date", how="left")
            merged["adj_close"] = pd.to_numeric(merged["adj_close"], errors="coerce").fillna(
                pd.to_numeric(merged["close"], errors="coerce")
            )
        else:
            merged = raw.copy()
            merged["adj_close"] = pd.to_numeric(merged["close"], errors="coerce")

        return self._standardize(merged, instrument, source="akshare_em")

    def _fetch_sina(
        self,
        instrument: InstrumentConfig,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        sina_code = _sina_symbol(instrument)

        def _dl() -> pd.DataFrame:
            return ak.fund_etf_hist_sina(symbol=sina_code)

        df = retry_call(_dl, retries=2, initial_delay=1.0)
        if df is None or df.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)

        df = df.rename(columns={"date": "trade_date"})
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[
            (df["trade_date"] >= pd.Timestamp(start_date))
            & (df["trade_date"] <= pd.Timestamp(end_date))
        ].copy()
        if df.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)

        df["adj_close"] = pd.to_numeric(df["close"], errors="coerce")
        return self._standardize(df, instrument, source="akshare_sina")

    def _standardize(
        self,
        df: pd.DataFrame,
        instrument: InstrumentConfig,
        source: str,
    ) -> pd.DataFrame:
        close_s = pd.to_numeric(df["close"], errors="coerce")
        adj_close_s = pd.to_numeric(df["adj_close"], errors="coerce")
        adj_factor_s = np.where(close_s > 0, adj_close_s / close_s, 1.0)
        trade_dates = pd.to_datetime(df["trade_date"]).dt.date
        close_utc_s = [instrument.close_utc_for_date(d) for d in trade_dates]

        out = pd.DataFrame(
            {
                "symbol": instrument.symbol,
                "market": instrument.market,
                "currency": instrument.currency,
                "trade_date": pd.to_datetime(trade_dates),
                "close_utc": pd.to_datetime(close_utc_s, utc=True),
                "open": pd.to_numeric(df["open"], errors="coerce"),
                "high": pd.to_numeric(df["high"], errors="coerce"),
                "low": pd.to_numeric(df["low"], errors="coerce"),
                "close": close_s,
                "adj_close": adj_close_s,
                "adj_factor": adj_factor_s.astype(float),
                "volume": pd.to_numeric(df.get("volume", 0.0), errors="coerce").fillna(0.0),
                "source": source,
            }
        )
        out = out.dropna(subset=["open", "close", "adj_close"])
        out = out[out["close"] > 0].sort_values("trade_date").drop_duplicates("trade_date")
        return out[BAR_COLUMNS].reset_index(drop=True)
