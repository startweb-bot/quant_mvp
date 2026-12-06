from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from quant_mvp.config import InstrumentConfig
from quant_mvp.data.models import BAR_COLUMNS
from quant_mvp.execution.futu_symbols import to_futu_code


def _import_futu() -> Any:
    try:
        import futu  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "futu-api is not installed. Install the optional Futu extra with: "
            "`uv sync --extra futu` (or `pip install futu-api`)."
        ) from exc
    return futu


class FutuProvider:
    """Futu OpenD market data provider implementing the BarProvider protocol.

    Uses `OpenQuoteContext` to fetch raw OHLCV + back-adjusted (HFQ) daily bars,
    market snapshots (with lot_size, PE, suspension), trading calendars, and K-line quota.
    """

    name = "futu"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 11111,
        quote_ctx_factory: Callable[[str, int], Any] | None = None,
        ret_ok_value: int = 0,
    ) -> None:
        self.host = host
        self.port = port
        self._quote_ctx_factory = quote_ctx_factory
        self._ret_ok_override = ret_ok_value

    def _open_ctx(self) -> tuple[Any, int, Any]:
        if self._quote_ctx_factory is not None:
            ctx = self._quote_ctx_factory(self.host, self.port)
            return ctx, self._ret_ok_override, None
        ft = _import_futu()
        return ft.OpenQuoteContext(host=self.host, port=self.port), ft.RET_OK, ft

    def fetch_bars(
        self,
        instrument: InstrumentConfig,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        futu_code = to_futu_code(instrument.symbol, instrument.market)
        ctx, ret_ok, ft = self._open_ctx()
        try:
            k_day = ft.KLType.K_DAY if ft is not None else "K_DAY"
            au_none = ft.AuType.NONE if ft is not None else "NONE"
            au_hfq = ft.AuType.HFQ if ft is not None else "HFQ"

            raw_df = self._request_all_kline_pages(
                ctx=ctx,
                ret_ok=ret_ok,
                code=futu_code,
                start=start_date.isoformat(),
                end=end_date.isoformat(),
                ktype=k_day,
                autype=au_none,
            )
            if raw_df.empty:
                return pd.DataFrame(columns=BAR_COLUMNS)

            hfq_df = self._request_all_kline_pages(
                ctx=ctx,
                ret_ok=ret_ok,
                code=futu_code,
                start=start_date.isoformat(),
                end=end_date.isoformat(),
                ktype=k_day,
                autype=au_hfq,
            )
        finally:
            ctx.close()

        raw_df = raw_df.copy()
        raw_df["trade_date"] = pd.to_datetime(raw_df["time_key"]).dt.normalize()
        raw_df["close"] = pd.to_numeric(raw_df["close"], errors="coerce")

        if not hfq_df.empty and "close" in hfq_df.columns:
            hfq_sub = hfq_df[["time_key", "close"]].copy()
            hfq_sub["trade_date"] = pd.to_datetime(hfq_sub["time_key"]).dt.normalize()
            hfq_sub["adj_close"] = pd.to_numeric(hfq_sub["close"], errors="coerce")
            merged = raw_df.merge(
                hfq_sub[["trade_date", "adj_close"]],
                on="trade_date",
                how="left",
            )
            merged["adj_close"] = merged["adj_close"].fillna(merged["close"])
        else:
            merged = raw_df
            merged["adj_close"] = merged["close"]

        close_s = merged["close"]
        adj_close_s = merged["adj_close"]
        adj_factor_s = np.where(close_s > 0, adj_close_s / close_s, 1.0)
        trade_dates = merged["trade_date"].dt.date
        close_utc_s = [instrument.close_utc_for_date(d) for d in trade_dates]

        out = pd.DataFrame(
            {
                "symbol": instrument.symbol,
                "market": instrument.market,
                "currency": instrument.currency,
                "trade_date": merged["trade_date"],
                "close_utc": pd.to_datetime(close_utc_s, utc=True),
                "open": pd.to_numeric(merged["open"], errors="coerce"),
                "high": pd.to_numeric(merged["high"], errors="coerce"),
                "low": pd.to_numeric(merged["low"], errors="coerce"),
                "close": close_s,
                "adj_close": adj_close_s,
                "adj_factor": adj_factor_s.astype(float),
                "volume": pd.to_numeric(merged.get("volume", 0.0), errors="coerce").fillna(0.0),
                "source": self.name,
            }
        )
        out = out.dropna(subset=["open", "close", "adj_close"])
        out = out[out["close"] > 0].sort_values("trade_date").drop_duplicates("trade_date")
        return out[BAR_COLUMNS].reset_index(drop=True)

    def fetch_snapshots(self, instruments: list[InstrumentConfig]) -> pd.DataFrame:
        if not instruments:
            return pd.DataFrame()
        codes = [to_futu_code(inst.symbol, inst.market) for inst in instruments]
        ctx, ret_ok, _ = self._open_ctx()
        try:
            frames: list[pd.DataFrame] = []
            # Futu snapshot batch limit is 400 symbols per request
            for i in range(0, len(codes), 200):
                batch = codes[i : i + 200]
                ret, data = ctx.get_market_snapshot(batch)
                if ret != ret_ok:
                    raise RuntimeError(f"Futu get_market_snapshot failed: {data}")
                if isinstance(data, pd.DataFrame) and not data.empty:
                    frames.append(data)
            return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        finally:
            ctx.close()

    def get_history_quota(self, get_detail: bool = False) -> dict[str, Any]:
        ctx, ret_ok, _ = self._open_ctx()
        try:
            ret, data = ctx.get_history_kl_quota(get_detail=get_detail)
            if ret != ret_ok:
                raise RuntimeError(f"Futu get_history_kl_quota failed: {data}")
            return dict(data) if isinstance(data, dict) else {"raw": data}
        finally:
            ctx.close()

    @staticmethod
    def _request_all_kline_pages(
        ctx: Any,
        ret_ok: int,
        code: str,
        start: str,
        end: str,
        ktype: Any,
        autype: Any,
        max_count: int = 1000,
    ) -> pd.DataFrame:
        pages: list[pd.DataFrame] = []
        page_req_key: Any = None
        while True:
            ret, data, page_req_key = ctx.request_history_kline(
                code,
                start=start,
                end=end,
                ktype=ktype,
                autype=autype,
                max_count=max_count,
                page_req_key=page_req_key,
            )
            if ret != ret_ok:
                raise RuntimeError(f"Futu request_history_kline({code}, {autype}) failed: {data}")
            if isinstance(data, pd.DataFrame) and not data.empty:
                pages.append(data)
            if page_req_key is None:
                break
        return pd.concat(pages, ignore_index=True) if pages else pd.DataFrame()
