from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

BAR_COLUMNS = [
    "symbol",
    "market",
    "currency",
    "trade_date",
    "close_utc",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "adj_factor",
    "volume",
    "source",
]

FX_COLUMNS = [
    "symbol",
    "base_currency",
    "quote_currency",
    "trade_date",
    "close_utc",
    "rate",
    "source",
]


@dataclass
class MarketPanel:
    """Cross-market daily aligned market panel with strict UTC close-time awareness."""

    adj_close: pd.DataFrame  # local currency, ffilled for valuation
    adj_open: pd.DataFrame  # local currency, NaN on non-tradable days
    raw_open: pd.DataFrame  # local currency, NaN on non-tradable days
    raw_close: pd.DataFrame  # local currency, ffilled
    adj_factor: pd.DataFrame  # ffilled
    close_utc: pd.DataFrame  # UTC timestamp of each bar's actual close (NaT on holiday)
    tradable: pd.DataFrame  # bool, True only on real market trading days
    fx_to_base: pd.DataFrame  # columns = currency codes (USD, CNY, HKD), ffilled
    fx_close_utc: pd.DataFrame  # UTC timestamp of FX bar close per currency
    adj_close_base: pd.DataFrame  # adj_close * fx_to_base[ccy]
    adj_open_base: pd.DataFrame  # adj_open * fx_to_base[ccy]
    currencies: dict[str, str]
    markets: dict[str, str]
    base_currency: str

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.adj_close.index

    @property
    def symbols(self) -> list[str]:
        return list(self.adj_close.columns)

    def slice_as_of(self, as_of_utc: datetime) -> MarketPanel:
        """Return a strictly causal view containing only bars closed at or before as_of_utc.

        Any bar with close_utc > as_of_utc is masked out before forward-filling so cross-market
        decisions (e.g. made after CN/HK close but before US close) can never see future US bars.
        """
        if as_of_utc.tzinfo is None:
            as_of_utc = as_of_utc.replace(tzinfo=UTC)
        cutoff_ts = pd.Timestamp(as_of_utc).tz_convert("UTC")
        cutoff_date = pd.Timestamp(cutoff_ts.date())

        # Fast path: when no bar/FX on dates <= cutoff_date closes after cutoff_ts
        # (standard end-of-day UTC cutoff), an exact iloc slice is bit-identical and ~100x faster.
        pos = int(self.dates.searchsorted(cutoff_date, side="right"))
        if pos > 0:
            check_start = max(0, pos - 2)
            bar_check = self.close_utc.iloc[check_start:pos]
            fx_check = self.fx_close_utc.iloc[check_start:pos]
            bar_leaks = bool((bar_check > cutoff_ts).any().any())
            fx_leaks = bool((fx_check > cutoff_ts).any().any())
            # Also confirm next calendar day (if any) doesn't have an earlier-timezone bar <= cutoff_ts
            next_has_visible = False
            if pos < len(self.dates):
                next_row = self.close_utc.iloc[pos : pos + 1]
                next_has_visible = bool((next_row <= cutoff_ts).any().any())

            if not bar_leaks and not fx_leaks and not next_has_visible:
                return MarketPanel(
                    adj_close=self.adj_close.iloc[:pos],
                    adj_open=self.adj_open.iloc[:pos],
                    raw_open=self.raw_open.iloc[:pos],
                    raw_close=self.raw_close.iloc[:pos],
                    adj_factor=self.adj_factor.iloc[:pos],
                    close_utc=self.close_utc.iloc[:pos],
                    tradable=self.tradable.iloc[:pos],
                    fx_to_base=self.fx_to_base.iloc[:pos],
                    fx_close_utc=self.fx_close_utc.iloc[:pos],
                    adj_close_base=self.adj_close_base.iloc[:pos],
                    adj_open_base=self.adj_open_base.iloc[:pos],
                    currencies=dict(self.currencies),
                    markets=dict(self.markets),
                    base_currency=self.base_currency,
                )

        # General path: partial-day UTC cutoff requires cell-level masking before ffill
        max_calendar_date = cutoff_date + pd.Timedelta(days=1)
        idx_mask = self.dates <= max_calendar_date
        if not idx_mask.any():
            empty_df = self.adj_close.iloc[0:0].copy()
            return MarketPanel(
                adj_close=empty_df,
                adj_open=empty_df,
                raw_open=empty_df,
                raw_close=empty_df,
                adj_factor=empty_df,
                close_utc=self.close_utc.iloc[0:0].copy(),
                tradable=self.tradable.iloc[0:0].copy(),
                fx_to_base=self.fx_to_base.iloc[0:0].copy(),
                fx_close_utc=self.fx_close_utc.iloc[0:0].copy(),
                adj_close_base=empty_df,
                adj_open_base=empty_df,
                currencies=dict(self.currencies),
                markets=dict(self.markets),
                base_currency=self.base_currency,
            )

        close_utc_sub = self.close_utc.loc[idx_mask]
        tradable_sub = self.tradable.loc[idx_mask]

        # A bar is visible iff it actually traded AND its close_utc <= cutoff_ts
        visible_mask = tradable_sub & (close_utc_sub <= cutoff_ts)

        # Drop trailing dates where no instrument has any visible bar
        any_visible = visible_mask.any(axis=1)
        if not any_visible.any():
            last_pos = 0
            keep_idx = close_utc_sub.index[:0]
        else:
            last_valid_label = any_visible[any_visible].index[-1]
            last_pos = close_utc_sub.index.get_loc(last_valid_label)
            keep_idx = close_utc_sub.index[: last_pos + 1]

        visible_mask = visible_mask.loc[keep_idx]
        close_utc_out = close_utc_sub.loc[keep_idx].where(visible_mask)

        # Reconstruct masked observations from raw tradable data so ffill never leaks future values
        raw_adj_close = self.adj_close.loc[keep_idx].where(visible_mask)
        raw_close_obs = self.raw_close.loc[keep_idx].where(visible_mask)
        raw_adj_factor = self.adj_factor.loc[keep_idx].where(visible_mask)

        adj_close_out = raw_adj_close.ffill()
        raw_close_out = raw_close_obs.ffill()
        adj_factor_out = raw_adj_factor.ffill()
        adj_open_out = self.adj_open.loc[keep_idx].where(visible_mask)
        raw_open_out = self.raw_open.loc[keep_idx].where(visible_mask)

        # Mask FX bars strictly by fx_close_utc <= cutoff_ts
        fx_close_sub = self.fx_close_utc.loc[keep_idx]
        fx_visible = fx_close_sub.isna() | (fx_close_sub <= cutoff_ts)
        # Base currency FX is always 1.0
        fx_obs = self.fx_to_base.loc[keep_idx].where(fx_visible)
        if self.base_currency in fx_obs.columns:
            fx_obs[self.base_currency] = 1.0
        fx_out = fx_obs.ffill().bfill()
        fx_close_out = fx_close_sub.where(fx_visible)

        adj_close_base_out = pd.DataFrame(index=keep_idx, columns=self.symbols, dtype=float)
        adj_open_base_out = pd.DataFrame(index=keep_idx, columns=self.symbols, dtype=float)
        for sym in self.symbols:
            ccy = self.currencies[sym]
            fx_series = fx_out[ccy] if ccy in fx_out.columns else pd.Series(1.0, index=keep_idx)
            adj_close_base_out[sym] = adj_close_out[sym] * fx_series
            adj_open_base_out[sym] = adj_open_out[sym] * fx_series

        return MarketPanel(
            adj_close=adj_close_out,
            adj_open=adj_open_out,
            raw_open=raw_open_out,
            raw_close=raw_close_out,
            adj_factor=adj_factor_out,
            close_utc=close_utc_out,
            tradable=visible_mask,
            fx_to_base=fx_out,
            fx_close_utc=fx_close_out,
            adj_close_base=adj_close_base_out,
            adj_open_base=adj_open_base_out,
            currencies=dict(self.currencies),
            markets=dict(self.markets),
            base_currency=self.base_currency,
        )


class SymbolQualityStat(BaseModel):
    symbol: str
    market: str
    rows: int
    first_date: str | None = None
    last_date: str | None = None
    staleness_days: int | None = None
    max_abs_daily_ret: float | None = None
    invalid_price_count: int = 0
    status: str = "OK"


class QualityReport(BaseModel):
    passed: bool
    checked_at_utc: str
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    stats: list[SymbolQualityStat] = Field(default_factory=list)


class PortfolioState(BaseModel):
    """Persisted live/paper portfolio holdings used to compute rebalance deltas."""

    as_of_date: str
    base_currency: str = "CNY"
    total_equity: float = 1_000_000.0
    weights: dict[str, float] = Field(default_factory=dict)


def safe_nan_to_none(val: float | int | None) -> float | None:
    if val is None:
        return None
    if isinstance(val, (float, np.floating)) and (np.isnan(val) or np.isinf(val)):
        return None
    return float(val)
