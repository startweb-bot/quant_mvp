from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from quant_mvp.config import FxPairConfig, InstrumentConfig, SettingsConfig, UniverseConfig
from quant_mvp.data.models import MarketPanel


@pytest.fixture
def sample_universe() -> UniverseConfig:
    return UniverseConfig(
        instruments=[
            InstrumentConfig(
                symbol="SPY",
                provider_symbol="SPY",
                name="S&P 500",
                provider="yfinance",
                market="US",
                currency="USD",
                sleeve="us_equity",
                is_cash_proxy=False,
                close_tz="America/New_York",
                close_time="16:00",
            ),
            InstrumentConfig(
                symbol="GLD",
                provider_symbol="GLD",
                name="Gold",
                provider="yfinance",
                market="US",
                currency="USD",
                sleeve="gold",
                is_cash_proxy=False,
                close_tz="America/New_York",
                close_time="16:00",
            ),
            InstrumentConfig(
                symbol="2800.HK",
                provider_symbol="2800.HK",
                name="HSI Tracker",
                provider="yfinance",
                market="HK",
                currency="HKD",
                sleeve="hk_equity",
                is_cash_proxy=False,
                close_tz="Asia/Hong_Kong",
                close_time="16:00",
            ),
            InstrumentConfig(
                symbol="510300.SH",
                provider_symbol="510300",
                name="CSI 300",
                provider="akshare",
                market="CN",
                currency="CNY",
                sleeve="cn_equity",
                is_cash_proxy=False,
                close_tz="Asia/Shanghai",
                close_time="15:00",
            ),
            InstrumentConfig(
                symbol="511990.SH",
                provider_symbol="511990",
                name="CN Cash ETF",
                provider="akshare",
                market="CN",
                currency="CNY",
                sleeve="cash",
                is_cash_proxy=True,
                close_tz="Asia/Shanghai",
                close_time="15:00",
            ),
        ],
        fx_pairs=[
            FxPairConfig(
                symbol="USDCNY",
                provider_symbol="USDCNY=X",
                base_currency="USD",
                quote_currency="CNY",
            ),
            FxPairConfig(
                symbol="HKDCNY",
                provider_symbol="HKDCNY=X",
                base_currency="HKD",
                quote_currency="CNY",
            ),
        ],
    )


@pytest.fixture
def sample_settings() -> SettingsConfig:
    return SettingsConfig()


def build_synthetic_panel(
    universe: UniverseConfig,
    n_days: int = 320,
    start: date = date(2020, 1, 2),
    base_currency: str = "CNY",
    seed: int = 42,
    drifts: dict[str, float] | None = None,
    holiday_mask: dict[str, set[int]] | None = None,
    usdcny_series: np.ndarray | None = None,
) -> MarketPanel:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)
    syms = [inst.symbol for inst in universe.instruments]
    drifts = drifts or {
        "SPY": 0.0006,
        "GLD": 0.0004,
        "2800.HK": -0.0001,
        "510300.SH": 0.0003,
        "511990.SH": 0.00008,
    }
    holiday_mask = holiday_mask or {}

    raw_close = pd.DataFrame(index=dates, columns=syms, dtype=float)
    raw_open = pd.DataFrame(index=dates, columns=syms, dtype=float)
    adj_close = pd.DataFrame(index=dates, columns=syms, dtype=float)
    adj_open = pd.DataFrame(index=dates, columns=syms, dtype=float)
    adj_factor = pd.DataFrame(1.0, index=dates, columns=syms, dtype=float)
    close_utc = pd.DataFrame(index=dates, columns=syms, dtype="datetime64[ns, UTC]")
    tradable = pd.DataFrame(True, index=dates, columns=syms, dtype=bool)

    for inst in universe.instruments:
        sym = inst.symbol
        mu = drifts.get(sym, 0.0002)
        sigma = 0.0005 if inst.is_cash_proxy else 0.011
        rets = rng.normal(mu, sigma, size=n_days)
        prices = 100.0 * np.cumprod(1.0 + rets)
        opens = np.concatenate([[100.0], prices[:-1] * (1.0 + rng.normal(0.0, sigma * 0.2, size=n_days - 1))])

        hols = holiday_mask.get(sym, set())
        for i, dt in enumerate(dates):
            if i in hols:
                tradable.iat[i, syms.index(sym)] = False
                raw_open.iat[i, syms.index(sym)] = np.nan
                adj_open.iat[i, syms.index(sym)] = np.nan
                raw_close.iat[i, syms.index(sym)] = np.nan
                adj_close.iat[i, syms.index(sym)] = np.nan
                close_utc.iat[i, syms.index(sym)] = pd.NaT
            else:
                raw_open.iat[i, syms.index(sym)] = opens[i]
                adj_open.iat[i, syms.index(sym)] = opens[i]
                raw_close.iat[i, syms.index(sym)] = prices[i]
                adj_close.iat[i, syms.index(sym)] = prices[i]
                close_utc.iat[i, syms.index(sym)] = pd.Timestamp(inst.close_utc_for_date(dt.date()))

    adj_close = adj_close.ffill()
    raw_close = raw_close.ffill()

    currencies = {inst.symbol: inst.currency for inst in universe.instruments}
    markets = {inst.symbol: inst.market for inst in universe.instruments}
    needed_ccys = sorted(set(currencies.values()) | {base_currency})

    fx_to_base = pd.DataFrame(1.0, index=dates, columns=needed_ccys, dtype=float)
    fx_close_utc = pd.DataFrame(index=dates, columns=needed_ccys, dtype="datetime64[ns, UTC]")
    if base_currency == "CNY":
        fx_to_base["USD"] = usdcny_series if usdcny_series is not None else 7.0
        fx_to_base["HKD"] = 0.90
        for ccy in ["USD", "HKD"]:
            fx_close_utc[ccy] = [
                pd.Timestamp(d.date().isoformat() + "T21:00:00Z") for d in dates
            ]
    elif base_currency == "USD":
        fx_to_base["CNY"] = 1.0 / (usdcny_series if usdcny_series is not None else 7.0)
        fx_to_base["HKD"] = 1.0 / 7.80
        for ccy in ["CNY", "HKD"]:
            fx_close_utc[ccy] = [
                pd.Timestamp(d.date().isoformat() + "T21:00:00Z") for d in dates
            ]

    adj_close_base = pd.DataFrame(index=dates, columns=syms, dtype=float)
    adj_open_base = pd.DataFrame(index=dates, columns=syms, dtype=float)
    for sym in syms:
        ccy = currencies[sym]
        adj_close_base[sym] = adj_close[sym] * fx_to_base[ccy]
        adj_open_base[sym] = adj_open[sym] * fx_to_base[ccy]

    return MarketPanel(
        adj_close=adj_close,
        adj_open=adj_open,
        raw_open=raw_open,
        raw_close=raw_close,
        adj_factor=adj_factor,
        close_utc=close_utc,
        tradable=tradable,
        fx_to_base=fx_to_base,
        fx_close_utc=fx_close_utc,
        adj_close_base=adj_close_base,
        adj_open_base=adj_open_base,
        currencies=currencies,
        markets=markets,
        base_currency=base_currency,
    )


def date_plus(d: date, days: int) -> date:
    return d + timedelta(days=days)
