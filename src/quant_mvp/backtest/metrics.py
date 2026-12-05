from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_mvp.config import InstrumentConfig


@dataclass
class PerformanceMetrics:
    cagr: float
    total_return: float
    annual_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    max_dd_duration_days: int
    win_rate_monthly: float
    annual_turnover: float
    total_cost_drag: float
    n_trades: int
    start_date: str
    end_date: str

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "total_return": self.total_return,
            "cagr": self.cagr,
            "annual_volatility": self.annual_volatility,
            "sharpe": self.sharpe,
            "sortino": self.sortino,
            "max_drawdown": self.max_drawdown,
            "calmar": self.calmar,
            "max_dd_duration_days": self.max_dd_duration_days,
            "win_rate_monthly": self.win_rate_monthly,
            "annual_turnover": self.annual_turnover,
            "total_cost_drag": self.total_cost_drag,
            "n_trades": self.n_trades,
        }


def compute_drawdown_series(nav: pd.Series) -> pd.Series:
    running_max = nav.cummax()
    return nav / running_max - 1.0


def compute_max_dd_duration(dd: pd.Series) -> int:
    if dd.empty:
        return 0
    max_days = 0
    peak_date = dd.index[0]
    for dt, val in dd.items():
        if val >= -1e-12:
            peak_date = dt
        else:
            days = int((dt - peak_date).days)
            if days > max_days:
                max_days = days
    return max_days


def compute_metrics(
    nav: pd.Series,
    trades_df: pd.DataFrame,
    initial_capital: float,
    risk_free_rate: float = 0.0,
) -> PerformanceMetrics:
    if len(nav) < 2:
        dt_str = nav.index[0].strftime("%Y-%m-%d") if len(nav) == 1 else ""
        return PerformanceMetrics(
            cagr=0.0,
            total_return=0.0,
            annual_volatility=0.0,
            sharpe=0.0,
            sortino=0.0,
            max_drawdown=0.0,
            calmar=0.0,
            max_dd_duration_days=0,
            win_rate_monthly=0.0,
            annual_turnover=0.0,
            total_cost_drag=0.0,
            n_trades=0,
            start_date=dt_str,
            end_date=dt_str,
        )

    daily_ret = nav.pct_change().dropna()
    total_return = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    calendar_days = max(1, (nav.index[-1] - nav.index[0]).days)
    years = calendar_days / 365.25
    cagr = float((nav.iloc[-1] / nav.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else 0.0

    ann_vol = float(daily_ret.std(ddof=1) * np.sqrt(252.0)) if len(daily_ret) > 1 else 0.0
    excess_mean = float(daily_ret.mean() * 252.0 - risk_free_rate)
    sharpe = excess_mean / ann_vol if ann_vol > 1e-10 else 0.0

    downside = daily_ret[daily_ret < 0.0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(252.0)) if len(downside) > 1 else 0.0
    sortino = excess_mean / downside_vol if downside_vol > 1e-10 else 0.0

    dd = compute_drawdown_series(nav)
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-10 else 0.0
    max_dd_dur = compute_max_dd_duration(dd)

    monthly_nav = nav.resample("ME").last().dropna()
    monthly_ret = monthly_nav.pct_change().dropna()
    win_rate_monthly = float((monthly_ret > 0).mean()) if len(monthly_ret) > 0 else 0.0

    if trades_df is not None and not trades_df.empty:
        avg_nav = float(nav.mean())
        total_notional = float(trades_df["notional_base"].abs().sum())
        annual_turnover = (total_notional / max(avg_nav, 1.0)) / max(years, 1e-6) / 2.0
        total_cost_drag = float(trades_df["cost_base"].sum()) / max(initial_capital, 1.0)
        n_trades = len(trades_df)
    else:
        annual_turnover = 0.0
        total_cost_drag = 0.0
        n_trades = 0

    return PerformanceMetrics(
        cagr=cagr,
        total_return=total_return,
        annual_volatility=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        calmar=calmar,
        max_dd_duration_days=max_dd_dur,
        win_rate_monthly=win_rate_monthly,
        annual_turnover=annual_turnover,
        total_cost_drag=total_cost_drag,
        n_trades=n_trades,
        start_date=nav.index[0].strftime("%Y-%m-%d"),
        end_date=nav.index[-1].strftime("%Y-%m-%d"),
    )


def monthly_returns_matrix(nav: pd.Series) -> pd.DataFrame:
    """Return Year x Month (1..12 + YTD) return matrix."""
    if nav.empty:
        return pd.DataFrame()
    monthly_last = nav.resample("ME").last().dropna()
    # Prepend initial NAV so first month return is accurate
    first_val = nav.iloc[0]
    m_ret = monthly_last.pct_change()
    if len(monthly_last) > 0:
        m_ret.iloc[0] = monthly_last.iloc[0] / first_val - 1.0

    df = pd.DataFrame({"ret": m_ret})
    df["year"] = df.index.year
    df["month"] = df.index.month
    piv = df.pivot(index="year", columns="month", values="ret")
    for m in range(1, 13):
        if m not in piv.columns:
            piv[m] = np.nan
    piv = piv[list(range(1, 13))]
    piv["YTD"] = (1.0 + piv.fillna(0.0)).prod(axis=1) - 1.0
    return piv


def market_attribution(
    weights_df: pd.DataFrame,
    adj_close_base: pd.DataFrame,
    universe_by_symbol: dict[str, InstrumentConfig],
) -> pd.Series:
    """Approximate cumulative return contribution by market (US / CN / HK / CASH)."""
    if weights_df.empty:
        return pd.Series(dtype=float)
    asset_ret = adj_close_base.reindex(weights_df.index).pct_change().fillna(0.0)
    lagged_w = weights_df.shift(1).fillna(0.0)
    common = [c for c in lagged_w.columns if c in asset_ret.columns]
    contrib = (lagged_w[common] * asset_ret[common]).sum(axis=0)

    by_market: dict[str, float] = {}
    for sym, val in contrib.items():
        inst = universe_by_symbol.get(sym)
        key = "CASH" if (inst and inst.is_cash_proxy) else (inst.market if inst else "OTHER")
        by_market[key] = by_market.get(key, 0.0) + float(val)
    return pd.Series(by_market).sort_values(ascending=False)
