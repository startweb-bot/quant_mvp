from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd

from quant_mvp.config import InstrumentConfig, MacroRegimeConfig


@dataclass
class MacroPanel:
    """Strictly UTC-timestamped macro indicator panel (^VIX, ^TNX, HYG, IEF) for causal overlay."""

    close: pd.DataFrame       # [dates x symbols], ffilled
    adj_close: pd.DataFrame   # [dates x symbols], ffilled
    close_utc: pd.DataFrame   # [dates x symbols], UTC timestamps (NaT on non-trading days)
    tradable: pd.DataFrame    # [dates x symbols], bool

    @classmethod
    def from_bars(cls, bars_df: pd.DataFrame, symbols: list[str] | None = None) -> MacroPanel:
        wanted = symbols or ["^VIX", "^TNX", "HYG", "IEF", "DX-Y.NYB"]
        if bars_df.empty:
            empty = pd.DataFrame(columns=wanted, dtype=float)
            return cls(
                close=empty,
                adj_close=empty,
                close_utc=pd.DataFrame(columns=wanted, dtype="datetime64[ns, UTC]"),
                tradable=pd.DataFrame(columns=wanted, dtype=bool),
            )

        sub = bars_df[bars_df["symbol"].isin(wanted)].copy()
        if sub.empty:
            empty = pd.DataFrame(columns=wanted, dtype=float)
            return cls(
                close=empty,
                adj_close=empty,
                close_utc=pd.DataFrame(columns=wanted, dtype="datetime64[ns, UTC]"),
                tradable=pd.DataFrame(columns=wanted, dtype=bool),
            )

        sub["trade_date"] = pd.to_datetime(sub["trade_date"])
        sub["close_utc"] = pd.to_datetime(sub["close_utc"], utc=True)
        sub = sub.sort_values("trade_date").drop_duplicates(subset=["symbol", "trade_date"], keep="last")

        all_dates = pd.DatetimeIndex(sorted(sub["trade_date"].unique()))
        avail = [s for s in wanted if s in set(sub["symbol"].unique())]

        close_piv = sub.pivot(index="trade_date", columns="symbol", values="close").reindex(
            index=all_dates, columns=avail
        )
        adj_piv = sub.pivot(index="trade_date", columns="symbol", values="adj_close").reindex(
            index=all_dates, columns=avail
        )
        utc_piv = sub.pivot(index="trade_date", columns="symbol", values="close_utc").reindex(
            index=all_dates, columns=avail
        )
        tradable = close_piv.notna()

        return cls(
            close=close_piv.ffill(),
            adj_close=adj_piv.ffill(),
            close_utc=utc_piv,
            tradable=tradable,
        )

    def slice_as_of(self, as_of_utc: datetime) -> MacroPanel:
        """Strictly mask out any macro observation whose close_utc > as_of_utc."""
        if self.close.empty:
            return self
        if as_of_utc.tzinfo is None:
            as_of_utc = as_of_utc.replace(tzinfo=UTC)
        cutoff_ts = pd.Timestamp(as_of_utc).tz_convert("UTC")
        cutoff_date = pd.Timestamp(cutoff_ts.date())

        # Fast path for end-of-day UTC cutoffs
        pos = int(self.close.index.searchsorted(cutoff_date, side="right"))
        if pos > 0:
            check_start = max(0, pos - 2)
            leaks = bool((self.close_utc.iloc[check_start:pos] > cutoff_ts).any().any())
            next_vis = False
            if pos < len(self.close.index):
                next_vis = bool((self.close_utc.iloc[pos : pos + 1] <= cutoff_ts).any().any())
            if not leaks and not next_vis:
                return MacroPanel(
                    close=self.close.iloc[:pos],
                    adj_close=self.adj_close.iloc[:pos],
                    close_utc=self.close_utc.iloc[:pos],
                    tradable=self.tradable.iloc[:pos],
                )

        max_cal = cutoff_date + pd.Timedelta(days=1)
        idx_mask = self.close.index <= max_cal
        utc_sub = self.close_utc.loc[idx_mask]
        trad_sub = self.tradable.loc[idx_mask]
        vis = trad_sub & (utc_sub <= cutoff_ts)
        any_vis = vis.any(axis=1)
        if not any_vis.any():
            keep_idx = utc_sub.index[:0]
        else:
            last_lbl = any_vis[any_vis].index[-1]
            keep_idx = utc_sub.index[: utc_sub.index.get_loc(last_lbl) + 1]

        vis = vis.loc[keep_idx]
        return MacroPanel(
            close=self.close.loc[keep_idx].where(vis).ffill(),
            adj_close=self.adj_close.loc[keep_idx].where(vis).ffill(),
            close_utc=utc_sub.loc[keep_idx].where(vis),
            tradable=vis,
        )


class MacroRegimeOverlay:
    """Strictly causal macro regime overlay using VIX, HYG/IEF credit spread, and 10Y Treasury shock.

    - High VIX / Credit risk-off scales down equity & commodity risky exposure (unallocated cash parks in safe haven).
    - Sharp 20-day rise in US 10Y Treasury yields (^TNX) trims US long-duration bond exposure (TLT/IEF).
    """

    RISKY_SLEEVES = {"us_equity", "hk_equity", "cn_equity", "commodity"}
    US_BOND_SLEEVES = {"us_bond"}

    def __init__(self, cfg: MacroRegimeConfig) -> None:
        self.cfg = cfg

    def evaluate_scales(self, as_of_utc: datetime, macro_panel: MacroPanel | None) -> tuple[float, float, dict[str, object]]:
        """Return (equity_risky_scale, us_bond_scale, diagnostics) using strictly causal macro data."""
        if not self.cfg.enabled or macro_panel is None or macro_panel.close.empty:
            return 1.0, 1.0, {"active": False}

        causal = macro_panel.slice_as_of(as_of_utc)
        if causal.close.empty:
            return 1.0, 1.0, {"active": False}

        risky_scale = 1.0
        us_bond_scale = 1.0
        diag: dict[str, object] = {"active": True}

        # 1. VIX volatility stress scaling
        if "^VIX" in causal.close.columns:
            vix_s = causal.close["^VIX"].dropna()
            if not vix_s.empty:
                vix_val = float(vix_s.iloc[-1])
                diag["vix"] = vix_val
                if vix_val >= self.cfg.vix_stress:
                    risky_scale *= self.cfg.vix_stress_scale
                elif vix_val >= self.cfg.vix_caution:
                    risky_scale *= self.cfg.vix_caution_scale

        # 2. High-yield credit spread risk-off (HYG / IEF below moving average)
        if "HYG" in causal.adj_close.columns and "IEF" in causal.adj_close.columns:
            ratio = (causal.adj_close["HYG"] / causal.adj_close["IEF"]).dropna()
            if len(ratio) >= self.cfg.credit_ma_window:
                curr = float(ratio.iloc[-1])
                ma = float(ratio.tail(self.cfg.credit_ma_window).mean())
                diag["credit_risk_off"] = curr < ma
                if curr < ma:
                    risky_scale *= self.cfg.credit_risk_off_scale

        # 3. US 10Y Treasury rate shock (^TNX jump >= tnx_shock_bps over lookback)
        if "^TNX" in causal.close.columns:
            tnx_s = causal.close["^TNX"].dropna()
            lb = self.cfg.tnx_lookback_days
            if len(tnx_s) > lb:
                delta_bps = (float(tnx_s.iloc[-1]) - float(tnx_s.iloc[-1 - lb])) * 100.0
                diag["tnx_delta_bps"] = delta_bps
                if delta_bps >= self.cfg.tnx_shock_bps:
                    us_bond_scale *= self.cfg.tnx_bond_scale

        risky_scale = max(self.cfg.min_risky_scale, min(1.0, risky_scale))
        diag["risky_scale"] = risky_scale
        diag["us_bond_scale"] = us_bond_scale
        return risky_scale, us_bond_scale, diag

    def apply(
        self,
        weights: dict[str, float],
        universe_by_symbol: dict[str, InstrumentConfig],
        as_of_utc: datetime,
        macro_panel: MacroPanel | None,
    ) -> dict[str, float]:
        if not weights or not self.cfg.enabled or macro_panel is None:
            return dict(weights)

        risky_scale, us_bond_scale, _ = self.evaluate_scales(as_of_utc, macro_panel)
        out: dict[str, float] = {}
        for sym, w in weights.items():
            inst = universe_by_symbol.get(sym)
            sleeve = inst.sleeve if inst else ""
            if sleeve in self.RISKY_SLEEVES:
                out[sym] = w * risky_scale
            elif sleeve in self.US_BOND_SLEEVES:
                out[sym] = w * us_bond_scale
            else:
                out[sym] = w
        return out
