from __future__ import annotations

from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

from quant_mvp.config import InstrumentConfig, TrendRiskParityParams
from quant_mvp.data.models import MarketPanel


class TrendRiskParityStrategy:
    """Trend-filtered sleeve risk parity with ex-ante volatility targeting."""

    def __init__(
        self,
        params: TrendRiskParityParams | None = None,
        name: str = "trend_risk_parity",
    ) -> None:
        self.params = params or TrendRiskParityParams()
        self.name = name

    def generate_weights(
        self,
        as_of_utc: datetime,
        panel: MarketPanel,
        universe: list[InstrumentConfig],
    ) -> dict[str, float]:
        p = self.params
        prices = panel.adj_close_base
        if prices.empty:
            return {}

        max_ma = max(p.ma_windows)
        min_needed = max(max_ma, p.vol_window + 1)

        sleeve_assets: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
        ret_series_map: dict[str, pd.Series] = {}

        for inst in universe:
            if inst.is_cash_proxy or inst.symbol not in prices.columns:
                continue
            s = prices[inst.symbol].dropna()
            if len(s) < min_needed:
                continue

            last_price = float(s.iloc[-1])
            trend_hits = sum(1 for w in p.ma_windows if last_price > float(s.iloc[-w:].mean()))
            trend_score = trend_hits / float(len(p.ma_windows))
            if trend_score <= 0.0:
                continue

            daily_ret = s.pct_change().dropna().iloc[-p.vol_window :]
            if len(daily_ret) < max(10, p.vol_window // 2):
                continue
            ann_vol = max(float(daily_ret.std(ddof=1) * np.sqrt(252.0)), 0.03)
            sleeve_assets[inst.sleeve].append((inst.symbol, trend_score, ann_vol))
            ret_series_map[inst.symbol] = daily_ret

        if not sleeve_assets:
            return {}

        # Allocate equal risk budget across all sleeves present in the universe (not just active ones),
        # so inactive sleeves naturally de-risk into cash rather than concentrating into one sleeve.
        all_sleeves = {
            inst.sleeve
            for inst in universe
            if not inst.is_cash_proxy and inst.symbol in prices.columns
        }
        sleeve_budget = 1.0 / max(1, len(all_sleeves))

        unscaled_weights: dict[str, float] = {}
        for _sleeve, items in sleeve_assets.items():
            raw_scores = np.array([t_score / vol for _, t_score, vol in items], dtype=float)
            avg_trend = float(np.mean([t_score for _, t_score, _ in items]))
            if raw_scores.sum() <= 0:
                continue
            norm_in_sleeve = raw_scores / raw_scores.sum()
            for (sym, _, _), w_in in zip(items, norm_in_sleeve, strict=True):
                unscaled_weights[sym] = sleeve_budget * avg_trend * float(w_in)

        if not unscaled_weights:
            return {}

        # Volatility targeting using sample covariance matrix
        active_syms = list(unscaled_weights.keys())
        w_vec = np.array([unscaled_weights[s] for s in active_syms], dtype=float)
        ret_df = pd.DataFrame({s: ret_series_map[s] for s in active_syms}).dropna()

        if len(ret_df) >= 15:
            cov = ret_df.cov().to_numpy(dtype=float) * 252.0
            port_var = float(w_vec @ cov @ w_vec)
            port_vol = float(np.sqrt(max(port_var, 1e-8)))
            vol_scale = min(p.max_leverage / max(w_vec.sum(), 1e-8), p.target_annual_vol / port_vol)
            vol_scale = min(vol_scale, p.max_leverage / max(w_vec.sum(), 1e-8))
        else:
            vol_scale = 1.0

        scaled = {sym: float(w * vol_scale) for sym, w in unscaled_weights.items()}
        total = sum(scaled.values())
        if total > p.max_leverage:
            scaled = {sym: w * (p.max_leverage / total) for sym, w in scaled.items()}
        return scaled
