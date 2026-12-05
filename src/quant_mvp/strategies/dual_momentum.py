from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from quant_mvp.config import DualMomentumParams, InstrumentConfig
from quant_mvp.data.models import MarketPanel


class DualMomentumVolStrategy:
    """Cross-market dual momentum rotation with inverse-volatility weighting."""

    def __init__(
        self,
        params: DualMomentumParams | None = None,
        cash_symbol: str | None = None,
        name: str = "dual_momentum",
    ) -> None:
        self.params = params or DualMomentumParams()
        self.cash_symbol = cash_symbol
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

        max_lb = max(p.lookbacks)
        min_needed = max(max_lb + p.skip_recent_days + 1, p.trend_ma_window, p.vol_window + 1)

        norm_weights = np.array(p.lookback_weights, dtype=float)
        norm_weights = norm_weights / norm_weights.sum()

        # Compute hurdle momentum from cash proxy (default 0.0 if unavailable)
        hurdle_mom = 0.0
        if p.use_abs_momentum and self.cash_symbol and self.cash_symbol in prices.columns:
            cash_s = prices[self.cash_symbol].dropna()
            if len(cash_s) >= max_lb + p.skip_recent_days + 1:
                hurdle_mom = self._blended_momentum(cash_s, p.lookbacks, norm_weights, p.skip_recent_days)

        candidates: list[tuple[str, float, float]] = []  # (symbol, score, ann_vol)
        for inst in universe:
            if inst.is_cash_proxy or inst.symbol not in prices.columns:
                continue
            s = prices[inst.symbol].dropna()
            if len(s) < min_needed:
                continue

            mom = self._blended_momentum(s, p.lookbacks, norm_weights, p.skip_recent_days)
            if not np.isfinite(mom):
                continue

            if p.use_abs_momentum:
                ma_val = float(s.iloc[-p.trend_ma_window :].mean())
                if mom <= hurdle_mom or float(s.iloc[-1]) < ma_val:
                    continue

            daily_ret = s.pct_change().dropna().iloc[-p.vol_window :]
            if len(daily_ret) < max(10, p.vol_window // 2):
                continue
            ann_vol = float(daily_ret.std(ddof=1) * np.sqrt(252.0))
            ann_vol = max(ann_vol, 0.03)
            candidates.append((inst.symbol, mom, ann_vol))

        if not candidates:
            return {}

        # Sort by momentum descending and pick top_k
        candidates.sort(key=lambda item: item[1], reverse=True)
        selected = candidates[: p.top_k]

        inv_vols = np.array([1.0 / item[2] for item in selected], dtype=float)
        raw_w = inv_vols / inv_vols.sum()

        # Scale total risky allocation proportionally when fewer than top_k assets pass filter
        gross_scale = min(1.0, len(selected) / float(p.top_k))
        return {
            sym: float(w * gross_scale)
            for (sym, _, _), w in zip(selected, raw_w, strict=True)
        }

    @staticmethod
    def _blended_momentum(
        series: pd.Series,
        lookbacks: list[int],
        weights: np.ndarray,
        skip_days: int,
    ) -> float:
        end_idx = -1 - skip_days
        end_price = float(series.iloc[end_idx])
        if end_price <= 0:
            return float("nan")
        score = 0.0
        for lb, w in zip(lookbacks, weights, strict=True):
            start_price = float(series.iloc[end_idx - lb])
            if start_price <= 0:
                return float("nan")
            score += float(w) * (end_price / start_price - 1.0)
        return score
