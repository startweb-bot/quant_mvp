from __future__ import annotations

from collections import defaultdict

from quant_mvp.config import InstrumentConfig, RiskConfig


class RiskOverlay:
    """Portfolio-level constraints applied after strategy signal generation."""

    def __init__(self, cfg: RiskConfig) -> None:
        self.cfg = cfg

    def apply(
        self,
        raw_weights: dict[str, float],
        universe_by_symbol: dict[str, InstrumentConfig],
        current_drawdown: float = 0.0,
    ) -> dict[str, float]:
        # Remove non-positive or tiny weights
        weights = {sym: float(w) for sym, w in raw_weights.items() if w > 1e-6}
        if not weights:
            return {}

        # 1. Single-asset cap (excess stays unallocated -> goes to cash proxy, avoiding over-concentration)
        weights = {sym: min(w, self.cfg.max_single_weight) for sym, w in weights.items()}

        # 2. Single-market exposure cap
        market_totals: dict[str, float] = defaultdict(float)
        for sym, w in weights.items():
            inst = universe_by_symbol.get(sym)
            mkt = inst.market if inst else "OTHER"
            market_totals[mkt] += w

        for mkt, total in market_totals.items():
            if total > self.cfg.max_market_weight and total > 0:
                scale = self.cfg.max_market_weight / total
                for sym in list(weights.keys()):
                    inst = universe_by_symbol.get(sym)
                    if (inst.market if inst else "OTHER") == mkt:
                        weights[sym] *= scale

        # 3. Optional drawdown throttle
        if (
            self.cfg.enable_drawdown_throttle
            and current_drawdown <= -abs(self.cfg.max_drawdown_throttle)
        ):
            weights = {sym: w * 0.5 for sym, w in weights.items()}

        # 4. Ensure gross exposure <= 1.0
        gross = sum(weights.values())
        if gross > 1.0:
            weights = {sym: w / gross for sym, w in weights.items()}

        return weights
