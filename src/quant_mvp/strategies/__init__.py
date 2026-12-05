from __future__ import annotations

from quant_mvp.config import DualMomentumParams, SettingsConfig, TrendRiskParityParams
from quant_mvp.strategies.base import Strategy
from quant_mvp.strategies.benchmarks import Classic6040Benchmark, EqualWeightBenchmark
from quant_mvp.strategies.dual_momentum import DualMomentumVolStrategy
from quant_mvp.strategies.trend_risk_parity import TrendRiskParityStrategy


def build_strategy(
    name: str,
    settings: SettingsConfig,
    param_overrides: dict[str, object] | None = None,
) -> Strategy:
    overrides = param_overrides or {}
    if name == "dual_momentum":
        merged = settings.strategies.dual_momentum.model_dump()
        merged.update(overrides)
        return DualMomentumVolStrategy(
            params=DualMomentumParams.model_validate(merged),
            cash_symbol=settings.default_cash_symbol(),
            name="dual_momentum",
        )
    if name == "trend_risk_parity":
        merged = settings.strategies.trend_risk_parity.model_dump()
        merged.update(overrides)
        return TrendRiskParityStrategy(
            params=TrendRiskParityParams.model_validate(merged),
            name="trend_risk_parity",
        )
    if name == "benchmark_equal_weight":
        return EqualWeightBenchmark()
    if name == "benchmark_60_40":
        return Classic6040Benchmark()
    raise ValueError(
        f"Unknown strategy '{name}'. Available: dual_momentum, trend_risk_parity, "
        "benchmark_equal_weight, benchmark_60_40"
    )
