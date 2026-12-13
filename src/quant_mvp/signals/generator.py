from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from quant_mvp.config import SettingsConfig, UniverseConfig, project_root
from quant_mvp.data.models import MarketPanel, PortfolioState, QualityReport
from quant_mvp.data.quality import run_quality_checks
from quant_mvp.strategies import build_strategy
from quant_mvp.strategies.macro_regime import MacroPanel, MacroRegimeOverlay
from quant_mvp.strategies.risk import RiskOverlay


class SignalAction(BaseModel):
    symbol: str
    name: str
    market: str
    currency: str
    action: str  # BUY | SELL | HOLD
    current_weight: float
    target_weight: float
    delta_weight: float
    est_amount_base: float
    latest_price_local: float | None = None
    latest_date: str | None = None


class SignalPayload(BaseModel):
    generated_at_utc: str
    as_of_utc: str
    strategy_name: str
    base_currency: str
    total_equity: float
    quality_passed: bool
    quality_errors: list[str] = Field(default_factory=list)
    quality_warnings: list[str] = Field(default_factory=list)
    actions: list[SignalAction] = Field(default_factory=list)
    markdown_summary: str = ""


def load_or_init_portfolio_state(
    settings: SettingsConfig,
    state_path: Path | None = None,
) -> PortfolioState:
    path = state_path or (project_root() / "data" / "state" / "portfolio_state.json")
    if path.exists():
        return PortfolioState.model_validate_json(path.read_text(encoding="utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    state = PortfolioState(
        as_of_date=datetime.now(UTC).date().isoformat(),
        base_currency=settings.base_currency,
        total_equity=settings.initial_capital,
        weights={},
    )
    path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
    return state


def generate_rebalance_signal(
    panel: MarketPanel,
    settings: SettingsConfig,
    universe: UniverseConfig,
    strategy_name: str,
    state: PortfolioState,
    as_of_utc: datetime | None = None,
    archive_dir: Path | None = None,
    macro_panel: MacroPanel | None = None,
) -> tuple[SignalPayload, QualityReport]:
    """Run quality gate + causal strategy inference + delta calculation against portfolio state."""
    now_utc = datetime.now(UTC)
    cutoff_utc = as_of_utc or now_utc
    quality = run_quality_checks(
        panel=panel,
        universe=universe,
        cfg=settings.data_quality,
        reference_date=cutoff_utc.date(),
    )

    by_symbol = universe.by_symbol()
    if not quality.passed:
        md = (
            f"### ⚠️ Quant Signal ABORTED ({strategy_name})\n\n"
            f"Data quality gate failed at `{cutoff_utc.isoformat()}`:\n"
            + "\n".join(f"- {err}" for err in quality.errors)
        )
        payload = SignalPayload(
            generated_at_utc=now_utc.isoformat(),
            as_of_utc=cutoff_utc.isoformat(),
            strategy_name=strategy_name,
            base_currency=settings.base_currency,
            total_equity=state.total_equity,
            quality_passed=False,
            quality_errors=quality.errors,
            quality_warnings=quality.warnings,
            actions=[],
            markdown_summary=md,
        )
        return payload, quality

    causal_panel = panel.slice_as_of(cutoff_utc)
    strategy = build_strategy(strategy_name, settings)
    raw_target = strategy.generate_weights(
        as_of_utc=cutoff_utc,
        panel=causal_panel,
        universe=universe.instruments,
    )
    overlay = RiskOverlay(settings.risk)
    risky_target = overlay.apply(raw_target, by_symbol)
    if macro_panel is not None and settings.macro_regime.enabled:
        macro_overlay = MacroRegimeOverlay(settings.macro_regime)
        risky_target = macro_overlay.apply(
            risky_target,
            by_symbol,
            as_of_utc=cutoff_utc,
            macro_panel=macro_panel,
        )

    # Park residual weight in cash proxy ETF
    target_weights = dict(risky_target)
    cash_sym = settings.default_cash_symbol()
    unallocated = max(0.0, 1.0 - sum(target_weights.values()))
    if unallocated > 1e-4 and cash_sym in by_symbol:
        target_weights[cash_sym] = target_weights.get(cash_sym, 0.0) + unallocated

    deadband = settings.risk.rebalance_deadband
    involved = sorted(set(state.weights.keys()) | set(target_weights.keys()))
    actions: list[SignalAction] = []

    for sym in involved:
        inst = by_symbol.get(sym)
        curr_w = float(state.weights.get(sym, 0.0))
        tgt_w = float(target_weights.get(sym, 0.0))
        delta_w = tgt_w - curr_w

        is_full_exit = tgt_w <= 1e-6 and curr_w > 1e-6
        if not is_full_exit and abs(delta_w) < deadband:
            action_str = "HOLD"
            effective_delta = 0.0
        elif delta_w > 0:
            action_str = "BUY"
            effective_delta = delta_w
        else:
            action_str = "SELL"
            effective_delta = delta_w

        latest_px: float | None = None
        latest_dt: str | None = None
        if sym in causal_panel.raw_close.columns:
            obs = causal_panel.raw_close.loc[causal_panel.tradable[sym], sym].dropna()
            if not obs.empty:
                latest_px = float(obs.iloc[-1])
                latest_dt = pd.Timestamp(obs.index[-1]).strftime("%Y-%m-%d")

        actions.append(
            SignalAction(
                symbol=sym,
                name=inst.name if inst else sym,
                market=inst.market if inst else "OTHER",
                currency=inst.currency if inst else settings.base_currency,
                action=action_str,
                current_weight=curr_w,
                target_weight=tgt_w,
                delta_weight=effective_delta,
                est_amount_base=effective_delta * state.total_equity,
                latest_price_local=latest_px,
                latest_date=latest_dt,
            )
        )

    # Sort: SELL first, then BUY, then HOLD by target weight descending
    order_rank = {"SELL": 0, "BUY": 1, "HOLD": 2}
    actions.sort(key=lambda a: (order_rank.get(a.action, 9), -a.target_weight, a.symbol))

    md_lines = [
        f"### Quant MVP Rebalance Signal — `{strategy_name}`",
        f"- **Decision Cutoff (UTC)**: `{cutoff_utc.strftime('%Y-%m-%d %H:%M UTC')}`",
        f"- **Base Currency**: `{settings.base_currency}` | **Portfolio Equity**: `{state.total_equity:,.0f}`",
        "- **Execution Rule**: Next tradable market OPEN per exchange calendar",
        "",
        "| Action | Symbol | Name | Market | Curr W | Target W | Delta W | Est. Amount | Last Close |",
        "| :---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in actions:
        px_str = f"{a.latest_price_local:.3f} ({a.latest_date})" if a.latest_price_local else "N/A"
        md_lines.append(
            f"| **{a.action}** | `{a.symbol}` | {a.name} | {a.market} | "
            f"{a.current_weight * 100:.1f}% | {a.target_weight * 100:.1f}% | "
            f"{a.delta_weight * 100:+.1f}% | {a.est_amount_base:+,.0f} | {px_str} |"
        )
    if quality.warnings:
        md_lines.extend(["", "**Data Warnings:**", *[f"- {w}" for w in quality.warnings[:5]]])

    payload = SignalPayload(
        generated_at_utc=now_utc.isoformat(),
        as_of_utc=cutoff_utc.isoformat(),
        strategy_name=strategy_name,
        base_currency=settings.base_currency,
        total_equity=state.total_equity,
        quality_passed=True,
        quality_errors=[],
        quality_warnings=quality.warnings,
        actions=actions,
        markdown_summary="\n".join(md_lines),
    )

    out_dir = archive_dir or (project_root() / "reports" / "signals")
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_file = out_dir / f"{cutoff_utc.strftime('%Y-%m-%d')}_{strategy_name}.json"
    archive_file.write_text(
        json.dumps(payload.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload, quality
