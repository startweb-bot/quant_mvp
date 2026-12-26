from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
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
    base_target_weight: float | None = None
    macro_scale: float = 1.0
    est_shares: float | None = None
    ret_20d: float | None = None
    ret_60d: float | None = None
    ann_vol_60d: float | None = None
    above_ma200: bool | None = None
    rationale: str = ""


class SignalPayload(BaseModel):
    generated_at_utc: str
    as_of_utc: str
    strategy_name: str
    base_currency: str
    total_equity: float
    quality_passed: bool
    quality_errors: list[str] = Field(default_factory=list)
    quality_warnings: list[str] = Field(default_factory=list)
    macro_scale: float = 1.0
    gross_risk_weight: float = 0.0
    cash_weight: float = 0.0
    est_turnover: float = 0.0
    buy_count: int = 0
    sell_count: int = 0
    hold_count: int = 0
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
    base_risky_target = overlay.apply(raw_target, by_symbol)
    risky_target = dict(base_risky_target)
    effective_macro_scale = 1.0
    if macro_panel is not None and settings.macro_regime.enabled:
        macro_overlay = MacroRegimeOverlay(settings.macro_regime)
        risky_target = macro_overlay.apply(
            base_risky_target,
            by_symbol,
            as_of_utc=cutoff_utc,
            macro_panel=macro_panel,
        )
        base_sum = sum(base_risky_target.values())
        adj_sum = sum(risky_target.values())
        if base_sum > 1e-6:
            effective_macro_scale = round(adj_sum / base_sum, 4)

    # Park residual weight in cash proxy ETF
    target_weights = dict(risky_target)
    cash_sym = settings.default_cash_symbol()
    base_target_weights = dict(base_risky_target)
    base_unalloc = max(0.0, 1.0 - sum(base_target_weights.values()))
    if base_unalloc > 1e-4 and cash_sym in by_symbol:
        base_target_weights[cash_sym] = base_target_weights.get(cash_sym, 0.0) + base_unalloc

    unallocated = max(0.0, 1.0 - sum(target_weights.values()))
    if unallocated > 1e-4 and cash_sym in by_symbol:
        target_weights[cash_sym] = target_weights.get(cash_sym, 0.0) + unallocated

    deadband = settings.risk.rebalance_deadband
    involved = sorted(set(state.weights.keys()) | set(target_weights.keys()) | set(base_target_weights.keys()))
    actions: list[SignalAction] = []

    for sym in involved:
        inst = by_symbol.get(sym)
        curr_w = float(state.weights.get(sym, 0.0))
        tgt_w = float(target_weights.get(sym, 0.0))
        base_w = float(base_target_weights.get(sym, 0.0))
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
        ret_20d: float | None = None
        ret_60d: float | None = None
        ann_vol_60d: float | None = None
        above_ma200: bool | None = None
        if sym in causal_panel.raw_close.columns:
            obs = causal_panel.raw_close.loc[causal_panel.tradable[sym], sym].dropna()
            if not obs.empty:
                latest_px = float(obs.iloc[-1])
                latest_dt = pd.Timestamp(obs.index[-1]).strftime("%Y-%m-%d")
        if sym in causal_panel.adj_close.columns:
            adj = causal_panel.adj_close.loc[causal_panel.tradable[sym], sym].dropna().astype(float)
            if len(adj) > 20 and adj.iloc[-21] > 0:
                ret_20d = float(adj.iloc[-1] / adj.iloc[-21] - 1.0)
            if len(adj) > 60 and adj.iloc[-61] > 0:
                ret_60d = float(adj.iloc[-1] / adj.iloc[-61] - 1.0)
            if len(adj) >= 61:
                rets = adj.pct_change().dropna().tail(60)
                if len(rets) >= 20:
                    ann_vol_60d = float(rets.std(ddof=1) * np.sqrt(252.0))
            if len(adj) >= 200:
                ma200 = float(adj.tail(200).mean())
                above_ma200 = bool(adj.iloc[-1] >= ma200)

        est_amount_base = effective_delta * state.total_equity
        est_shares: float | None = None
        ccy = inst.currency if inst else settings.base_currency
        if latest_px and latest_px > 0 and abs(est_amount_base) > 1.0:
            fx_rate = 1.0
            if ccy in causal_panel.fx_to_base.columns:
                fx_s = causal_panel.fx_to_base[ccy].dropna()
                if not fx_s.empty and float(fx_s.iloc[-1]) > 0:
                    fx_rate = float(fx_s.iloc[-1])
            est_shares = round((est_amount_base / fx_rate) / latest_px, 1)

        is_cash = bool(inst and inst.is_cash_proxy) or sym == cash_sym
        sym_macro_scale = (
            round(tgt_w / base_w, 3)
            if (not is_cash and base_w > 1e-4 and abs(tgt_w - base_w) > 1e-4)
            else (effective_macro_scale if not is_cash else 1.0)
        )
        if is_cash:
            if effective_macro_scale < 0.99:
                rationale = f"宏观风控降仓至 {effective_macro_scale:.2f}x，闲置资金泊入现金替代"
            else:
                rationale = "未分配仓位自动配置现金替代 ETF"
        elif action_str == "HOLD":
            if abs(delta_w) > 1e-4:
                rationale = f"偏差 {delta_w * 100:+.1f}% 未超 {deadband * 100:.1f}% 调仓死区，维持观望"
            else:
                rationale = "当前仓位与目标一致"
        elif is_full_exit:
            trend_txt = "跌破 MA200" if above_ma200 is False else "动量排名落选"
            rationale = f"{trend_txt}，模型清仓退出"
        elif action_str == "BUY":
            parts: list[str] = []
            if above_ma200 is True:
                parts.append("MA200 多头")
            if ret_60d is not None:
                parts.append(f"60日动量 {ret_60d * 100:+.1f}%")
            if ann_vol_60d is not None:
                parts.append(f"波动 {ann_vol_60d * 100:.1f}%")
            if sym_macro_scale < 0.99:
                parts.append(f"宏观缩放 {sym_macro_scale:.2f}x")
            rationale = " · ".join(parts) if parts else "模型目标权重上调"
        else:
            parts = []
            if sym_macro_scale < 0.99:
                parts.append(f"宏观风控缩放 {sym_macro_scale:.2f}x")
            if ret_60d is not None:
                parts.append(f"60日动量 {ret_60d * 100:+.1f}%")
            rationale = " · ".join(parts) if parts else "风险平价/动量权重下调"

        actions.append(
            SignalAction(
                symbol=sym,
                name=inst.name if inst else sym,
                market=inst.market if inst else "OTHER",
                currency=ccy,
                action=action_str,
                current_weight=curr_w,
                target_weight=tgt_w,
                delta_weight=effective_delta,
                est_amount_base=est_amount_base,
                latest_price_local=latest_px,
                latest_date=latest_dt,
                base_target_weight=round(base_w, 6),
                macro_scale=sym_macro_scale,
                est_shares=est_shares,
                ret_20d=round(ret_20d, 4) if ret_20d is not None else None,
                ret_60d=round(ret_60d, 4) if ret_60d is not None else None,
                ann_vol_60d=round(ann_vol_60d, 4) if ann_vol_60d is not None else None,
                above_ma200=above_ma200,
                rationale=rationale,
            )
        )

    # Sort: SELL first, then BUY, then HOLD by target weight descending
    order_rank = {"SELL": 0, "BUY": 1, "HOLD": 2}
    actions.sort(key=lambda a: (order_rank.get(a.action, 9), -a.target_weight, a.symbol))

    gross_risk_w = sum(
        a.target_weight
        for a in actions
        if not (by_symbol.get(a.symbol) and by_symbol[a.symbol].is_cash_proxy) and a.symbol != cash_sym
    )
    cash_w = max(0.0, 1.0 - gross_risk_w)
    est_turnover = sum(abs(a.delta_weight) for a in actions) / 2.0
    buy_cnt = sum(1 for a in actions if a.action == "BUY")
    sell_cnt = sum(1 for a in actions if a.action == "SELL")
    hold_cnt = sum(1 for a in actions if a.action == "HOLD")

    md_lines = [
        f"### Quant MVP Rebalance Signal — `{strategy_name}`",
        f"- **Decision Cutoff (UTC)**: `{cutoff_utc.strftime('%Y-%m-%d %H:%M UTC')}`",
        f"- **Base Currency**: `{settings.base_currency}` | **Portfolio Equity**: `{state.total_equity:,.0f}`",
        f"- **Exposure**: Risky `{gross_risk_w * 100:.1f}%` | Cash `{cash_w * 100:.1f}%` | Macro Scale `{effective_macro_scale:.2f}x` | Est. Turnover `{est_turnover * 100:.1f}%`",
        "- **Execution Rule**: Next tradable market OPEN per exchange calendar",
        "",
        "| Action | Symbol | Name | Market | Curr W | Target W | Delta W | Est. Amount | Last Close | Rationale |",
        "| :---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for a in actions:
        px_str = f"{a.latest_price_local:.3f} ({a.latest_date})" if a.latest_price_local else "N/A"
        md_lines.append(
            f"| **{a.action}** | `{a.symbol}` | {a.name} | {a.market} | "
            f"{a.current_weight * 100:.1f}% | {a.target_weight * 100:.1f}% | "
            f"{a.delta_weight * 100:+.1f}% | {a.est_amount_base:+,.0f} | {px_str} | {a.rationale} |"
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
        macro_scale=effective_macro_scale,
        gross_risk_weight=round(gross_risk_w, 4),
        cash_weight=round(cash_w, 4),
        est_turnover=round(est_turnover, 4),
        buy_count=buy_cnt,
        sell_count=sell_cnt,
        hold_count=hold_cnt,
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
