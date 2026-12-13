from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import pandas as pd

from quant_mvp.config import SettingsConfig, UniverseConfig
from quant_mvp.data.models import MarketPanel
from quant_mvp.strategies.base import Strategy
from quant_mvp.strategies.macro_regime import MacroPanel, MacroRegimeOverlay
from quant_mvp.strategies.risk import RiskOverlay

from .metrics import (
    PerformanceMetrics,
    compute_drawdown_series,
    compute_metrics,
    market_attribution,
)


@dataclass
class TradeRecord:
    decision_date: pd.Timestamp
    exec_date: pd.Timestamp
    symbol: str
    market: str
    side: str
    notional_base: float
    price_base: float
    units_delta: float
    cost_base: float
    target_weight: float


@dataclass
class BacktestResult:
    strategy_name: str
    base_currency: str
    nav: pd.Series
    drawdown: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    metrics: PerformanceMetrics
    market_contrib: pd.Series
    fx_return_contrib: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)


def _select_rebalance_dates(dates: pd.DatetimeIndex, frequency: str) -> set[pd.Timestamp]:
    if dates.empty:
        return set()
    freq = frequency.upper()
    if freq == "D":
        return set(dates)

    s = pd.Series(dates, index=dates)
    if freq.startswith("W"):
        # Take the last available trading day of each calendar week
        grouped = s.groupby(dates.to_period("W-SUN")).last()
        return set(grouped.values)
    if freq in {"M", "ME", "BM"}:
        grouped = s.groupby(dates.to_period("M")).last()
        return set(grouped.values)
    raise ValueError(f"Unsupported rebalance frequency: {frequency}")


class CrossMarketBacktester:
    """Strictly causal cross-market portfolio backtester (T close -> T+1 open execution)."""

    def __init__(
        self,
        settings: SettingsConfig,
        universe: UniverseConfig,
        apply_risk_overlay: bool = True,
    ) -> None:
        self.settings = settings
        self.universe = universe
        self.by_symbol = universe.by_symbol()
        self.apply_risk_overlay = apply_risk_overlay
        self.risk_overlay = RiskOverlay(settings.risk)
        self.macro_overlay = MacroRegimeOverlay(settings.macro_regime)

    def run(
        self,
        panel: MarketPanel,
        strategy: Strategy,
        start_date: date | None = None,
        end_date: date | None = None,
        rebalance_frequency: str | None = None,
        macro_panel: MacroPanel | None = None,
        strategy_name_override: str | None = None,
    ) -> BacktestResult:
        dates = panel.dates
        if start_date is not None:
            start_ts = pd.Timestamp(start_date)
        else:
            start_ts = dates[0]
        if end_date is not None:
            end_ts = pd.Timestamp(end_date)
        else:
            end_ts = dates[-1]

        sim_dates = dates[(dates >= start_ts) & (dates <= end_ts)]
        if len(sim_dates) < 2:
            raise ValueError("Insufficient dates in simulation window.")

        freq = rebalance_frequency or self.settings.rebalance_frequency
        rebal_dates = _select_rebalance_dates(sim_dates, freq)
        # Always generate an initial signal on the first simulation date
        rebal_dates.add(sim_dates[0])

        symbols = panel.symbols
        cash_sym = self.settings.default_cash_symbol()
        has_cash_sym = cash_sym in symbols

        units: dict[str, float] = {s: 0.0 for s in symbols}
        cash_balance = float(self.settings.initial_capital)

        pending_targets: dict[str, float] = {}
        pending_decision_date: pd.Timestamp | None = None

        nav_records: list[float] = []
        weight_rows: list[dict[str, float]] = []
        trade_records: list[TradeRecord] = []

        adj_open_base = panel.adj_open_base
        adj_close_base = panel.adj_close_base
        tradable = panel.tradable
        adj_close_local = panel.adj_close
        fx_to_base = panel.fx_to_base

        peak_nav = cash_balance
        fx_contrib_total = 0.0
        prev_dt: pd.Timestamp | None = None

        for dt in sim_dates:
            # --- 1. Execute queued targets at day `dt` open (strictly after decision date) ---
            if pending_targets and pending_decision_date is not None and dt > pending_decision_date:
                # Estimate portfolio equity at open
                equity_open = cash_balance
                open_prices: dict[str, float] = {}
                for sym, u in units.items():
                    if abs(u) < 1e-12:
                        continue
                    if bool(tradable.at[dt, sym]) and pd.notna(adj_open_base.at[dt, sym]):
                        px = float(adj_open_base.at[dt, sym])
                    elif prev_dt is not None and pd.notna(adj_close_base.at[prev_dt, sym]):
                        px = float(adj_close_base.at[prev_dt, sym])
                    else:
                        px = float(adj_close_base.at[dt, sym]) if pd.notna(adj_close_base.at[dt, sym]) else 0.0
                    open_prices[sym] = px
                    equity_open += u * px

                # Identify tradable pending legs
                executable: list[tuple[str, float, float, float]] = []
                # tuple: (sym, delta_val, exec_px, target_w)
                for sym, target_w in list(pending_targets.items()):
                    if not bool(tradable.at[dt, sym]):
                        continue
                    exec_px = adj_open_base.at[dt, sym]
                    if pd.isna(exec_px) or float(exec_px) <= 0:
                        continue
                    exec_px_f = float(exec_px)
                    curr_val = units[sym] * exec_px_f
                    desired_val = target_w * equity_open
                    delta_val = desired_val - curr_val

                    # Deadband: avoid tiny rebalance trades unless fully exiting
                    is_full_exit = target_w <= 1e-9 and curr_val > 1e-6
                    if (
                        not is_full_exit
                        and equity_open > 0
                        and abs(delta_val) / equity_open < self.settings.risk.rebalance_deadband
                    ):
                        del pending_targets[sym]
                        continue

                    executable.append((sym, delta_val, exec_px_f, target_w))

                # Execute SELLS first, then BUYS
                sells = [x for x in executable if x[1] < 0]
                buys = [x for x in executable if x[1] > 0]

                for sym, delta_val, exec_px_f, target_w in sells:
                    sell_notional = min(abs(delta_val), units[sym] * exec_px_f)
                    if sell_notional <= 1e-6:
                        del pending_targets[sym]
                        continue
                    cost_rate = self._cost_rate(sym)
                    cost = sell_notional * cost_rate
                    units_delta = -sell_notional / exec_px_f
                    units[sym] = max(0.0, units[sym] + units_delta)
                    cash_balance += sell_notional - cost
                    trade_records.append(
                        TradeRecord(
                            decision_date=pending_decision_date,
                            exec_date=dt,
                            symbol=sym,
                            market=panel.markets[sym],
                            side="SELL",
                            notional_base=-sell_notional,
                            price_base=exec_px_f,
                            units_delta=units_delta,
                            cost_base=cost,
                            target_weight=target_w,
                        )
                    )
                    del pending_targets[sym]

                total_buy_requested = sum(x[1] for x in buys)
                if total_buy_requested > 0 and cash_balance > 1e-6:
                    # Reserve space for costs so cash stays >= 0
                    max_cost_rate = max(self._cost_rate(x[0]) for x in buys)
                    available_for_notional = cash_balance / (1.0 + max_cost_rate)
                    scale = min(1.0, available_for_notional / total_buy_requested)
                    for sym, delta_val, exec_px_f, target_w in buys:
                        buy_notional = delta_val * scale
                        if buy_notional <= 1e-6:
                            del pending_targets[sym]
                            continue
                        cost_rate = self._cost_rate(sym)
                        cost = buy_notional * cost_rate
                        units_delta = buy_notional / exec_px_f
                        units[sym] += units_delta
                        cash_balance -= buy_notional + cost
                        trade_records.append(
                            TradeRecord(
                                decision_date=pending_decision_date,
                                exec_date=dt,
                                symbol=sym,
                                market=panel.markets[sym],
                                side="BUY",
                                notional_base=buy_notional,
                                price_base=exec_px_f,
                                units_delta=units_delta,
                                cost_base=cost,
                                target_weight=target_w,
                            )
                        )
                        del pending_targets[sym]

            # --- 2. Mark-to-market at day `dt` close ---
            holdings_val: dict[str, float] = {}
            total_val = cash_balance
            for sym, u in units.items():
                if abs(u) < 1e-12:
                    holdings_val[sym] = 0.0
                    continue
                px = adj_close_base.at[dt, sym]
                val = u * float(px) if pd.notna(px) else 0.0
                holdings_val[sym] = val
                total_val += val

            # Approximate daily FX contribution from previous day's foreign holdings
            if prev_dt is not None and total_val > 0 and len(nav_records) > 0:
                prev_nav = nav_records[-1]
                prev_w = weight_rows[-1]
                for sym, w_prev in prev_w.items():
                    if sym == "_CASH" or w_prev <= 1e-9:
                        continue
                    ccy = panel.currencies[sym]
                    if ccy == panel.base_currency:
                        continue
                    fx_prev = float(fx_to_base.at[prev_dt, ccy])
                    fx_curr = float(fx_to_base.at[dt, ccy])
                    if fx_prev > 0 and pd.notna(adj_close_local.at[prev_dt, sym]):
                        fx_ret = fx_curr / fx_prev - 1.0
                        fx_contrib_total += w_prev * fx_ret * (prev_nav / self.settings.initial_capital)

            nav_records.append(total_val)
            peak_nav = max(peak_nav, total_val)
            curr_dd = total_val / peak_nav - 1.0 if peak_nav > 0 else 0.0

            row_w = {sym: (val / total_val if total_val > 0 else 0.0) for sym, val in holdings_val.items()}
            row_w["_CASH"] = cash_balance / total_val if total_val > 0 else 1.0
            weight_rows.append(row_w)

            # --- 3. Generate rebalance target after close of rebalance dates ---
            if dt in rebal_dates:
                decision_utc = datetime(
                    dt.year,
                    dt.month,
                    dt.day,
                    self.settings.decision_utc_hour,
                    0,
                    tzinfo=UTC,
                )
                causal_panel = panel.slice_as_of(decision_utc)
                raw_target = strategy.generate_weights(
                    as_of_utc=decision_utc,
                    panel=causal_panel,
                    universe=self.universe.instruments,
                )
                if self.apply_risk_overlay:
                    risky_target = self.risk_overlay.apply(
                        raw_target,
                        self.by_symbol,
                        current_drawdown=curr_dd,
                    )
                    if macro_panel is not None and self.settings.macro_regime.enabled:
                        risky_target = self.macro_overlay.apply(
                            risky_target,
                            self.by_symbol,
                            as_of_utc=decision_utc,
                            macro_panel=macro_panel,
                        )
                else:
                    risky_target = {k: v for k, v in raw_target.items() if v > 1e-6}

                # Park unallocated weight in cash proxy ETF if it is trading
                full_target: dict[str, float] = {s: 0.0 for s in symbols}
                for sym, w in risky_target.items():
                    if sym in full_target:
                        full_target[sym] = w

                allocated = sum(full_target.values())
                unallocated = max(0.0, 1.0 - allocated)
                if (
                    has_cash_sym
                    and unallocated > 1e-4
                    and cash_sym in causal_panel.adj_close_base.columns
                    and causal_panel.adj_close_base[cash_sym].notna().any()
                ):
                    full_target[cash_sym] = full_target.get(cash_sym, 0.0) + unallocated

                # Queue legs for any symbol currently held or targeted > 0
                pending_targets = {
                    sym: w
                    for sym, w in full_target.items()
                    if w > 1e-6 or units[sym] > 1e-9
                }
                pending_decision_date = dt

            prev_dt = dt

        display_name = strategy_name_override or strategy.name
        nav_series = pd.Series(nav_records, index=sim_dates, name=display_name, dtype=float)
        dd_series = compute_drawdown_series(nav_series)
        weights_df = pd.DataFrame(weight_rows, index=sim_dates)
        trades_df = pd.DataFrame([t.__dict__ for t in trade_records])
        metrics = compute_metrics(nav_series, trades_df, self.settings.initial_capital)
        contrib = market_attribution(weights_df.drop(columns=["_CASH"], errors="ignore"), adj_close_base, self.by_symbol)

        return BacktestResult(
            strategy_name=display_name,
            base_currency=panel.base_currency,
            nav=nav_series,
            drawdown=dd_series,
            weights=weights_df,
            trades=trades_df,
            metrics=metrics,
            market_contrib=contrib,
            fx_return_contrib=float(fx_contrib_total),
            metadata={
                "rebalance_frequency": freq,
                "apply_risk_overlay": self.apply_risk_overlay,
                "macro_overlay_enabled": bool(macro_panel is not None and self.settings.macro_regime.enabled),
            },
        )

    def _cost_rate(self, symbol: str) -> float:
        inst = self.by_symbol.get(symbol)
        mkt = inst.market if inst else "US"
        cost_cfg = self.settings.costs.get(mkt)
        return cost_cfg.total_one_way_rate if cost_cfg else 0.0005
