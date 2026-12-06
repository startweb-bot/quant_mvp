from __future__ import annotations

from quant_mvp.config import ExecutionGuardConfig
from quant_mvp.execution.models import PlannedOrder


class ExecutionRiskGuard:
    """Pre-trade hard safety checks enforced before any broker order submission."""

    def __init__(self, cfg: ExecutionGuardConfig) -> None:
        self.cfg = cfg

    def validate(
        self,
        orders: list[PlannedOrder],
        total_equity_base: float,
        env: str,
        allow_real_flag: bool = False,
        trade_password_present: bool = False,
        dry_run: bool = True,
    ) -> list[str]:
        violations: list[str] = []
        ready_orders = [o for o in orders if o.status == "READY"]

        # 1. Double-lock protection for REAL live trading
        if env == "REAL" and not dry_run:
            if not (self.cfg.allow_real_trading or allow_real_flag):
                violations.append(
                    "REAL trading is locked: set `execution_guards.allow_real_trading: true` "
                    "in settings.yaml or pass `--allow-real` explicitly."
                )
            if not trade_password_present:
                violations.append(
                    "REAL trading requires `FUTU_TRADE_PASSWORD` in `.env` to unlock OpenD trade session."
                )

        # 2. Order count limit
        if len(ready_orders) > self.cfg.max_orders_per_run:
            violations.append(
                f"Ready order count {len(ready_orders)} exceeds max_orders_per_run={self.cfg.max_orders_per_run}."
            )

        # 3. Per-order checks
        total_notional_base = 0.0
        allowed_mkts = {m.upper() for m in self.cfg.allowed_markets}
        for order in ready_orders:
            if order.market.upper() not in allowed_mkts:
                violations.append(
                    f"{order.symbol}: market '{order.market}' is not in allowed_markets={sorted(allowed_mkts)}."
                )
            if order.qty <= 0:
                violations.append(f"{order.symbol}: order qty must be > 0 (got {order.qty}).")
            if order.lot_size > 1 and order.qty % order.lot_size != 0:
                violations.append(
                    f"{order.symbol}: qty {order.qty} is not a multiple of lot_size {order.lot_size}."
                )
            if order.limit_price_local <= 0:
                violations.append(
                    f"{order.symbol}: limit_price_local must be > 0 (got {order.limit_price_local})."
                )
            if order.est_notional_base > self.cfg.max_single_order_notional_base:
                violations.append(
                    f"{order.symbol}: order notional {order.est_notional_base:,.0f} exceeds "
                    f"max_single_order_notional_base={self.cfg.max_single_order_notional_base:,.0f}."
                )
            if order.side == "SELL" and order.qty > order.can_sell_qty + 1e-9:
                violations.append(
                    f"{order.symbol}: SELL qty {order.qty} exceeds can_sell_qty {order.can_sell_qty} "
                    "(short-selling blocked by guard)."
                )
            total_notional_base += abs(order.est_notional_base)

        # 4. Aggregate turnover check
        if total_equity_base > 0 and ready_orders:
            one_way_turnover = total_notional_base / (2.0 * total_equity_base)
            if one_way_turnover > self.cfg.max_total_turnover_pct:
                violations.append(
                    f"Rebalance one-way turnover {one_way_turnover:.1%} exceeds "
                    f"max_total_turnover_pct={self.cfg.max_total_turnover_pct:.1%}."
                )

        return violations
