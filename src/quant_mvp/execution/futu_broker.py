from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from dotenv import load_dotenv

from quant_mvp.config import SettingsConfig, UniverseConfig, project_root
from quant_mvp.data.models import PortfolioState
from quant_mvp.data.providers.futu_provider import FutuProvider, _import_futu
from quant_mvp.execution.futu_symbols import from_futu_code, market_from_futu_code, to_futu_code
from quant_mvp.execution.guards import ExecutionRiskGuard
from quant_mvp.execution.models import (
    AccountSnapshot,
    BrokerPosition,
    ExecutionReport,
    PlannedOrder,
    SubmittedOrder,
)
from quant_mvp.signals.generator import SignalPayload

MARKET_CURRENCY = {"US": "USD", "HK": "HKD", "CN": "CNY"}


def _round_price_for_market(price: float, market: str) -> float:
    if market == "HK":
        # Conservative 3-decimal rounding for HK ETFs (many HK ETFs trade in 0.001-0.01 ticks)
        return round(price, 3)
    if market == "CN":
        return round(price, 3)
    return round(price, 2)


class FutuBroker:
    """Futu OpenD paper (SIMULATE) and live (REAL) execution adapter with strict pre-trade guards."""

    def __init__(
        self,
        settings: SettingsConfig,
        universe: UniverseConfig,
        env: Literal["SIMULATE", "REAL"] | None = None,
        quote_provider: FutuProvider | None = None,
        trade_ctx_factory: Callable[[str, str, int, str], Any] | None = None,
        ret_ok_value: int = 0,
    ) -> None:
        load_dotenv()
        self.settings = settings
        self.universe = universe
        self.by_symbol = universe.by_symbol()
        self.env: Literal["SIMULATE", "REAL"] = env or settings.futu.default_env
        self.host = os.getenv("FUTU_OPEND_HOST", settings.futu.host)
        self.port = int(os.getenv("FUTU_OPEND_PORT", str(settings.futu.port)))
        self.security_firm = os.getenv("FUTU_SECURITY_FIRM", settings.futu.security_firm)
        self.quote_provider = quote_provider or FutuProvider(host=self.host, port=self.port)
        self._trade_ctx_factory = trade_ctx_factory
        self._ret_ok_override = ret_ok_value
        self.guard = ExecutionRiskGuard(settings.execution_guards)

    def _open_trade_ctx(self, market: str) -> tuple[Any, int, Any]:
        if self._trade_ctx_factory is not None:
            ctx = self._trade_ctx_factory(market, self.host, self.port, self.security_firm)
            return ctx, self._ret_ok_override, None
        ft = _import_futu()
        trd_market_map = {
            "US": ft.TrdMarket.US,
            "HK": ft.TrdMarket.HK,
            "CN": ft.TrdMarket.CN,
        }
        sec_firm = getattr(ft.SecurityFirm, self.security_firm, ft.SecurityFirm.FUTUSECURITIES)
        ctx = ft.OpenSecTradeContext(
            filter_trdmarket=trd_market_map[market],
            host=self.host,
            port=self.port,
            security_firm=sec_firm,
        )
        return ctx, ft.RET_OK, ft

    def _trd_env_enum(self, ft: Any) -> Any:
        if ft is None:
            return self.env
        return ft.TrdEnv.REAL if self.env == "REAL" else ft.TrdEnv.SIMULATE

    def _currency_enum(self, ft: Any, currency: str) -> Any:
        if ft is None:
            return currency
        return getattr(ft.Currency, currency, ft.Currency.USD)

    def fetch_accounts_and_positions(
        self,
        markets: list[str] | None = None,
    ) -> tuple[list[AccountSnapshot], list[BrokerPosition]]:
        target_markets = [m.upper() for m in (markets or self.settings.execution_guards.allowed_markets)]
        now_iso = datetime.now(UTC).isoformat()
        accounts: list[AccountSnapshot] = []
        positions: list[BrokerPosition] = []

        for mkt in target_markets:
            ccy = MARKET_CURRENCY.get(mkt, "USD")
            ctx, ret_ok, ft = self._open_trade_ctx(mkt)
            try:
                trd_env = self._trd_env_enum(ft)
                ret_acc, acc_df = ctx.accinfo_query(
                    trd_env=trd_env,
                    currency=self._currency_enum(ft, ccy),
                )
                if ret_acc != ret_ok:
                    raise RuntimeError(f"Futu accinfo_query({mkt}, {self.env}) failed: {acc_df}")
                if isinstance(acc_df, pd.DataFrame) and not acc_df.empty:
                    row = acc_df.iloc[0]
                    accounts.append(
                        AccountSnapshot(
                            env=self.env,
                            market=mkt,
                            acc_id=int(row.get("acc_id", 0)) if pd.notna(row.get("acc_id", 0)) else 0,
                            currency=ccy,
                            total_assets=float(row.get("total_assets", 0.0) or 0.0),
                            cash=float(row.get("cash", 0.0) or 0.0),
                            buying_power=float(row.get("power", 0.0) or 0.0),
                            market_val=float(row.get("market_val", 0.0) or 0.0),
                            captured_at_utc=now_iso,
                        )
                    )

                ret_pos, pos_df = ctx.position_list_query(trd_env=trd_env)
                if ret_pos != ret_ok:
                    raise RuntimeError(f"Futu position_list_query({mkt}, {self.env}) failed: {pos_df}")
                if isinstance(pos_df, pd.DataFrame) and not pos_df.empty:
                    for _, prow in pos_df.iterrows():
                        qty = float(prow.get("qty", 0.0) or 0.0)
                        if abs(qty) < 1e-9:
                            continue
                        code = str(prow["code"])
                        canonical = from_futu_code(code, self.by_symbol)
                        pos_mkt = market_from_futu_code(code)
                        pos_ccy = MARKET_CURRENCY.get(pos_mkt, ccy)
                        positions.append(
                            BrokerPosition(
                                symbol=canonical,
                                futu_code=code,
                                market=pos_mkt,
                                currency=pos_ccy,
                                qty=qty,
                                can_sell_qty=float(prow.get("can_sell_qty", qty) or 0.0),
                                cost_price=float(prow.get("cost_price", 0.0) or 0.0),
                                market_val_local=float(prow.get("market_val", 0.0) or 0.0),
                                unrealized_pnl=float(prow.get("pl_val", 0.0) or 0.0),
                            )
                        )
            finally:
                ctx.close()

        return accounts, positions

    def sync_portfolio_state(
        self,
        fx_to_base: dict[str, float],
        markets: list[str] | None = None,
        state_path: Path | None = None,
    ) -> tuple[PortfolioState, list[AccountSnapshot], list[BrokerPosition]]:
        """Pull real Futu account equity and holdings and persist into portfolio_state.json."""
        accounts, positions = self.fetch_accounts_and_positions(markets=markets)
        total_equity_base = 0.0
        for acc in accounts:
            fx = float(fx_to_base.get(acc.currency, 1.0))
            total_equity_base += acc.total_assets * fx

        weights: dict[str, float] = {}
        if total_equity_base > 0:
            for pos in positions:
                fx = float(fx_to_base.get(pos.currency, 1.0))
                val_base = pos.market_val_local * fx
                if val_base > 0:
                    weights[pos.symbol] = weights.get(pos.symbol, 0.0) + val_base / total_equity_base

        state = PortfolioState(
            as_of_date=datetime.now(UTC).date().isoformat(),
            base_currency=self.settings.base_currency,
            total_equity=round(total_equity_base, 2),
            weights={k: round(v, 6) for k, v in sorted(weights.items())},
        )
        out_path = state_path or (project_root() / "data" / "state" / "portfolio_state.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        return state, accounts, positions

    def plan_orders(
        self,
        signal: SignalPayload,
        positions: list[BrokerPosition],
        fx_to_base: dict[str, float],
        snapshots_df: pd.DataFrame | None = None,
    ) -> list[PlannedOrder]:
        """Translate SignalPayload actions into lot-aligned, risk-annotated PlannedOrders."""
        pos_map = {p.symbol: p for p in positions}
        allowed_mkts = {m.upper() for m in self.settings.execution_guards.allowed_markets}

        actionable = [a for a in signal.actions if a.action in {"BUY", "SELL"}]
        if not actionable:
            return []

        # Fetch live snapshots for eligible instruments if caller didn't supply them
        if snapshots_df is None:
            eligible_insts = [
                self.by_symbol[a.symbol]
                for a in actionable
                if a.symbol in self.by_symbol and a.market.upper() in allowed_mkts
            ]
            snapshots_df = self.quote_provider.fetch_snapshots(eligible_insts) if eligible_insts else pd.DataFrame()

        snap_by_code: dict[str, dict[str, Any]] = {}
        if not snapshots_df.empty and "code" in snapshots_df.columns:
            for _, row in snapshots_df.iterrows():
                snap_by_code[str(row["code"]).upper()] = row.to_dict()

        slip_rate = self.settings.futu.limit_price_slippage_bps / 10_000.0
        min_notional = self.settings.execution_guards.min_order_notional_base

        planned: list[PlannedOrder] = []
        for act in actionable:
            futu_code = to_futu_code(act.symbol, act.market)
            side: Literal["BUY", "SELL"] = "BUY" if act.action == "BUY" else "SELL"
            pos = pos_map.get(act.symbol)
            can_sell = pos.can_sell_qty if pos else 0.0
            fx = float(fx_to_base.get(act.currency, 1.0))

            if act.market.upper() not in allowed_mkts:
                planned.append(
                    PlannedOrder(
                        symbol=act.symbol,
                        futu_code=futu_code,
                        name=act.name,
                        market=act.market,
                        currency=act.currency,
                        side=side,
                        qty=0,
                        lot_size=1,
                        can_sell_qty=can_sell,
                        ref_price_local=act.latest_price_local or 0.0,
                        limit_price_local=0.0,
                        est_notional_local=0.0,
                        est_notional_base=abs(act.est_amount_base),
                        current_weight=act.current_weight,
                        target_weight=act.target_weight,
                        status="SKIPPED_MARKET_FILTER",
                        reason=f"Market {act.market} not in allowed_markets={sorted(allowed_mkts)}",
                    )
                )
                continue

            snap = snap_by_code.get(futu_code.upper())
            if snap is None:
                planned.append(
                    PlannedOrder(
                        symbol=act.symbol,
                        futu_code=futu_code,
                        name=act.name,
                        market=act.market,
                        currency=act.currency,
                        side=side,
                        qty=0,
                        lot_size=1,
                        can_sell_qty=can_sell,
                        ref_price_local=0.0,
                        limit_price_local=0.0,
                        est_notional_local=0.0,
                        est_notional_base=0.0,
                        current_weight=act.current_weight,
                        target_weight=act.target_weight,
                        status="SKIPPED_NO_QUOTE",
                        reason="Missing live snapshot quote from OpenD",
                    )
                )
                continue

            if bool(snap.get("suspension", False)):
                planned.append(
                    PlannedOrder(
                        symbol=act.symbol,
                        futu_code=futu_code,
                        name=act.name,
                        market=act.market,
                        currency=act.currency,
                        side=side,
                        qty=0,
                        lot_size=int(snap.get("lot_size", 1) or 1),
                        can_sell_qty=can_sell,
                        ref_price_local=float(snap.get("last_price", 0.0) or 0.0),
                        limit_price_local=0.0,
                        est_notional_local=0.0,
                        est_notional_base=0.0,
                        current_weight=act.current_weight,
                        target_weight=act.target_weight,
                        status="SKIPPED_SUSPENDED",
                        reason="Instrument is currently suspended",
                    )
                )
                continue

            ref_price = float(snap.get("last_price", 0.0) or 0.0)
            lot_size = max(1, int(snap.get("lot_size", 1) or 1))
            if ref_price <= 0:
                planned.append(
                    PlannedOrder(
                        symbol=act.symbol,
                        futu_code=futu_code,
                        name=act.name,
                        market=act.market,
                        currency=act.currency,
                        side=side,
                        qty=0,
                        lot_size=lot_size,
                        can_sell_qty=can_sell,
                        ref_price_local=0.0,
                        limit_price_local=0.0,
                        est_notional_local=0.0,
                        est_notional_base=0.0,
                        current_weight=act.current_weight,
                        target_weight=act.target_weight,
                        status="SKIPPED_NO_QUOTE",
                        reason="Snapshot last_price <= 0",
                    )
                )
                continue

            target_notional_base = abs(act.est_amount_base)
            target_notional_local = target_notional_base / max(fx, 1e-8)

            # Protective marketable limit price
            raw_limit = ref_price * (1.0 + slip_rate) if side == "BUY" else ref_price * (1.0 - slip_rate)
            limit_price = _round_price_for_market(raw_limit, act.market)

            raw_shares = target_notional_local / ref_price
            if side == "SELL":
                if act.target_weight <= 1e-6:
                    # Full exit: sell all available shares aligned to lot_size
                    raw_shares = can_sell
                else:
                    raw_shares = min(raw_shares, can_sell)

            qty = int(math.floor(raw_shares / lot_size) * lot_size)
            est_local = qty * ref_price
            est_base = est_local * fx

            if qty <= 0:
                status = "SKIPPED_LOT_SIZE"
                reason = f"Rounded qty=0 (raw={raw_shares:.1f}, lot_size={lot_size}, can_sell={can_sell:.0f})"
            elif est_base < min_notional and not (side == "SELL" and act.target_weight <= 1e-6):
                status = "SKIPPED_MIN_NOTIONAL"
                reason = f"Est notional {est_base:,.0f} < min_order_notional_base={min_notional:,.0f}"
            else:
                status = "READY"
                reason = ""

            planned.append(
                PlannedOrder(
                    symbol=act.symbol,
                    futu_code=futu_code,
                    name=act.name,
                    market=act.market,
                    currency=act.currency,
                    side=side,
                    qty=qty,
                    lot_size=lot_size,
                    can_sell_qty=can_sell,
                    ref_price_local=ref_price,
                    limit_price_local=limit_price,
                    est_notional_local=round(est_local, 2),
                    est_notional_base=round(est_base, 2),
                    current_weight=act.current_weight,
                    target_weight=act.target_weight,
                    status=status,
                    reason=reason,
                )
            )

        # Always execute SELL orders first to free up cash before BUY orders
        planned.sort(key=lambda o: (0 if o.side == "SELL" else 1, 0 if o.status == "READY" else 1, o.symbol))
        return planned

    def execute_orders(
        self,
        strategy_name: str,
        orders: list[PlannedOrder],
        total_equity_base: float,
        dry_run: bool = True,
        allow_real: bool = False,
        trade_password: str | None = None,
        archive_dir: Path | None = None,
    ) -> ExecutionReport:
        """Validate orders against ExecutionRiskGuard and submit to Futu OpenD (or dry-run)."""
        now_utc = datetime.now(UTC)
        run_id = f"{now_utc.strftime('%Y%m%d_%H%M%S')}_{self.env.lower()}"
        pwd = trade_password if trade_password is not None else os.getenv("FUTU_TRADE_PASSWORD", "").strip()

        violations = self.guard.validate(
            orders=orders,
            total_equity_base=total_equity_base,
            env=self.env,
            allow_real_flag=allow_real,
            trade_password_present=bool(pwd),
            dry_run=dry_run,
        )

        ready_orders = [o for o in orders if o.status == "READY"]
        submitted: list[SubmittedOrder] = []
        errors: list[str] = []

        if violations:
            report = ExecutionReport(
                run_id=run_id,
                strategy_name=strategy_name,
                env=self.env,
                dry_run=dry_run,
                executed_at_utc=now_utc.isoformat(),
                base_currency=self.settings.base_currency,
                total_equity_base=total_equity_base,
                guard_passed=False,
                guard_violations=violations,
                planned_orders=orders,
                submitted_orders=[],
                errors=[],
            )
            self._archive_report(report, archive_dir)
            return report

        if dry_run:
            for order in ready_orders:
                submitted.append(
                    SubmittedOrder(
                        symbol=order.symbol,
                        futu_code=order.futu_code,
                        market=order.market,
                        side=order.side,
                        qty=order.qty,
                        limit_price_local=order.limit_price_local,
                        order_id=None,
                        status="DRY_RUN",
                        message="Dry-run mode: order validated by risk guard, not sent to OpenD.",
                    )
                )
        else:
            # Group by market while preserving SELL-before-BUY order inside each market
            markets_present = list(dict.fromkeys(o.market for o in ready_orders))
            for mkt in markets_present:
                mkt_orders = [o for o in ready_orders if o.market == mkt]
                ctx, ret_ok, ft = self._open_trade_ctx(mkt)
                try:
                    if self.env == "REAL":
                        ret_unlock, unlock_msg = ctx.unlock_trade(password=pwd)
                        if ret_unlock != ret_ok:
                            err = f"Futu unlock_trade({mkt}) failed: {unlock_msg}"
                            errors.append(err)
                            for o in mkt_orders:
                                submitted.append(
                                    SubmittedOrder(
                                        symbol=o.symbol,
                                        futu_code=o.futu_code,
                                        market=o.market,
                                        side=o.side,
                                        qty=o.qty,
                                        limit_price_local=o.limit_price_local,
                                        status="FAILED",
                                        message=err,
                                    )
                                )
                            continue

                    trd_env = self._trd_env_enum(ft)
                    order_type_val = (
                        getattr(ft.OrderType, self.settings.futu.order_type, ft.OrderType.NORMAL)
                        if ft is not None
                        else self.settings.futu.order_type
                    )

                    for order in mkt_orders:
                        trd_side = (
                            (ft.TrdSide.BUY if order.side == "BUY" else ft.TrdSide.SELL)
                            if ft is not None
                            else order.side
                        )
                        ret_ord, ord_data = ctx.place_order(
                            price=order.limit_price_local,
                            qty=order.qty,
                            code=order.futu_code,
                            trd_side=trd_side,
                            order_type=order_type_val,
                            trd_env=trd_env,
                        )
                        if ret_ord == ret_ok:
                            order_id = (
                                str(ord_data.iloc[0]["order_id"])
                                if isinstance(ord_data, pd.DataFrame) and not ord_data.empty and "order_id" in ord_data.columns
                                else str(ord_data)
                            )
                            submitted.append(
                                SubmittedOrder(
                                    symbol=order.symbol,
                                    futu_code=order.futu_code,
                                    market=order.market,
                                    side=order.side,
                                    qty=order.qty,
                                    limit_price_local=order.limit_price_local,
                                    order_id=order_id,
                                    status="SUBMITTED",
                                    message="Accepted by Futu OpenD",
                                )
                            )
                        else:
                            err = f"place_order({order.futu_code}, {order.side} {order.qty}) failed: {ord_data}"
                            errors.append(err)
                            submitted.append(
                                SubmittedOrder(
                                    symbol=order.symbol,
                                    futu_code=order.futu_code,
                                    market=order.market,
                                    side=order.side,
                                    qty=order.qty,
                                    limit_price_local=order.limit_price_local,
                                    status="FAILED",
                                    message=err,
                                )
                            )
                finally:
                    ctx.close()

        report = ExecutionReport(
            run_id=run_id,
            strategy_name=strategy_name,
            env=self.env,
            dry_run=dry_run,
            executed_at_utc=now_utc.isoformat(),
            base_currency=self.settings.base_currency,
            total_equity_base=total_equity_base,
            guard_passed=True,
            guard_violations=[],
            planned_orders=orders,
            submitted_orders=submitted,
            errors=errors,
        )
        self._archive_report(report, archive_dir)
        return report

    @staticmethod
    def _archive_report(report: ExecutionReport, archive_dir: Path | None) -> Path:
        out_dir = archive_dir or (project_root() / "reports" / "executions")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{report.run_id}_{report.strategy_name}.json"
        out_path.write_text(
            json.dumps(report.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out_path
