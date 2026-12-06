from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AccountSnapshot(BaseModel):
    env: Literal["SIMULATE", "REAL"]
    market: str
    acc_id: int = 0
    currency: str
    total_assets: float
    cash: float
    buying_power: float = 0.0
    market_val: float = 0.0
    captured_at_utc: str


class BrokerPosition(BaseModel):
    symbol: str
    futu_code: str
    market: str
    currency: str
    qty: float
    can_sell_qty: float
    cost_price: float = 0.0
    market_val_local: float = 0.0
    unrealized_pnl: float = 0.0


class PlannedOrder(BaseModel):
    symbol: str
    futu_code: str
    name: str
    market: str
    currency: str
    side: Literal["BUY", "SELL"]
    qty: int
    lot_size: int = 1
    can_sell_qty: float = 0.0
    ref_price_local: float
    limit_price_local: float
    est_notional_local: float
    est_notional_base: float
    current_weight: float
    target_weight: float
    status: Literal[
        "READY",
        "SKIPPED_MARKET_FILTER",
        "SKIPPED_SUSPENDED",
        "SKIPPED_MIN_NOTIONAL",
        "SKIPPED_LOT_SIZE",
        "SKIPPED_NO_QUOTE",
    ] = "READY"
    reason: str = ""


class SubmittedOrder(BaseModel):
    symbol: str
    futu_code: str
    market: str
    side: Literal["BUY", "SELL"]
    qty: int
    limit_price_local: float
    order_id: str | None = None
    status: Literal["SUBMITTED", "DRY_RUN", "FAILED"]
    message: str = ""


class ExecutionReport(BaseModel):
    run_id: str
    strategy_name: str
    env: Literal["SIMULATE", "REAL"]
    dry_run: bool
    executed_at_utc: str
    base_currency: str
    total_equity_base: float
    guard_passed: bool
    guard_violations: list[str] = Field(default_factory=list)
    planned_orders: list[PlannedOrder] = Field(default_factory=list)
    submitted_orders: list[SubmittedOrder] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
