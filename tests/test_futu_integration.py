from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from quant_mvp.config import SettingsConfig, UniverseConfig
from quant_mvp.data.models import BAR_COLUMNS
from quant_mvp.data.providers.futu_provider import FutuProvider
from quant_mvp.execution.futu_broker import FutuBroker
from quant_mvp.execution.futu_symbols import from_futu_code, to_futu_code
from quant_mvp.execution.guards import ExecutionRiskGuard
from quant_mvp.execution.models import PlannedOrder
from quant_mvp.signals.generator import SignalAction, SignalPayload


class FakeQuoteContext:
    """Offline mock of futu.OpenQuoteContext supporting pagination, snapshots, and quota."""

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self.closed = False

    def request_history_kline(
        self,
        code: str,
        start: str,
        end: str,
        ktype: Any,
        autype: Any,
        max_count: int = 1000,
        page_req_key: Any = None,
    ) -> tuple[int, pd.DataFrame, Any]:
        mult = 1.2 if str(autype) == "HFQ" else 1.0
        if page_req_key is None:
            df = pd.DataFrame(
                {
                    "time_key": ["2025-01-02 00:00:00", "2025-01-03 00:00:00"],
                    "open": [100.0 * mult, 102.0 * mult],
                    "high": [103.0 * mult, 104.0 * mult],
                    "low": [99.0 * mult, 101.0 * mult],
                    "close": [101.0 * mult, 103.0 * mult],
                    "volume": [10000, 12000],
                }
            )
            return 0, df, "PAGE_2"
        df2 = pd.DataFrame(
            {
                "time_key": ["2025-01-06 00:00:00"],
                "open": [104.0 * mult],
                "high": [106.0 * mult],
                "low": [103.0 * mult],
                "close": [105.0 * mult],
                "volume": [15000],
            }
        )
        return 0, df2, None

    def get_market_snapshot(self, codes: list[str]) -> tuple[int, pd.DataFrame]:
        rows = []
        for c in codes:
            if c == "US.SPY":
                rows.append({"code": c, "last_price": 500.0, "lot_size": 1, "suspension": False})
            elif c == "HK.02800":
                rows.append({"code": c, "last_price": 20.0, "lot_size": 500, "suspension": False})
            elif c == "US.GLD":
                rows.append({"code": c, "last_price": 250.0, "lot_size": 1, "suspension": True})
        return 0, pd.DataFrame(rows)

    def get_history_kl_quota(self, get_detail: bool = False) -> tuple[int, dict[str, Any]]:
        return 0, {"used_quota": 12, "remain_quota": 288}

    def close(self) -> None:
        self.closed = True


class FakeTradeContext:
    """Offline mock of futu.OpenSecTradeContext recording unlock and place_order calls."""

    def __init__(self, market: str, host: str, port: int, security_firm: str, recorder: list[dict[str, Any]]) -> None:
        self.market = market
        self.recorder = recorder
        self.closed = False

    def accinfo_query(self, trd_env: Any, currency: Any) -> tuple[int, pd.DataFrame]:
        if self.market == "US":
            df = pd.DataFrame([{"acc_id": 1001, "total_assets": 50_000.0, "cash": 20_000.0, "market_val": 30_000.0, "power": 50_000.0}])
        else:
            df = pd.DataFrame([{"acc_id": 1002, "total_assets": 100_000.0, "cash": 60_000.0, "market_val": 40_000.0, "power": 100_000.0}])
        return 0, df

    def position_list_query(self, trd_env: Any) -> tuple[int, pd.DataFrame]:
        if self.market == "US":
            df = pd.DataFrame([{"code": "US.SPY", "qty": 60, "can_sell_qty": 60, "cost_price": 450.0, "market_val": 30_000.0, "pl_val": 3_000.0}])
        else:
            df = pd.DataFrame([{"code": "HK.02800", "qty": 2000, "can_sell_qty": 2000, "cost_price": 18.0, "market_val": 40_000.0, "pl_val": 4_000.0}])
        return 0, df

    def unlock_trade(self, password: str) -> tuple[int, str]:
        self.recorder.append({"op": "unlock", "market": self.market, "password_len": len(password)})
        return (0, "OK") if password == "secret123" else (-1, "wrong password")

    def place_order(
        self,
        price: float,
        qty: int,
        code: str,
        trd_side: Any,
        order_type: Any,
        trd_env: Any,
    ) -> tuple[int, pd.DataFrame]:
        self.recorder.append(
            {
                "op": "place_order",
                "market": self.market,
                "code": code,
                "side": str(trd_side),
                "qty": qty,
                "price": price,
                "order_type": str(order_type),
                "trd_env": str(trd_env),
            }
        )
        return 0, pd.DataFrame([{"order_id": f"ORD-{self.market}-{len(self.recorder)}"}])

    def close(self) -> None:
        self.closed = True


def test_futu_symbol_bidirectional_mapping(sample_universe: UniverseConfig) -> None:
    by_sym = sample_universe.by_symbol()
    assert to_futu_code("SPY", "US") == "US.SPY"
    assert to_futu_code("2800.HK", "HK") == "HK.02800"
    assert to_futu_code("700.HK", "HK") == "HK.00700"
    assert to_futu_code("510300.SH", "CN") == "SH.510300"
    assert to_futu_code("159915.SZ", "CN") == "SZ.159915"

    assert from_futu_code("US.SPY", by_sym) == "SPY"
    assert from_futu_code("HK.02800", by_sym) == "2800.HK"
    assert from_futu_code("SH.510300", by_sym) == "510300.SH"
    assert from_futu_code("SZ.159915", by_sym) == "159915.SZ"


def test_futu_provider_pagination_and_hfq_adj_factor(sample_universe: UniverseConfig) -> None:
    provider = FutuProvider(quote_ctx_factory=lambda h, p: FakeQuoteContext(h, p))
    spy = sample_universe.by_symbol()["SPY"]
    df = provider.fetch_bars(spy, date(2025, 1, 1), date(2025, 1, 10))

    assert list(df.columns) == BAR_COLUMNS
    assert len(df) == 3  # 2 rows from page 1 + 1 row from page 2
    assert (df["source"] == "futu").all()
    assert float(df.iloc[-1]["close"]) == pytest.approx(105.0)
    assert float(df.iloc[-1]["adj_close"]) == pytest.approx(126.0)
    assert float(df.iloc[-1]["adj_factor"]) == pytest.approx(1.2)

    quota = provider.get_history_quota()
    assert quota["remain_quota"] == 288


def test_futu_broker_sync_state_and_plan_orders(
    tmp_path: Path,
    sample_universe: UniverseConfig,
    sample_settings: SettingsConfig,
) -> None:
    calls: list[dict[str, Any]] = []
    quote_provider = FutuProvider(quote_ctx_factory=lambda h, p: FakeQuoteContext(h, p))
    broker = FutuBroker(
        settings=sample_settings,
        universe=sample_universe,
        env="SIMULATE",
        quote_provider=quote_provider,
        trade_ctx_factory=lambda m, h, p, sf: FakeTradeContext(m, h, p, sf, calls),
    )

    fx_map = {"CNY": 1.0, "USD": 7.0, "HKD": 0.9}
    state, accounts, positions = broker.sync_portfolio_state(
        fx_to_base=fx_map,
        markets=["US", "HK"],
        state_path=tmp_path / "portfolio_state.json",
    )

    # US 50k USD * 7 = 350k CNY + HK 100k HKD * 0.9 = 90k CNY -> 440k CNY total
    assert len(accounts) == 2
    assert state.total_equity == pytest.approx(440_000.0)
    assert state.weights["SPY"] == pytest.approx((30_000.0 * 7.0) / 440_000.0, rel=1e-4)
    assert state.weights["2800.HK"] == pytest.approx((40_000.0 * 0.9) / 440_000.0, rel=1e-4)

    # Build a synthetic signal with: SELL SPY, BUY 2800.HK (lot=500), BUY GLD (suspended), BUY 510300.SH (CN filtered)
    signal = SignalPayload(
        generated_at_utc=datetime.now(UTC).isoformat(),
        as_of_utc=datetime.now(UTC).isoformat(),
        strategy_name="trend_risk_parity",
        base_currency="CNY",
        total_equity=state.total_equity,
        quality_passed=True,
        actions=[
            SignalAction(
                symbol="2800.HK",
                name="HSI Tracker",
                market="HK",
                currency="HKD",
                action="BUY",
                current_weight=0.08,
                target_weight=0.14,
                delta_weight=0.06,
                est_amount_base=24_300.0,  # 27,000 HKD / 20 = 1350 shares -> floor to 1000 (lot 500)
            ),
            SignalAction(
                symbol="SPY",
                name="S&P 500",
                market="US",
                currency="USD",
                action="SELL",
                current_weight=0.47,
                target_weight=0.20,
                delta_weight=-0.27,
                est_amount_base=-70_000.0,  # 10,000 USD / 500 = 20 shares
            ),
            SignalAction(
                symbol="GLD",
                name="Gold",
                market="US",
                currency="USD",
                action="BUY",
                current_weight=0.0,
                target_weight=0.10,
                delta_weight=0.10,
                est_amount_base=44_000.0,
            ),
            SignalAction(
                symbol="510300.SH",
                name="CSI 300",
                market="CN",
                currency="CNY",
                action="BUY",
                current_weight=0.0,
                target_weight=0.20,
                delta_weight=0.20,
                est_amount_base=88_000.0,
            ),
        ],
    )

    orders = broker.plan_orders(signal=signal, positions=positions, fx_to_base=fx_map)
    by_sym = {o.symbol: o for o in orders}

    # SELL comes before BUY
    assert orders[0].symbol == "SPY" and orders[0].side == "SELL"
    assert by_sym["SPY"].status == "READY"
    assert by_sym["SPY"].qty == 20
    assert by_sym["SPY"].limit_price_local == pytest.approx(499.0)  # 500 * (1 - 20bps)

    # HK lot_size=500 rounding: 1350 -> 1000 shares
    assert by_sym["2800.HK"].status == "READY"
    assert by_sym["2800.HK"].qty == 1000
    assert by_sym["2800.HK"].lot_size == 500
    assert by_sym["2800.HK"].limit_price_local == pytest.approx(20.04)  # 20 * (1 + 20bps)

    # Suspended and non-allowed market skipped cleanly
    assert by_sym["GLD"].status == "SKIPPED_SUSPENDED"
    assert by_sym["510300.SH"].status == "SKIPPED_MARKET_FILTER"


def test_execution_risk_guard_blocks_unsafe_orders(sample_settings: SettingsConfig) -> None:
    guard = ExecutionRiskGuard(sample_settings.execution_guards)

    oversized_and_short = [
        PlannedOrder(
            symbol="2800.HK",
            futu_code="HK.02800",
            name="HSI",
            market="HK",
            currency="HKD",
            side="SELL",
            qty=750,  # odd lot for lot_size=500 AND > can_sell_qty=500
            lot_size=500,
            can_sell_qty=500,
            ref_price_local=20.0,
            limit_price_local=19.96,
            est_notional_local=15_000.0,
            est_notional_base=300_000.0,  # exceeds 200k single-order cap
            current_weight=0.5,
            target_weight=0.0,
            status="READY",
        )
    ]

    violations = guard.validate(
        orders=oversized_and_short,
        total_equity_base=200_000.0,  # turnover 75% > 50%
        env="REAL",
        allow_real_flag=False,
        trade_password_present=False,
        dry_run=False,
    )
    joined = "\n".join(violations)
    assert "REAL trading is locked" in joined
    assert "FUTU_TRADE_PASSWORD" in joined
    assert "multiple of lot_size" in joined
    assert "max_single_order_notional_base" in joined
    assert "short-selling blocked" in joined
    assert "max_total_turnover_pct" in joined


def test_futu_broker_execute_dry_run_simulate_and_real(
    tmp_path: Path,
    sample_universe: UniverseConfig,
    sample_settings: SettingsConfig,
) -> None:
    ready_orders = [
        PlannedOrder(
            symbol="SPY",
            futu_code="US.SPY",
            name="S&P 500",
            market="US",
            currency="USD",
            side="SELL",
            qty=10,
            lot_size=1,
            can_sell_qty=60,
            ref_price_local=500.0,
            limit_price_local=499.0,
            est_notional_local=5_000.0,
            est_notional_base=35_000.0,
            current_weight=0.4,
            target_weight=0.3,
            status="READY",
        ),
        PlannedOrder(
            symbol="2800.HK",
            futu_code="HK.02800",
            name="HSI",
            market="HK",
            currency="HKD",
            side="BUY",
            qty=500,
            lot_size=500,
            can_sell_qty=0,
            ref_price_local=20.0,
            limit_price_local=20.04,
            est_notional_local=10_000.0,
            est_notional_base=9_000.0,
            current_weight=0.0,
            target_weight=0.1,
            status="READY",
        ),
    ]

    # 1. Dry-run submits ZERO broker calls and archives audit JSON
    calls_dry: list[dict[str, Any]] = []
    broker_sim = FutuBroker(
        settings=sample_settings,
        universe=sample_universe,
        env="SIMULATE",
        quote_provider=FutuProvider(quote_ctx_factory=lambda h, p: FakeQuoteContext(h, p)),
        trade_ctx_factory=lambda m, h, p, sf: FakeTradeContext(m, h, p, sf, calls_dry),
    )
    dry_rep = broker_sim.execute_orders(
        strategy_name="trend_risk_parity",
        orders=ready_orders,
        total_equity_base=440_000.0,
        dry_run=True,
        archive_dir=tmp_path,
    )
    assert dry_rep.guard_passed is True
    assert len(calls_dry) == 0
    assert all(s.status == "DRY_RUN" for s in dry_rep.submitted_orders)
    assert len(list(tmp_path.glob("*.json"))) == 1

    # 2. SIMULATE live execution submits SELL then BUY without unlock_trade
    sim_rep = broker_sim.execute_orders(
        strategy_name="trend_risk_parity",
        orders=ready_orders,
        total_equity_base=440_000.0,
        dry_run=False,
        archive_dir=tmp_path,
    )
    assert sim_rep.guard_passed is True
    assert len(sim_rep.errors) == 0
    assert [c["op"] for c in calls_dry] == ["place_order", "place_order"]
    assert calls_dry[0]["side"] == "SELL" and calls_dry[1]["side"] == "BUY"

    # 3. REAL execution unlocks each market with trade_password before placing orders
    calls_real: list[dict[str, Any]] = []
    broker_real = FutuBroker(
        settings=sample_settings,
        universe=sample_universe,
        env="REAL",
        quote_provider=FutuProvider(quote_ctx_factory=lambda h, p: FakeQuoteContext(h, p)),
        trade_ctx_factory=lambda m, h, p, sf: FakeTradeContext(m, h, p, sf, calls_real),
    )
    real_rep = broker_real.execute_orders(
        strategy_name="trend_risk_parity",
        orders=ready_orders,
        total_equity_base=440_000.0,
        dry_run=False,
        allow_real=True,
        trade_password="secret123",
        archive_dir=tmp_path,
    )
    assert real_rep.guard_passed is True
    assert len(real_rep.errors) == 0
    assert [c["op"] for c in calls_real] == ["unlock", "place_order", "unlock", "place_order"]
    assert all(s.status == "SUBMITTED" and s.order_id for s in real_rep.submitted_orders)
