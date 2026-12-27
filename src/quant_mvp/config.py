from __future__ import annotations

from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, Field, field_validator


class InstrumentConfig(BaseModel):
    symbol: str
    provider_symbol: str
    name: str
    provider: Literal["yfinance", "akshare", "futu"]
    market: Literal["US", "CN", "HK"]
    currency: Literal["USD", "CNY", "HKD"]
    sleeve: str
    is_cash_proxy: bool = False
    close_tz: str
    close_time: str = "16:00"

    def close_utc_for_date(self, trade_date: date) -> datetime:
        hour_str, minute_str = self.close_time.split(":")
        local_dt = datetime.combine(
            trade_date,
            time(int(hour_str), int(minute_str)),
            tzinfo=ZoneInfo(self.close_tz),
        )
        return local_dt.astimezone(UTC)


class FxPairConfig(BaseModel):
    symbol: str
    provider_symbol: str
    base_currency: Literal["USD", "CNY", "HKD"]
    quote_currency: Literal["USD", "CNY", "HKD"]
    provider: Literal["yfinance"] = "yfinance"
    close_tz: str = "UTC"
    close_time: str = "21:00"

    def close_utc_for_date(self, trade_date: date) -> datetime:
        hour_str, minute_str = self.close_time.split(":")
        local_dt = datetime.combine(
            trade_date,
            time(int(hour_str), int(minute_str)),
            tzinfo=ZoneInfo(self.close_tz),
        )
        return local_dt.astimezone(UTC)


class UniverseConfig(BaseModel):
    instruments: list[InstrumentConfig]
    fx_pairs: list[FxPairConfig] = Field(default_factory=list)

    def by_symbol(self) -> dict[str, InstrumentConfig]:
        return {inst.symbol: inst for inst in self.instruments}

    def risky_instruments(self) -> list[InstrumentConfig]:
        return [inst for inst in self.instruments if not inst.is_cash_proxy]


class WatchItemConfig(BaseModel):
    symbol: str
    provider_symbol: str
    name: str
    provider: Literal["yfinance", "akshare", "futu"] = "yfinance"
    market: Literal["US", "HK", "CN"]
    currency: Literal["USD", "HKD", "CNY"]
    category: Literal["index", "macro", "sector_etf", "leader"] = "sector_etf"
    sector: str = ""
    close_tz: str
    close_time: str = "16:00"

    def to_instrument(self) -> InstrumentConfig:
        return InstrumentConfig(
            symbol=self.symbol,
            provider_symbol=self.provider_symbol,
            name=self.name,
            provider=self.provider,
            market=self.market,
            currency=self.currency,
            sleeve=self.category,
            is_cash_proxy=False,
            close_tz=self.close_tz,
            close_time=self.close_time,
        )


class WatchlistConfig(BaseModel):
    items: list[WatchItemConfig] = Field(default_factory=list)

    def by_symbol(self) -> dict[str, WatchItemConfig]:
        return {item.symbol: item for item in self.items}

    def filter_markets(self, markets: set[str] | None = None) -> list[WatchItemConfig]:
        if not markets:
            return list(self.items)
        return [item for item in self.items if item.market in markets or item.category == "macro"]


class FomcMeetingConfig(BaseModel):
    start_date: str
    decision_date: str
    has_sep: bool = False
    note: str = ""


class FredSeriesConfig(BaseModel):
    series_id: str
    name: str
    group: Literal["fed", "inflation", "labor", "economy", "rates"]
    frequency: Literal["daily", "weekly", "monthly", "quarterly"] = "monthly"


class MacroCalendarConfig(BaseModel):
    fomc_meetings: list[FomcMeetingConfig] = Field(default_factory=list)
    fred_series: list[FredSeriesConfig] = Field(default_factory=list)


class Fund13FConfig(BaseModel):
    fund_id: str
    name: str
    manager: str = ""
    cik: str
    style: str = ""
    stance: Literal["long_biased", "long_short", "short_contrarian"] = "long_biased"


class TrackedEtfConfig(BaseModel):
    symbol: str
    provider_symbol: str
    name: str
    market: Literal["US", "HK", "CN"] = "US"
    category: str = ""


class SentimentStockConfig(BaseModel):
    symbol: str
    name: str
    market: Literal["US", "HK", "CN"] = "US"
    group: str = ""


class InstitutionalConfig(BaseModel):
    sec_user_agent: str = "QuantMVP/1.0 (quant-research@example.com)"
    funds: list[Fund13FConfig] = Field(default_factory=list)
    etfs: list[TrackedEtfConfig] = Field(default_factory=list)
    sentiment_stocks: list[SentimentStockConfig] = Field(default_factory=list)

    def fund_by_id(self) -> dict[str, Fund13FConfig]:
        return {f.fund_id: f for f in self.funds}

    def etf_by_symbol(self) -> dict[str, TrackedEtfConfig]:
        return {e.symbol: e for e in self.etfs}

    def sentiment_by_symbol(self) -> dict[str, SentimentStockConfig]:
        return {s.symbol: s for s in self.sentiment_stocks}


class EarningsSeasonRule(BaseModel):
    quarter: Literal["Q1", "Q2", "Q3", "Q4"]
    label: str
    start_mmdd: str
    end_mmdd: str
    note: str = ""


class EarningsStockConfig(BaseModel):
    symbol: str
    provider_symbol: str
    name: str
    market: Literal["US", "HK", "CN"] = "US"
    sector: str = ""
    priority: int = 1
    cik: str = ""


class EarningsCalendarConfig(BaseModel):
    seasons: list[EarningsSeasonRule] = Field(default_factory=list)
    focus_stocks: list[EarningsStockConfig] = Field(default_factory=list)

    def stock_by_symbol(self) -> dict[str, EarningsStockConfig]:
        return {s.symbol: s for s in self.focus_stocks}


class HyperscalerConfig(BaseModel):
    symbol: str
    name: str


class PolicyMilestoneConfig(BaseModel):
    event_date: str
    pillar: Literal["inflation_rebound", "ai_capex_slowdown", "policy_geopolitics"]
    title: str
    detail: str = ""


class RiskRadar2027Config(BaseModel):
    hyperscalers: list[HyperscalerConfig] = Field(default_factory=list)
    chip_memory_chain: list[str] = Field(default_factory=list)
    policy_milestones: list[PolicyMilestoneConfig] = Field(default_factory=list)


class GlobalEventConfig(BaseModel):
    event_date: str
    end_date: str | None = None
    category: Literal[
        "us_macro_release",
        "cn_hk_policy",
        "global_cb",
        "market_structure",
        "tech_ai_event",
        "sec_13f_deadline",
        "opec_energy",
    ]
    severity: Literal["HIGH", "MEDIUM", "INFO"] = "MEDIUM"
    market_impact: Literal["US", "HK", "ALL"] = "ALL"
    title: str
    detail: str = ""


class GlobalEventsConfig(BaseModel):
    events: list[GlobalEventConfig] = Field(default_factory=list)


class WatchAlertConfig(BaseModel):
    index_move_pct: float = 0.02
    etf_move_pct: float = 0.03
    leader_move_pct: float = 0.05
    index_gain_alert_pct: float = 0.015
    us_gain_alert_pct: float = 0.025
    hk_gain_alert_pct: float = 0.030
    gain_top_n: int = 5
    vix_elevated: float = 22.0
    vix_stress: float = 30.0
    vix_1d_jump_pct: float = 0.15
    volume_surge_ratio: float = 2.0
    usdjpy_1d_drop_pct: float = -0.012
    usdjpy_5d_drop_pct: float = -0.025
    usdjpy_20d_drop_pct: float = -0.040


class MacroRegimeConfig(BaseModel):
    enabled: bool = False
    vix_caution: float = 25.0
    vix_stress: float = 32.0
    vix_caution_scale: float = 0.75
    vix_stress_scale: float = 0.45
    credit_ma_window: int = 60
    credit_risk_off_scale: float = 0.80
    tnx_lookback_days: int = 20
    tnx_shock_bps: float = 50.0  # +0.50% jump in 10Y yield over 20d trims US long bonds
    tnx_bond_scale: float = 0.50
    min_risky_scale: float = 0.35


class MarketCostConfig(BaseModel):
    commission_bps: float = 2.0
    slippage_bps: float = 3.0

    @property
    def total_one_way_rate(self) -> float:
        return (self.commission_bps + self.slippage_bps) / 10_000.0


class RiskConfig(BaseModel):
    max_single_weight: float = 0.35
    max_market_weight: float = 0.65
    rebalance_deadband: float = 0.02
    max_drawdown_throttle: float = 0.15
    enable_drawdown_throttle: bool = False


class DataQualityConfig(BaseModel):
    max_daily_abs_return: float = 0.25
    max_staleness_days: int = 7
    min_history_days: int = 60


class DualMomentumParams(BaseModel):
    lookbacks: list[int] = Field(default_factory=lambda: [20, 60, 120])
    lookback_weights: list[float] = Field(default_factory=lambda: [0.25, 0.40, 0.35])
    skip_recent_days: int = 1
    trend_ma_window: int = 120
    vol_window: int = 60
    top_k: int = 4
    use_abs_momentum: bool = True

    @field_validator("lookback_weights")
    @classmethod
    def check_weights_positive(cls, v: list[float]) -> list[float]:
        if not v or sum(v) <= 0:
            raise ValueError("lookback_weights must sum to a positive number")
        return v


class TrendRiskParityParams(BaseModel):
    ma_windows: list[int] = Field(default_factory=lambda: [60, 120, 200])
    vol_window: int = 60
    target_annual_vol: float = 0.10
    max_leverage: float = 1.0


class StrategiesConfig(BaseModel):
    dual_momentum: DualMomentumParams = Field(default_factory=DualMomentumParams)
    trend_risk_parity: TrendRiskParityParams = Field(default_factory=TrendRiskParityParams)


class WalkForwardConfig(BaseModel):
    train_years: int = 3
    test_years: int = 1
    step_years: int = 1
    metric: Literal["sharpe", "calmar", "cagr"] = "sharpe"


class ValidationConfig(BaseModel):
    walk_forward: WalkForwardConfig = Field(default_factory=WalkForwardConfig)


class FutuConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 11111
    default_env: Literal["SIMULATE", "REAL"] = "SIMULATE"
    security_firm: str = "FUTUSECURITIES"
    order_type: Literal["NORMAL", "MARKET"] = "NORMAL"
    limit_price_slippage_bps: float = 20.0


class ExecutionGuardConfig(BaseModel):
    allow_real_trading: bool = False
    allowed_markets: list[str] = Field(default_factory=lambda: ["US", "HK"])
    max_single_order_notional_base: float = 200_000.0
    max_total_turnover_pct: float = 0.50
    max_orders_per_run: int = 12
    min_order_notional_base: float = 2_000.0


class SettingsConfig(BaseModel):
    base_currency: Literal["CNY", "USD"] = "CNY"
    initial_capital: float = 1_000_000.0
    rebalance_frequency: str = "W-FRI"
    decision_utc_hour: int = 22
    cash_symbol: dict[str, str] = Field(
        default_factory=lambda: {"CNY": "511990.SH", "USD": "BIL"}
    )
    costs: dict[str, MarketCostConfig] = Field(
        default_factory=lambda: {
            "US": MarketCostConfig(commission_bps=2.0, slippage_bps=3.0),
            "CN": MarketCostConfig(commission_bps=2.0, slippage_bps=4.0),
            "HK": MarketCostConfig(commission_bps=8.0, slippage_bps=10.0),
        }
    )
    risk: RiskConfig = Field(default_factory=RiskConfig)
    data_quality: DataQualityConfig = Field(default_factory=DataQualityConfig)
    strategies: StrategiesConfig = Field(default_factory=StrategiesConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    futu: FutuConfig = Field(default_factory=FutuConfig)
    execution_guards: ExecutionGuardConfig = Field(default_factory=ExecutionGuardConfig)
    watch_alerts: WatchAlertConfig = Field(default_factory=WatchAlertConfig)
    macro_regime: MacroRegimeConfig = Field(default_factory=MacroRegimeConfig)

    def default_cash_symbol(self) -> str:
        return self.cash_symbol.get(self.base_currency, "BIL")


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_universe(path: Path | None = None) -> UniverseConfig:
    cfg_path = path or (project_root() / "config" / "universe.yaml")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return UniverseConfig.model_validate(raw)


def load_settings(path: Path | None = None) -> SettingsConfig:
    cfg_path = path or (project_root() / "config" / "settings.yaml")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return SettingsConfig.model_validate(raw)


def load_watchlist(path: Path | None = None) -> WatchlistConfig:
    cfg_path = path or (project_root() / "config" / "watchlist.yaml")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return WatchlistConfig.model_validate(raw)


def load_macro_calendar(path: Path | None = None) -> MacroCalendarConfig:
    cfg_path = path or (project_root() / "config" / "macro_calendar.yaml")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return MacroCalendarConfig.model_validate(raw)


def load_institutional(path: Path | None = None) -> InstitutionalConfig:
    cfg_path = path or (project_root() / "config" / "institutional.yaml")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return InstitutionalConfig.model_validate(raw)


def load_earnings_calendar(path: Path | None = None) -> EarningsCalendarConfig:
    cfg_path = path or (project_root() / "config" / "earnings_calendar.yaml")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return EarningsCalendarConfig.model_validate(raw)


def load_risk_radar_2027(path: Path | None = None) -> RiskRadar2027Config:
    cfg_path = path or (project_root() / "config" / "risk_radar_2027.yaml")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return RiskRadar2027Config.model_validate(raw)


def load_global_events(path: Path | None = None) -> GlobalEventsConfig:
    cfg_path = path or (project_root() / "config" / "global_events_2027.yaml")
    if not cfg_path.exists():
        return GlobalEventsConfig()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return GlobalEventsConfig.model_validate(raw)
