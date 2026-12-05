from __future__ import annotations

from datetime import UTC, date, datetime

from quant_mvp.config import DataQualityConfig, UniverseConfig
from quant_mvp.data.models import MarketPanel, QualityReport, SymbolQualityStat, safe_nan_to_none


def run_quality_checks(
    panel: MarketPanel,
    universe: UniverseConfig,
    cfg: DataQualityConfig,
    reference_date: date | None = None,
) -> QualityReport:
    """Validate completeness, freshness, positive prices, and return sanity before running strategies."""
    ref_date = reference_date or datetime.now(UTC).date()
    errors: list[str] = []
    warnings: list[str] = []
    stats: list[SymbolQualityStat] = []

    by_sym = universe.by_symbol()
    panel_syms = set(panel.symbols)

    for sym, inst in by_sym.items():
        if sym not in panel_syms:
            errors.append(f"{sym}: missing completely from local store")
            stats.append(SymbolQualityStat(symbol=sym, market=inst.market, rows=0, status="MISSING"))
            continue

        tradable_mask = panel.tradable[sym]
        obs_close = panel.adj_close.loc[tradable_mask, sym].dropna()
        obs_open = panel.raw_open.loc[tradable_mask, sym].dropna()
        rows = len(obs_close)

        if rows == 0:
            errors.append(f"{sym}: zero valid observations")
            stats.append(SymbolQualityStat(symbol=sym, market=inst.market, rows=0, status="EMPTY"))
            continue

        first_dt = obs_close.index[0].date()
        last_dt = obs_close.index[-1].date()
        staleness = (ref_date - last_dt).days

        invalid_prices = int((obs_close <= 0).sum() + (obs_open <= 0).sum())
        daily_ret = obs_close.pct_change().dropna()
        max_abs_ret = float(daily_ret.abs().max()) if not daily_ret.empty else 0.0

        status = "OK"
        if invalid_prices > 0:
            errors.append(f"{sym}: found {invalid_prices} non-positive prices")
            status = "ERROR"
        if rows < cfg.min_history_days:
            warnings.append(f"{sym}: only {rows} trading days (< {cfg.min_history_days})")
            if status == "OK":
                status = "WARN"
        if staleness > cfg.max_staleness_days:
            warnings.append(
                f"{sym}: latest bar is {last_dt.isoformat()} ({staleness}d stale > {cfg.max_staleness_days}d)"
            )
            if status == "OK":
                status = "STALE"
        if max_abs_ret > cfg.max_daily_abs_return:
            warnings.append(
                f"{sym}: max single-day return {max_abs_ret:.2%} exceeds {cfg.max_daily_abs_return:.0%}"
            )
            if status == "OK":
                status = "WARN"

        stats.append(
            SymbolQualityStat(
                symbol=sym,
                market=inst.market,
                rows=rows,
                first_date=first_dt.isoformat(),
                last_date=last_dt.isoformat(),
                staleness_days=staleness,
                max_abs_daily_ret=safe_nan_to_none(max_abs_ret),
                invalid_price_count=invalid_prices,
                status=status,
            )
        )

    # Check FX completeness
    for ccy in panel.fx_to_base.columns:
        fx_series = panel.fx_to_base[ccy]
        if fx_series.isna().any() or (fx_series <= 0).any():
            errors.append(f"FX({ccy}->{panel.base_currency}): contains NaN or non-positive rate")

    return QualityReport(
        passed=len(errors) == 0,
        checked_at_utc=datetime.now(UTC).isoformat(),
        errors=errors,
        warnings=warnings,
        stats=stats,
    )
