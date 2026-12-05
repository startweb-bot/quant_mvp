from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from quant_mvp.config import SettingsConfig, UniverseConfig
from quant_mvp.data.models import MarketPanel
from quant_mvp.strategies import build_strategy

from .engine import BacktestResult, CrossMarketBacktester
from .metrics import PerformanceMetrics, compute_drawdown_series, compute_metrics


@dataclass
class PlateauResult:
    strategy_name: str
    x_param: str
    y_param: str
    x_values: list[object]
    y_values: list[object]
    sharpe_grid: pd.DataFrame
    cagr_grid: pd.DataFrame
    max_dd_grid: pd.DataFrame


@dataclass
class WalkForwardFold:
    fold_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    best_params: dict[str, object]
    is_sharpe: float
    oos_sharpe: float
    oos_cagr: float
    oos_max_dd: float


@dataclass
class WalkForwardResult:
    strategy_name: str
    folds: list[WalkForwardFold]
    oos_nav: pd.Series
    oos_drawdown: pd.Series
    oos_metrics: PerformanceMetrics
    avg_is_sharpe: float
    avg_oos_sharpe: float
    efficiency_ratio: float


def default_param_grid(strategy_name: str) -> tuple[str, list[object], str, list[object], list[dict[str, object]]]:
    if strategy_name == "dual_momentum":
        x_name = "trend_ma_window"
        x_vals: list[object] = [60, 90, 120, 150, 200]
        y_name = "top_k"
        y_vals: list[object] = [2, 3, 4, 5, 6]
        grid = [{x_name: x, y_name: y} for y in y_vals for x in x_vals]
        return x_name, x_vals, y_name, y_vals, grid

    if strategy_name == "trend_risk_parity":
        x_name = "vol_window"
        x_vals = [20, 40, 60, 90, 120]
        y_name = "target_annual_vol"
        y_vals = [0.06, 0.08, 0.10, 0.12, 0.15]
        grid = [{x_name: x, y_name: y} for y in y_vals for x in x_vals]
        return x_name, x_vals, y_name, y_vals, grid

    raise ValueError(f"No default validation grid for strategy '{strategy_name}'")


def run_parameter_plateau(
    panel: MarketPanel,
    settings: SettingsConfig,
    universe: UniverseConfig,
    strategy_name: str,
    start_date: date | None = None,
    end_date: date | None = None,
) -> PlateauResult:
    x_name, x_vals, y_name, y_vals, _ = default_param_grid(strategy_name)
    bt = CrossMarketBacktester(settings=settings, universe=universe, apply_risk_overlay=True)

    sharpe_df = pd.DataFrame(index=y_vals, columns=x_vals, dtype=float)
    cagr_df = pd.DataFrame(index=y_vals, columns=x_vals, dtype=float)
    mdd_df = pd.DataFrame(index=y_vals, columns=x_vals, dtype=float)

    for y in y_vals:
        for x in x_vals:
            strat = build_strategy(strategy_name, settings, {x_name: x, y_name: y})
            res = bt.run(panel, strat, start_date=start_date, end_date=end_date)
            sharpe_df.loc[y, x] = res.metrics.sharpe
            cagr_df.loc[y, x] = res.metrics.cagr
            mdd_df.loc[y, x] = res.metrics.max_drawdown

    return PlateauResult(
        strategy_name=strategy_name,
        x_param=x_name,
        y_param=y_name,
        x_values=x_vals,
        y_values=y_vals,
        sharpe_grid=sharpe_df,
        cagr_grid=cagr_df,
        max_dd_grid=mdd_df,
    )


def _metric_value(res: BacktestResult, metric_name: str) -> float:
    return float(getattr(res.metrics, metric_name))


def run_walk_forward(
    panel: MarketPanel,
    settings: SettingsConfig,
    universe: UniverseConfig,
    strategy_name: str,
    start_date: date | None = None,
    end_date: date | None = None,
    candidate_params: list[dict[str, object]] | None = None,
) -> WalkForwardResult:
    """Rolling In-Sample parameter selection -> strictly Out-of-Sample evaluation."""
    wf_cfg = settings.validation.walk_forward
    dates = panel.dates
    first_dt = pd.Timestamp(start_date) if start_date else dates[0]
    last_dt = pd.Timestamp(end_date) if end_date else dates[-1]

    if candidate_params is None:
        _, _, _, _, candidate_params = default_param_grid(strategy_name)

    bt = CrossMarketBacktester(settings=settings, universe=universe, apply_risk_overlay=True)

    folds: list[WalkForwardFold] = []
    oos_segments: list[pd.Series] = []
    oos_trades_list: list[pd.DataFrame] = []

    fold_id = 1
    cursor = first_dt
    while True:
        train_start = cursor
        train_end = train_start + pd.DateOffset(years=wf_cfg.train_years) - pd.Timedelta(days=1)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + pd.DateOffset(years=wf_cfg.test_years) - pd.Timedelta(days=1)

        if test_start >= last_dt:
            break
        actual_test_end = min(test_end, last_dt)

        # Ensure sufficient dates in both windows
        train_dates = dates[(dates >= train_start) & (dates <= train_end)]
        test_dates = dates[(dates >= test_start) & (dates <= actual_test_end)]
        if len(train_dates) < 60 or len(test_dates) < 20:
            break

        # Select best params strictly on In-Sample window
        best_score = -np.inf
        best_params: dict[str, object] = candidate_params[0]
        best_is_sharpe = 0.0

        for params in candidate_params:
            strat = build_strategy(strategy_name, settings, params)
            is_res = bt.run(
                panel,
                strat,
                start_date=train_start.date(),
                end_date=train_end.date(),
            )
            score = _metric_value(is_res, wf_cfg.metric)
            if np.isfinite(score) and score > best_score:
                best_score = score
                best_params = dict(params)
                best_is_sharpe = is_res.metrics.sharpe

        # Evaluate frozen best_params strictly on Out-of-Sample window
        oos_strat = build_strategy(strategy_name, settings, best_params)
        oos_res = bt.run(
            panel,
            oos_strat,
            start_date=test_start.date(),
            end_date=actual_test_end.date(),
        )

        # Normalize OOS segment to daily returns for seamless stitching
        oos_segments.append(oos_res.nav)
        if not oos_res.trades.empty:
            oos_trades_list.append(oos_res.trades)

        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_start=train_start.strftime("%Y-%m-%d"),
                train_end=train_end.strftime("%Y-%m-%d"),
                test_start=test_start.strftime("%Y-%m-%d"),
                test_end=actual_test_end.strftime("%Y-%m-%d"),
                best_params=best_params,
                is_sharpe=float(best_is_sharpe),
                oos_sharpe=float(oos_res.metrics.sharpe),
                oos_cagr=float(oos_res.metrics.cagr),
                oos_max_dd=float(oos_res.metrics.max_drawdown),
            )
        )

        fold_id += 1
        cursor = cursor + pd.DateOffset(years=wf_cfg.step_years)

    if not oos_segments:
        raise ValueError("Not enough historical span to construct any walk-forward folds.")

    # Stitch OOS NAV segments multiplicatively starting at initial_capital
    stitched_parts: list[pd.Series] = []
    running_capital = float(settings.initial_capital)
    for seg in oos_segments:
        scaled = seg / float(seg.iloc[0]) * running_capital
        if stitched_parts and scaled.index[0] <= stitched_parts[-1].index[-1]:
            scaled = scaled[scaled.index > stitched_parts[-1].index[-1]]
        if not scaled.empty:
            stitched_parts.append(scaled)
            running_capital = float(scaled.iloc[-1])

    oos_nav = pd.concat(stitched_parts).rename(f"{strategy_name}_walk_forward_oos")
    oos_dd = compute_drawdown_series(oos_nav)
    all_trades = pd.concat(oos_trades_list, ignore_index=True) if oos_trades_list else pd.DataFrame()
    oos_metrics = compute_metrics(oos_nav, all_trades, settings.initial_capital)

    avg_is = float(np.mean([f.is_sharpe for f in folds]))
    avg_oos = float(np.mean([f.oos_sharpe for f in folds]))
    eff = avg_oos / avg_is if abs(avg_is) > 1e-8 else 0.0

    return WalkForwardResult(
        strategy_name=strategy_name,
        folds=folds,
        oos_nav=oos_nav,
        oos_drawdown=oos_dd,
        oos_metrics=oos_metrics,
        avg_is_sharpe=avg_is,
        avg_oos_sharpe=avg_oos,
        efficiency_ratio=eff,
    )
