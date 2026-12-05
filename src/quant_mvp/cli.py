from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from quant_mvp.backtest.engine import CrossMarketBacktester
from quant_mvp.backtest.validation import run_parameter_plateau, run_walk_forward
from quant_mvp.config import load_settings, load_universe
from quant_mvp.data.quality import run_quality_checks
from quant_mvp.data.store import DuckDBStore, build_default_providers, sync_universe
from quant_mvp.reporting.html_report import generate_backtest_report
from quant_mvp.signals.generator import generate_rebalance_signal, load_or_init_portfolio_state
from quant_mvp.signals.notifier import dispatch_notifications
from quant_mvp.strategies import build_strategy

app = typer.Typer(
    name="quant",
    help="Cross-market (US/CN/HK) medium-to-low frequency quantitative MVP CLI.",
    no_args_is_help=True,
)
console = Console()


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value)


@app.command()
def sync(
    start: str = typer.Option("2016-01-01", help="Start date (YYYY-MM-DD) for initial sync."),
    end: str | None = typer.Option(None, help="End date (YYYY-MM-DD); defaults to today."),
    full: bool = typer.Option(False, help="Force full re-download instead of incremental sync."),
) -> None:
    """Incrementally fetch cross-market ETF and FX history into local Parquet + DuckDB store."""
    universe = load_universe()
    settings = load_settings()
    store = DuckDBStore()
    providers = build_default_providers()

    start_dt = _parse_date(start) or date(2016, 1, 1)
    end_dt = _parse_date(end) or datetime.now(UTC).date()

    console.print(f"[bold blue]Syncing universe ({start_dt} → {end_dt})...[/bold blue]")
    results = sync_universe(
        store=store,
        universe=universe,
        providers=providers,
        start_date=start_dt,
        end_date=end_dt,
        full_refresh=full,
    )

    tbl = Table(title="Sync Summary")
    tbl.add_column("Symbol", style="cyan")
    tbl.add_column("Result")
    for sym, status in results.items():
        style = "red" if status.startswith("ERROR") else "green"
        tbl.add_row(sym, f"[{style}]{status}[/{style}]")
    console.print(tbl)

    panel = store.load_panel(universe=universe, base_currency=settings.base_currency)
    q = run_quality_checks(panel, universe, settings.data_quality, reference_date=end_dt)
    console.print(
        f"[bold]Data Quality Gate:[/bold] "
        f"{'[green]PASSED[/green]' if q.passed else '[red]FAILED[/red]'} "
        f"(errors={len(q.errors)}, warnings={len(q.warnings)})"
    )
    for err in q.errors:
        console.print(f"  [red]ERROR:[/red] {err}")
    for warn in q.warnings[:10]:
        console.print(f"  [yellow]WARN:[/yellow] {warn}")


@app.command()
def backtest(
    strategy: str = typer.Option("dual_momentum", help="Strategy name: dual_momentum | trend_risk_parity"),
    start: str = typer.Option("2016-01-01", help="Backtest start date (YYYY-MM-DD)."),
    end: str | None = typer.Option(None, help="Backtest end date (YYYY-MM-DD)."),
    freq: str | None = typer.Option(None, help="Rebalance frequency override: D | W-FRI | ME"),
    base_currency: str | None = typer.Option(None, help="Override base currency: CNY | USD"),
) -> None:
    """Run a single strategy backtest alongside Equal-Weight & 60/40 benchmarks and generate report."""
    universe = load_universe()
    settings = load_settings()
    if base_currency:
        settings.base_currency = base_currency  # type: ignore[assignment]

    store = DuckDBStore()
    panel = store.load_panel(universe=universe, base_currency=settings.base_currency)

    start_dt = _parse_date(start)
    end_dt = _parse_date(end)

    bt = CrossMarketBacktester(settings=settings, universe=universe, apply_risk_overlay=True)
    bt_bench = CrossMarketBacktester(settings=settings, universe=universe, apply_risk_overlay=False)

    strat_res = bt.run(
        panel,
        build_strategy(strategy, settings),
        start_date=start_dt,
        end_date=end_dt,
        rebalance_frequency=freq,
    )
    ew_res = bt_bench.run(
        panel,
        build_strategy("benchmark_equal_weight", settings),
        start_date=start_dt,
        end_date=end_dt,
        rebalance_frequency="ME",
    )
    b6040_res = bt_bench.run(
        panel,
        build_strategy("benchmark_60_40", settings),
        start_date=start_dt,
        end_date=end_dt,
        rebalance_frequency="ME",
    )

    all_res = [strat_res, ew_res, b6040_res]
    _print_results_table(all_res)
    html_path, md_path = generate_backtest_report(
        results=all_res,
        universe_by_symbol=universe.by_symbol(),
        report_name=f"backtest_{strategy}",
    )
    console.print(f"\n[green]HTML Report:[/green] {html_path}")
    console.print(f"[green]Markdown Summary:[/green] {md_path}")


@app.command()
def compare(
    start: str = typer.Option("2016-01-01", help="Comparison start date (YYYY-MM-DD)."),
    end: str | None = typer.Option(None, help="Comparison end date (YYYY-MM-DD)."),
    base_currency: str | None = typer.Option(None, help="Override base currency: CNY | USD"),
) -> None:
    """Compare all built-in strategies and benchmarks side by side."""
    universe = load_universe()
    settings = load_settings()
    if base_currency:
        settings.base_currency = base_currency  # type: ignore[assignment]

    store = DuckDBStore()
    panel = store.load_panel(universe=universe, base_currency=settings.base_currency)

    start_dt = _parse_date(start)
    end_dt = _parse_date(end)

    bt = CrossMarketBacktester(settings=settings, universe=universe, apply_risk_overlay=True)
    bt_bench = CrossMarketBacktester(settings=settings, universe=universe, apply_risk_overlay=False)

    results = [
        bt.run(panel, build_strategy("dual_momentum", settings), start_date=start_dt, end_date=end_dt),
        bt.run(panel, build_strategy("trend_risk_parity", settings), start_date=start_dt, end_date=end_dt),
        bt_bench.run(
            panel,
            build_strategy("benchmark_60_40", settings),
            start_date=start_dt,
            end_date=end_dt,
            rebalance_frequency="ME",
        ),
        bt_bench.run(
            panel,
            build_strategy("benchmark_equal_weight", settings),
            start_date=start_dt,
            end_date=end_dt,
            rebalance_frequency="ME",
        ),
    ]
    _print_results_table(results)
    html_path, md_path = generate_backtest_report(
        results=results,
        universe_by_symbol=universe.by_symbol(),
        report_name="compare_all",
    )
    console.print(f"\n[green]HTML Report:[/green] {html_path}")
    console.print(f"[green]Markdown Summary:[/green] {md_path}")


@app.command()
def validate(
    strategy: str = typer.Option("dual_momentum", help="Strategy to validate: dual_momentum | trend_risk_parity"),
    start: str = typer.Option("2016-01-01", help="Validation start date (YYYY-MM-DD)."),
    end: str | None = typer.Option(None, help="Validation end date (YYYY-MM-DD)."),
) -> None:
    """Run parameter plateau sensitivity scan and rolling Walk-Forward OOS validation."""
    universe = load_universe()
    settings = load_settings()
    store = DuckDBStore()
    panel = store.load_panel(universe=universe, base_currency=settings.base_currency)

    start_dt = _parse_date(start)
    end_dt = _parse_date(end)

    console.print(f"[bold blue]Running parameter plateau scan for {strategy}...[/bold blue]")
    plateau = run_parameter_plateau(
        panel=panel,
        settings=settings,
        universe=universe,
        strategy_name=strategy,
        start_date=start_dt,
        end_date=end_dt,
    )

    console.print(f"[bold blue]Running Walk-Forward OOS validation for {strategy}...[/bold blue]")
    wf = run_walk_forward(
        panel=panel,
        settings=settings,
        universe=universe,
        strategy_name=strategy,
        start_date=start_dt,
        end_date=end_dt,
    )

    bt = CrossMarketBacktester(settings=settings, universe=universe, apply_risk_overlay=True)
    base_res = bt.run(panel, build_strategy(strategy, settings), start_date=start_dt, end_date=end_dt)

    wf_tbl = Table(title=f"Walk-Forward OOS Folds ({strategy})")
    for col in ["Fold", "Train", "Test (OOS)", "Best Params", "IS Sharpe", "OOS Sharpe", "OOS CAGR", "OOS MaxDD"]:
        wf_tbl.add_column(col)
    for f in wf.folds:
        wf_tbl.add_row(
            str(f.fold_id),
            f"{f.train_start} → {f.train_end}",
            f"{f.test_start} → {f.test_end}",
            str(f.best_params),
            f"{f.is_sharpe:.2f}",
            f"{f.oos_sharpe:.2f}",
            f"{f.oos_cagr * 100:.2f}%",
            f"{f.oos_max_dd * 100:.2f}%",
        )
    console.print(wf_tbl)
    console.print(
        f"[bold]Stitched OOS:[/bold] CAGR={wf.oos_metrics.cagr * 100:.2f}%, "
        f"Sharpe={wf.oos_metrics.sharpe:.2f}, MaxDD={wf.oos_metrics.max_drawdown * 100:.2f}%, "
        f"OOS/IS Efficiency={wf.efficiency_ratio:.2f}"
    )

    html_path, md_path = generate_backtest_report(
        results=[base_res],
        universe_by_symbol=universe.by_symbol(),
        report_name=f"validate_{strategy}",
        plateau=plateau,
        walk_forward=wf,
    )
    console.print(f"\n[green]Validation HTML Report:[/green] {html_path}")
    console.print(f"[green]Validation Markdown Summary:[/green] {md_path}")


@app.command()
def signal(
    strategy: str = typer.Option("dual_momentum", help="Strategy for signal generation."),
    notify: bool = typer.Option(False, help="Dispatch signal to configured webhooks/SMTP."),
    dry_run: bool = typer.Option(True, help="Preview signal without calling external webhooks."),
    state_file: Path | None = typer.Option(None, help="Path to portfolio_state.json."),
) -> None:
    """Generate latest daily/weekly rebalance signal and optionally push notifications."""
    universe = load_universe()
    settings = load_settings()
    store = DuckDBStore()
    panel = store.load_panel(universe=universe, base_currency=settings.base_currency)
    state = load_or_init_portfolio_state(settings, state_path=state_file)

    payload, _ = generate_rebalance_signal(
        panel=panel,
        settings=settings,
        universe=universe,
        strategy_name=strategy,
        state=state,
    )
    console.print(Markdown(payload.markdown_summary))

    if notify:
        dispatch_res = dispatch_notifications(payload, dry_run=False)
        console.print(f"\n[bold]Notification Dispatch:[/bold] {dispatch_res}")
    elif dry_run:
        dispatch_res = dispatch_notifications(payload, dry_run=True)
        console.print(f"\n[dim]Dry-Run Notification Status:[/dim] {dispatch_res}")


def _print_results_table(results: list[object]) -> None:
    tbl = Table(title="Backtest Comparison")
    for col in ["Strategy", "CAGR", "Total Ret", "Ann Vol", "Sharpe", "Max DD", "Calmar", "Turnover", "Cost Drag"]:
        tbl.add_column(col, justify="right" if col != "Strategy" else "left")
    for res in results:
        m = res.metrics  # type: ignore[attr-defined]
        tbl.add_row(
            res.strategy_name,  # type: ignore[attr-defined]
            f"{m.cagr * 100:.2f}%",
            f"{m.total_return * 100:.2f}%",
            f"{m.annual_volatility * 100:.2f}%",
            f"{m.sharpe:.2f}",
            f"{m.max_drawdown * 100:.2f}%",
            f"{m.calmar:.2f}",
            f"{m.annual_turnover * 100:.1f}%",
            f"{m.total_cost_drag * 100:.2f}%",
        )
    console.print(tbl)


if __name__ == "__main__":
    app()
