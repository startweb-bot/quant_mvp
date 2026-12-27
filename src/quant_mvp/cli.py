from __future__ import annotations

import webbrowser
from datetime import UTC, date, datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from quant_mvp.backtest.engine import CrossMarketBacktester
from quant_mvp.backtest.validation import run_parameter_plateau, run_walk_forward
from quant_mvp.config import (
    load_earnings_calendar,
    load_global_events,
    load_institutional,
    load_macro_calendar,
    load_risk_radar_2027,
    load_settings,
    load_universe,
    load_watchlist,
)
from quant_mvp.data.providers.futu_provider import FutuProvider
from quant_mvp.data.quality import run_quality_checks
from quant_mvp.data.store import (
    DuckDBStore,
    build_default_providers,
    compute_incremental_start,
    sync_earnings_calendar,
    sync_hyperscaler_capex,
    sync_institutional_holdings,
    sync_macro_series,
    sync_sec_disclosures_and_guidance,
    sync_stock_sentiment,
    sync_universe,
    sync_watchlist,
)
from quant_mvp.execution.futu_broker import FutuBroker
from quant_mvp.reporting.dashboard import build_dashboard_report
from quant_mvp.reporting.html_report import generate_backtest_report
from quant_mvp.signals.generator import generate_rebalance_signal, load_or_init_portfolio_state
from quant_mvp.signals.notifier import dispatch_markdown, dispatch_notifications
from quant_mvp.strategies import build_strategy
from quant_mvp.strategies.macro_regime import MacroPanel
from quant_mvp.watch.digest import build_market_watch_digest
from quant_mvp.watch.earnings_monitor import build_events_and_earnings_report
from quant_mvp.watch.holdings_monitor import build_holdings_monitor_report
from quant_mvp.watch.macro_monitor import build_macro_monitor_report
from quant_mvp.watch.risk_radar import build_risk_radar_2027_report
from quant_mvp.watch.sec_guidance_monitor import build_sec_and_guidance_report
from quant_mvp.watch.sentiment_monitor import build_bull_bear_report

app = typer.Typer(
    name="quant",
    help="Cross-market (US/CN/HK) medium-to-low frequency quantitative MVP CLI.",
    no_args_is_help=True,
)
futu_app = typer.Typer(
    name="futu",
    help="Futu OpenD market data sync and risk-guarded SIMULATE/REAL order execution.",
    no_args_is_help=True,
)
app.add_typer(futu_app, name="futu")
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
def watch(
    sync_data: bool = typer.Option(False, "--sync", help="Incrementally sync US/HK watchlist bars before reporting."),
    session: str = typer.Option("all", help="Market session focus: all | us | hk"),
    start: str = typer.Option("2016-01-01", help="Start date when --sync is used for initial backfill."),
    end: str | None = typer.Option(None, help="End date (YYYY-MM-DD); defaults to today."),
    full: bool = typer.Option(False, help="Force full refresh when --sync is enabled."),
    gains_only: bool = typer.Option(False, "--gains-only", help="Print only the focused US & HK single-day gain detector."),
    notify: bool = typer.Option(False, help="Push daily market digest to configured webhooks/SMTP."),
    dry_run: bool = typer.Option(True, help="Preview digest without sending external notifications."),
) -> None:
    """Monitor daily US & Hong Kong indices, single-day gainers, macro barometers, sector ETFs, and leaders."""
    session_low = session.lower()
    if session_low not in {"all", "us", "hk"}:
        raise typer.BadParameter("session must be one of: all, us, hk")

    settings = load_settings()
    watchlist = load_watchlist()
    store = DuckDBStore()

    markets_filter = {"US"} if session_low == "us" else ({"HK"} if session_low == "hk" else None)
    if sync_data:
        start_dt = _parse_date(start) or date(2016, 1, 1)
        end_dt = _parse_date(end) or datetime.now(UTC).date()
        console.print(f"[bold blue]Syncing US/HK watchlist ({start_dt} → {end_dt}, session={session_low})...[/bold blue]")
        providers = build_default_providers()
        sync_res = sync_watchlist(
            store=store,
            watchlist=watchlist,
            providers=providers,
            start_date=start_dt,
            end_date=end_dt,
            markets=markets_filter,
            full_refresh=full,
        )
        ok_count = sum(1 for v in sync_res.values() if not v.startswith("ERROR"))
        err_items = [(k, v) for k, v in sync_res.items() if v.startswith("ERROR")]
        console.print(f"[green]Watchlist synced: {ok_count}/{len(sync_res)} succeeded.[/green]")
        for sym, err in err_items:
            console.print(f"  [red]{sym}: {err}[/red]")

    bars_df = store.read_watchlist_bars()
    if bars_df.empty:
        console.print("[red]No watchlist data in local store. Run `uv run quant watch --sync` first.[/red]")
        raise typer.Exit(code=1)

    digest = build_market_watch_digest(
        bars_df=bars_df,
        watchlist=watchlist,
        alert_cfg=settings.watch_alerts,
        session=session_low,  # type: ignore[arg-type]
    )
    body_md = digest.gains_markdown if gains_only else digest.markdown_summary
    console.print(Markdown(body_md))

    title = f"Quant MVP 港美股单日涨幅检测 ({session_low.upper()})" if gains_only else f"Quant MVP 港美股每日行情 ({session_low.upper()})"
    if notify:
        res = dispatch_markdown(title=title, markdown_body=body_md, dry_run=False)
        console.print(f"\n[bold]Watch Notification Dispatch:[/bold] {res}")
    elif dry_run:
        res = dispatch_markdown(title=title, markdown_body=body_md, dry_run=True)
        console.print(f"\n[dim]Dry-Run Notification Status:[/dim] {res}")


def _run_incremental_sync(
    store: DuckDBStore,
    universe,
    watchlist,
    start_dt: date,
    end_dt: date,
    markets_filter: set[str] | None = None,
    full: bool = False,
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    providers = build_default_providers()
    u_res = sync_universe(
        store=store,
        universe=universe,
        providers=providers,
        start_date=start_dt,
        end_date=end_dt,
        full_refresh=full,
    )
    w_res = sync_watchlist(
        store=store,
        watchlist=watchlist,
        providers=providers,
        start_date=start_dt,
        end_date=end_dt,
        markets=markets_filter,
        full_refresh=full,
    )
    m_res = sync_macro_series(
        store=store,
        macro_calendar=load_macro_calendar(),
        start_date=start_dt,
    )
    inst_cfg = load_institutional()
    h_res = sync_institutional_holdings(
        store=store,
        inst_cfg=inst_cfg,
        num_quarters=2,
    )
    er_cfg = load_earnings_calendar()
    e_res = sync_earnings_calendar(
        store=store,
        earnings_cfg=er_cfg,
    )
    s_res = sync_sec_disclosures_and_guidance(
        store=store,
        earnings_cfg=er_cfg,
        sec_user_agent=inst_cfg.sec_user_agent,
    )
    c_res = sync_hyperscaler_capex(
        store=store,
        radar_cfg=load_risk_radar_2027(),
    )
    s_res.update({f"CapEx:{k}": v for k, v in c_res.items()})
    sent_res = sync_stock_sentiment(
        store=store,
        inst_cfg=inst_cfg,
    )
    s_res.update({f"Sent:{k}": v for k, v in sent_res.items()})
    return u_res, w_res, m_res, h_res, e_res, s_res


@app.command()
def sentiment(
    sync_data: bool = typer.Option(False, "--sync", help="Fetch latest short interest, options Put/Call, 4M bull/bear ratings & 13F options."),
    include_13f: bool = typer.Option(False, help="Also refresh 13F filings (including short-contrarian funds) when --sync is set."),
    notify: bool = typer.Option(False, help="Push Big Shorts/Bulls & Short-Interest report to webhooks/SMTP."),
    dry_run: bool = typer.Option(True, help="Preview digest without calling external webhooks."),
) -> None:
    """Track Big Shorts/Bulls 13F option bets, stock Short Interest % of Float, and Bull/Bear ratio changes."""
    inst_cfg = load_institutional()
    store = DuckDBStore()

    if sync_data:
        if include_13f:
            console.print("[bold blue]Refreshing 13F institutional & short-contrarian filings...[/bold blue]")
            h_res = sync_institutional_holdings(store=store, inst_cfg=inst_cfg, num_quarters=2, sync_13f=True, sync_etfs=False)
            h_ok = sum(1 for v in h_res.values() if not v.startswith("ERROR"))
            console.print(f"[green]13F synced: {h_ok}/{len(h_res)}[/green]")
        console.print("[bold blue]Syncing stock short interest, options Put/Call, and 4M bull/bear rating trends...[/bold blue]")
        st_res = sync_stock_sentiment(store=store, inst_cfg=inst_cfg)
        ok_n = sum(1 for v in st_res.values() if not v.startswith("ERROR"))
        console.print(f"[green]Sentiment & Short Interest synced: {ok_n}/{len(st_res)} succeeded.[/green]")

    report = build_bull_bear_report(
        inst_cfg=inst_cfg,
        sentiment_df=store.read_stock_sentiment(),
        fund_13f_df=store.read_fund_13f(),
    )
    console.print(Markdown(report.markdown_summary))
    if notify:
        res = dispatch_markdown(title="Quant MVP 大空头多头与做空比例监测", markdown_body=report.markdown_summary, dry_run=False)
        console.print(f"\n[bold]Sentiment Notification Dispatch:[/bold] {res}")
    elif dry_run:
        res = dispatch_markdown(title="Quant MVP 大空头多头与做空比例监测", markdown_body=report.markdown_summary, dry_run=True)
        console.print(f"\n[dim]Dry-Run Notification Status:[/dim] {res}")


@app.command()
def radar(
    sync_data: bool = typer.Option(False, "--sync", help="Fetch latest FRED oil/services-CPI/breakeven & hyperscaler CapEx."),
    notify: bool = typer.Option(False, help="Push 2027 Top-3 Risk Radar report to webhooks/SMTP."),
    dry_run: bool = typer.Option(True, help="Preview digest without calling external webhooks."),
) -> None:
    """Monitor 2027 Top-3 Risks: Inflation Rebound, AI CapEx Deceleration, and Policy/Geopolitical Shocks."""
    radar_cfg = load_risk_radar_2027()
    store = DuckDBStore()

    if sync_data:
        console.print("[bold blue]Syncing FRED inflation/oil series & hyperscaler quarterly CapEx...[/bold blue]")
        m_res = sync_macro_series(store=store, macro_calendar=load_macro_calendar(), start_date=date(2016, 1, 1))
        c_res = sync_hyperscaler_capex(store=store, radar_cfg=radar_cfg)
        m_ok = sum(1 for v in m_res.values() if not v.startswith("ERROR"))
        c_ok = sum(1 for v in c_res.values() if not v.startswith("ERROR"))
        console.print(f"[green]Synced FRED: {m_ok}/{len(m_res)} | Cloud CapEx: {c_ok}/{len(c_res)}[/green]")

    report = build_risk_radar_2027_report(
        cfg=radar_cfg,
        macro_df=store.read_macro_series(),
        watch_df=store.read_watchlist_bars(),
        fx_df=store.read_all_fx(),
        capex_df=store.read_capex(),
        guidance_df=store.read_guidance(),
        filings_df=store.read_sec_filings(),
    )
    console.print(Markdown(report.markdown_summary))
    if notify:
        res = dispatch_markdown(title="Quant MVP 2027 三大核心风险雷达", markdown_body=report.markdown_summary, dry_run=False)
        console.print(f"\n[bold]Radar Notification Dispatch:[/bold] {res}")
    elif dry_run:
        res = dispatch_markdown(title="Quant MVP 2027 三大核心风险雷达", markdown_body=report.markdown_summary, dry_run=True)
        console.print(f"\n[dim]Dry-Run Notification Status:[/dim] {res}")


@app.command()
def sec(
    sync_data: bool = typer.Option(False, "--sync", help="Fetch latest SEC 10-K/10-Q/8-K/Form 4 filings and forward guidance."),
    notify: bool = typer.Option(False, help="Push SEC disclosures & guidance report to webhooks/SMTP."),
    dry_run: bool = typer.Option(True, help="Preview digest without calling external webhooks."),
) -> None:
    """Monitor SEC EDGAR 10-K/10-Q/8-K/Form 4 disclosures and forward Guidance / Demand / Gross Margin."""
    er_cfg = load_earnings_calendar()
    inst_cfg = load_institutional()
    store = DuckDBStore()

    if sync_data:
        console.print("[bold blue]Syncing SEC EDGAR filings (10-K/10-Q/8-K/Form 4) & forward guidance...[/bold blue]")
        s_res = sync_sec_disclosures_and_guidance(
            store=store,
            earnings_cfg=er_cfg,
            sec_user_agent=inst_cfg.sec_user_agent,
        )
        ok_n = sum(1 for v in s_res.values() if not v.startswith("ERROR"))
        console.print(f"[green]SEC & Guidance synced: {ok_n}/{len(s_res)} succeeded.[/green]")
        for sym, status in s_res.items():
            color = "red" if status.startswith("ERROR") else "dim"
            console.print(f"  [{color}]{sym}: {status}[/{color}]")

    report = build_sec_and_guidance_report(
        earnings_cfg=er_cfg,
        filings_df=store.read_sec_filings(),
        form4_df=store.read_sec_form4(),
        guidance_df=store.read_guidance(),
    )
    console.print(Markdown(report.markdown_summary))
    if notify:
        res = dispatch_markdown(title="Quant MVP SEC 官方披露与业绩指引", markdown_body=report.markdown_summary, dry_run=False)
        console.print(f"\n[bold]SEC Notification Dispatch:[/bold] {res}")
    elif dry_run:
        res = dispatch_markdown(title="Quant MVP SEC 官方披露与业绩指引", markdown_body=report.markdown_summary, dry_run=True)
        console.print(f"\n[dim]Dry-Run Notification Status:[/dim] {res}")


@app.command()
def earnings(
    sync_data: bool = typer.Option(False, "--sync", help="Fetch latest US & HK focus stock earnings dates and EPS estimates."),
    notify: bool = typer.Option(False, help="Push earnings & FOMC countdown/blackout digest to webhooks/SMTP."),
    dry_run: bool = typer.Option(True, help="Preview digest without calling external webhooks."),
) -> None:
    """Monitor Four Earnings Seasons, priority stock earnings countdowns, and FOMC blackout/gap windows."""
    import pandas as pd

    er_cfg = load_earnings_calendar()
    macro_cal = load_macro_calendar()
    store = DuckDBStore()

    if sync_data:
        console.print("[bold blue]Syncing US & HK priority stocks earnings calendar...[/bold blue]")
        e_res = sync_earnings_calendar(store=store, earnings_cfg=er_cfg)
        ok_n = sum(1 for v in e_res.values() if not v.startswith("ERROR"))
        console.print(f"[green]Earnings calendar synced: {ok_n}/{len(e_res)} succeeded.[/green]")
        for sym, status in e_res.items():
            if status.startswith("ERROR"):
                console.print(f"  [red]{sym}: {status}[/red]")

    bars_df = store.read_all_bars()
    watch_df = store.read_watchlist_bars()
    combined_px = (
        pd.concat([bars_df, watch_df], ignore_index=True)
        if (not bars_df.empty or not watch_df.empty)
        else pd.DataFrame()
    )
    report = build_events_and_earnings_report(
        earnings_cfg=er_cfg,
        earnings_df=store.read_earnings(),
        macro_calendar=macro_cal,
        price_df=combined_px,
        global_events_cfg=load_global_events(),
    )
    console.print(Markdown(report.markdown_summary))
    if notify:
        res = dispatch_markdown(title="Quant MVP 四大财报季与议息倒计时", markdown_body=report.markdown_summary, dry_run=False)
        console.print(f"\n[bold]Earnings Notification Dispatch:[/bold] {res}")
    elif dry_run:
        res = dispatch_markdown(title="Quant MVP 四大财报季与议息倒计时", markdown_body=report.markdown_summary, dry_run=True)
        console.print(f"\n[dim]Dry-Run Notification Status:[/dim] {res}")


@app.command()
def holdings(
    sync_data: bool = typer.Option(False, "--sync", help="Fetch latest SEC 13F filings and popular ETF holdings snapshots."),
    only_13f: bool = typer.Option(False, help="Sync only SEC 13F institutional funds when --sync is set."),
    only_etfs: bool = typer.Option(False, help="Sync only popular ETF holdings when --sync is set."),
    quarters: int = typer.Option(2, help="Number of recent 13F-HR quarters to fetch per fund."),
    notify: bool = typer.Option(False, help="Push 13F & ETF holdings change digest to webhooks/SMTP."),
    dry_run: bool = typer.Option(True, help="Preview digest without calling external webhooks."),
) -> None:
    """Track top institutional 13F fund holdings changes and popular US/HK ETF holdings."""
    import pandas as pd

    inst_cfg = load_institutional()
    store = DuckDBStore()

    if sync_data:
        do_13f = True if (not only_13f and not only_etfs) else only_13f
        do_etfs = True if (not only_13f and not only_etfs) else only_etfs
        console.print("[bold blue]Syncing SEC 13F institutional filings & popular ETF holdings...[/bold blue]")
        h_res = sync_institutional_holdings(
            store=store,
            inst_cfg=inst_cfg,
            num_quarters=quarters,
            sync_13f=do_13f,
            sync_etfs=do_etfs,
        )
        ok_n = sum(1 for v in h_res.values() if not v.startswith("ERROR"))
        console.print(f"[green]Holdings synced: {ok_n}/{len(h_res)} succeeded.[/green]")
        for key, status in h_res.items():
            color = "red" if status.startswith("ERROR") else "dim"
            console.print(f"  [{color}]{key}: {status}[/{color}]")

    bars_df = store.read_all_bars()
    watch_df = store.read_watchlist_bars()
    combined_px = pd.concat([bars_df, watch_df], ignore_index=True) if (not bars_df.empty or not watch_df.empty) else pd.DataFrame()
    report = build_holdings_monitor_report(
        inst_cfg=inst_cfg,
        fund_13f_df=store.read_fund_13f(),
        etf_holdings_df=store.read_etf_holdings(),
        price_df=combined_px,
    )
    console.print(Markdown(report.markdown_summary))
    if notify:
        res = dispatch_markdown(title="Quant MVP 机构 13F 与热门 ETF 持仓变动", markdown_body=report.markdown_summary, dry_run=False)
        console.print(f"\n[bold]Holdings Notification Dispatch:[/bold] {res}")
    elif dry_run:
        res = dispatch_markdown(title="Quant MVP 机构 13F 与热门 ETF 持仓变动", markdown_body=report.markdown_summary, dry_run=True)
        console.print(f"\n[dim]Dry-Run Notification Status:[/dim] {res}")


@app.command()
def macro(
    sync_data: bool = typer.Option(False, "--sync", help="Fetch latest official FRED economic & Fed series before reporting."),
    start: str = typer.Option("2016-01-01", help="Start date for FRED series sync."),
    notify: bool = typer.Option(False, help="Push Fed & US macro report to configured webhooks/SMTP."),
    dry_run: bool = typer.Option(True, help="Preview report without sending external notifications."),
) -> None:
    """Monitor Federal Reserve FOMC schedule, US inflation (CPI/PCE), labor/GDP, 10Y Treasury, DXY, and VIX."""
    settings = load_settings()
    calendar = load_macro_calendar()
    store = DuckDBStore()

    if sync_data:
        start_dt = _parse_date(start) or date(2016, 1, 1)
        console.print(f"[bold blue]Syncing official FRED macro series ({start_dt} → latest)...[/bold blue]")
        m_res = sync_macro_series(store=store, macro_calendar=calendar, start_date=start_dt)
        ok_n = sum(1 for v in m_res.values() if not v.startswith("ERROR"))
        console.print(f"[green]FRED macro synced: {ok_n}/{len(m_res)} succeeded.[/green]")
        for sid, status in m_res.items():
            if status.startswith("ERROR"):
                console.print(f"  [red]{sid}: {status}[/red]")

    report = build_macro_monitor_report(
        macro_df=store.read_macro_series(),
        watch_df=store.read_watchlist_bars(),
        calendar=calendar,
        alert_cfg=settings.watch_alerts,
    )
    console.print(Markdown(report.markdown_summary))
    if notify:
        res = dispatch_markdown(title="Quant MVP 美联储与宏观监测", markdown_body=report.markdown_summary, dry_run=False)
        console.print(f"\n[bold]Macro Notification Dispatch:[/bold] {res}")
    elif dry_run:
        res = dispatch_markdown(title="Quant MVP 美联储与宏观监测", markdown_body=report.markdown_summary, dry_run=True)
        console.print(f"\n[dim]Dry-Run Notification Status:[/dim] {res}")


@app.command()
def daily(
    session: str = typer.Option("all", help="Watch digest focus: all | us | hk"),
    start: str = typer.Option("2016-01-01", help="Start date if local store needs initial backfill."),
    end: str | None = typer.Option(None, help="End date (YYYY-MM-DD); defaults to today."),
    base_currency: str | None = typer.Option(None, help="Override base currency: CNY | USD"),
    notify: bool = typer.Option(False, help="Push daily market digest to configured webhooks/SMTP."),
    open_browser: bool = typer.Option(False, "--open", help="Open updated dashboard in browser after build."),
) -> None:
    """Run full daily pipeline: sync universe + US/HK watchlist, generate digest, and rebuild HTML dashboard."""
    session_low = session.lower()
    if session_low not in {"all", "us", "hk"}:
        raise typer.BadParameter("session must be one of: all, us, hk")

    universe = load_universe()
    settings = load_settings()
    watchlist = load_watchlist()
    if base_currency:
        settings.base_currency = base_currency  # type: ignore[assignment]

    store = DuckDBStore()
    start_dt = _parse_date(start) or date(2016, 1, 1)
    end_dt = _parse_date(end) or datetime.now(UTC).date()
    markets_filter = {"US"} if session_low == "us" else ({"HK"} if session_low == "hk" else None)

    console.print(f"[bold blue]Running daily update ({start_dt} → {end_dt}, session={session_low})...[/bold blue]")
    u_res, w_res, m_res, h_res, e_res, s_res = _run_incremental_sync(
        store=store,
        universe=universe,
        watchlist=watchlist,
        start_dt=start_dt,
        end_dt=end_dt,
        markets_filter=markets_filter,
    )
    u_ok = sum(1 for v in u_res.values() if not v.startswith("ERROR"))
    w_ok = sum(1 for v in w_res.values() if not v.startswith("ERROR"))
    m_ok = sum(1 for v in m_res.values() if not v.startswith("ERROR"))
    h_ok = sum(1 for v in h_res.values() if not v.startswith("ERROR"))
    e_ok = sum(1 for v in e_res.values() if not v.startswith("ERROR"))
    s_ok = sum(1 for v in s_res.values() if not v.startswith("ERROR"))
    console.print(
        f"[green]Synced universe: {u_ok}/{len(u_res)} | watchlist: {w_ok}/{len(w_res)} | "
        f"FRED: {m_ok}/{len(m_res)} | 13F/ETF: {h_ok}/{len(h_res)} | Earnings: {e_ok}/{len(e_res)} | SEC/Guidance: {s_ok}/{len(s_res)}[/green]"
    )

    watch_df = store.read_watchlist_bars()
    if not watch_df.empty:
        digest = build_market_watch_digest(
            bars_df=watch_df,
            watchlist=watchlist,
            alert_cfg=settings.watch_alerts,
            session=session_low,  # type: ignore[arg-type]
        )
        console.print(Markdown(digest.markdown_summary))
        if notify:
            title = f"Quant MVP 港美股每日行情 ({session_low.upper()})"
            res = dispatch_markdown(title=title, markdown_body=digest.markdown_summary, dry_run=False)
            console.print(f"\n[bold]Daily Notification Dispatch:[/bold] {res}")

    index_path = build_dashboard_report(
        store=store,
        settings=settings,
        universe=universe,
        watchlist=watchlist,
        start_date=start_dt,
        end_date=end_dt,
        include_macro=True,
    )
    console.print(f"\n[bold green]Dashboard updated:[/bold green] {index_path}")
    if open_browser:
        webbrowser.open(index_path.resolve().as_uri())


@app.command()
def dashboard(
    start: str = typer.Option("2016-01-01", help="Backtest start date (YYYY-MM-DD)."),
    end: str | None = typer.Option(None, help="Backtest end date (YYYY-MM-DD)."),
    base_currency: str | None = typer.Option(None, help="Override base currency: CNY | USD"),
    macro: bool = typer.Option(True, "--macro/--no-macro", help="Include MacroRegimeOverlay A/B rows."),
    sync_data: bool = typer.Option(True, "--sync/--no-sync", help="Incrementally sync latest market data before building."),
    open_browser: bool = typer.Option(False, "--open", help="Open generated dashboard in default browser."),
    serve: bool = typer.Option(False, "--serve", help="Start a local HTTP server for reports/dashboard/."),
    port: int = typer.Option(8765, help="Port used with --serve."),
) -> None:
    """Build the unified interactive HTML report portal (auto-syncs latest daily data by default)."""
    universe = load_universe()
    settings = load_settings()
    watchlist = load_watchlist()
    if base_currency:
        settings.base_currency = base_currency  # type: ignore[assignment]

    store = DuckDBStore()
    start_dt = _parse_date(start) or date(2016, 1, 1)
    end_dt = _parse_date(end)

    if sync_data:
        sync_end = end_dt or datetime.now(UTC).date()
        console.print(f"[bold blue]Incrementally syncing latest market & watchlist data (→ {sync_end})...[/bold blue]")
        try:
            u_res, w_res, m_res, h_res, e_res, s_res = _run_incremental_sync(
                store=store,
                universe=universe,
                watchlist=watchlist,
                start_dt=start_dt,
                end_dt=sync_end,
            )
            u_ok = sum(1 for v in u_res.values() if not v.startswith("ERROR"))
            w_ok = sum(1 for v in w_res.values() if not v.startswith("ERROR"))
            m_ok = sum(1 for v in m_res.values() if not v.startswith("ERROR"))
            h_ok = sum(1 for v in h_res.values() if not v.startswith("ERROR"))
            e_ok = sum(1 for v in e_res.values() if not v.startswith("ERROR"))
            s_ok = sum(1 for v in s_res.values() if not v.startswith("ERROR"))
            console.print(
                f"[green]Sync done: universe {u_ok}/{len(u_res)}, watchlist {w_ok}/{len(w_res)}, "
                f"FRED {m_ok}/{len(m_res)}, 13F/ETF {h_ok}/{len(h_res)}, Earnings {e_ok}/{len(e_res)}, SEC/Guidance {s_ok}/{len(s_res)}[/green]"
            )
        except Exception as exc:  # noqa: BLE001
            console.print(f"[yellow]Incremental sync skipped ({exc}); building dashboard from cached DuckDB data.[/yellow]")

    console.print("[bold blue]Building unified interactive HTML report portal...[/bold blue]")
    index_path = build_dashboard_report(
        store=store,
        settings=settings,
        universe=universe,
        watchlist=watchlist,
        start_date=start_dt,
        end_date=end_dt,
        include_macro=macro,
    )
    console.print(f"[green]Dashboard ready:[/green] {index_path}")

    if serve:
        reports_root = index_path.parent.parent
        url = f"http://127.0.0.1:{port}/dashboard/"
        handler = partial(SimpleHTTPRequestHandler, directory=str(reports_root))
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
        console.print(f"[bold green]Serving report portal at {url}[/bold green] (Ctrl+C to stop)")
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            console.print("\n[dim]Server stopped.[/dim]")
        finally:
            server.server_close()
    elif open_browser:
        webbrowser.open(index_path.resolve().as_uri())


@app.command()
def backtest(
    strategy: str = typer.Option("dual_momentum", help="Strategy name: dual_momentum | trend_risk_parity"),
    start: str = typer.Option("2016-01-01", help="Backtest start date (YYYY-MM-DD)."),
    end: str | None = typer.Option(None, help="Backtest end date (YYYY-MM-DD)."),
    freq: str | None = typer.Option(None, help="Rebalance frequency override: D | W-FRI | ME"),
    base_currency: str | None = typer.Option(None, help="Override base currency: CNY | USD"),
    macro: bool = typer.Option(False, help="Enable causal MacroRegimeOverlay (VIX / HYG-IEF / TNX)."),
) -> None:
    """Run a single strategy backtest alongside Equal-Weight & 60/40 benchmarks and generate report."""
    universe = load_universe()
    settings = load_settings()
    if base_currency:
        settings.base_currency = base_currency  # type: ignore[assignment]
    if macro:
        settings.macro_regime.enabled = True

    store = DuckDBStore()
    panel = store.load_panel(universe=universe, base_currency=settings.base_currency)
    macro_panel = MacroPanel.from_bars(store.read_watchlist_bars()) if settings.macro_regime.enabled else None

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
        macro_panel=macro_panel,
        strategy_name_override=f"{strategy}+macro" if settings.macro_regime.enabled else strategy,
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
    macro: bool = typer.Option(False, help="Include MacroRegimeOverlay A/B rows (requires `quant watch --sync`)."),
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
        bt.run(panel, build_strategy("trend_risk_parity", settings), start_date=start_dt, end_date=end_dt),
        bt.run(panel, build_strategy("dual_momentum", settings), start_date=start_dt, end_date=end_dt),
    ]

    if macro:
        macro_panel = MacroPanel.from_bars(store.read_watchlist_bars())
        if macro_panel.close.empty:
            console.print("[yellow]Warning: --macro requested but watchlist macro data is empty. Run `quant watch --sync` first.[/yellow]")
        else:
            macro_settings = settings.model_copy(deep=True)
            macro_settings.macro_regime.enabled = True
            bt_macro = CrossMarketBacktester(settings=macro_settings, universe=universe, apply_risk_overlay=True)
            results.insert(
                0,
                bt_macro.run(
                    panel,
                    build_strategy("trend_risk_parity", macro_settings),
                    start_date=start_dt,
                    end_date=end_dt,
                    macro_panel=macro_panel,
                    strategy_name_override="trend_risk_parity+macro",
                ),
            )
            results.insert(
                2,
                bt_macro.run(
                    panel,
                    build_strategy("dual_momentum", macro_settings),
                    start_date=start_dt,
                    end_date=end_dt,
                    macro_panel=macro_panel,
                    strategy_name_override="dual_momentum+macro",
                ),
            )

    results.extend(
        [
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
    )
    _print_results_table(results)
    html_path, md_path = generate_backtest_report(
        results=results,
        universe_by_symbol=universe.by_symbol(),
        report_name="compare_macro" if macro else "compare_all",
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
    macro: bool = typer.Option(False, help="Enable causal MacroRegimeOverlay (VIX / HYG-IEF / TNX)."),
) -> None:
    """Generate latest daily/weekly rebalance signal and optionally push notifications."""
    universe = load_universe()
    settings = load_settings()
    if macro:
        settings.macro_regime.enabled = True
    store = DuckDBStore()
    panel = store.load_panel(universe=universe, base_currency=settings.base_currency)
    macro_panel = MacroPanel.from_bars(store.read_watchlist_bars()) if settings.macro_regime.enabled else None
    state = load_or_init_portfolio_state(settings, state_path=state_file)

    payload, _ = generate_rebalance_signal(
        panel=panel,
        settings=settings,
        universe=universe,
        strategy_name=strategy,
        state=state,
        macro_panel=macro_panel,
    )
    console.print(Markdown(payload.markdown_summary))

    if notify:
        dispatch_res = dispatch_notifications(payload, dry_run=False)
        console.print(f"\n[bold]Notification Dispatch:[/bold] {dispatch_res}")
    elif dry_run:
        dispatch_res = dispatch_notifications(payload, dry_run=True)
        console.print(f"\n[dim]Dry-Run Notification Status:[/dim] {dispatch_res}")


def _parse_markets(markets_csv: str | None, fallback: list[str]) -> list[str]:
    if not markets_csv:
        return list(fallback)
    return [m.strip().upper() for m in markets_csv.split(",") if m.strip()]


def _latest_fx_map(store: DuckDBStore, universe, base_currency: str) -> dict[str, float]:
    panel = store.load_panel(universe=universe, base_currency=base_currency)
    latest = panel.fx_to_base.iloc[-1]
    return {str(col): float(latest[col]) for col in latest.index}


@futu_app.command("status")
def futu_status(
    env: str = typer.Option("SIMULATE", help="Futu trade environment: SIMULATE | REAL"),
    markets: str | None = typer.Option(None, help="Comma-separated markets (default from settings: US,HK)."),
) -> None:
    """Check Futu OpenD connectivity, K-line quota, account balances, and open positions."""
    universe = load_universe()
    settings = load_settings()
    env_upper = env.upper()
    if env_upper not in {"SIMULATE", "REAL"}:
        raise typer.BadParameter("env must be SIMULATE or REAL")

    broker = FutuBroker(settings=settings, universe=universe, env=env_upper)  # type: ignore[arg-type]
    quota = broker.quote_provider.get_history_quota(get_detail=False)
    console.print(f"[bold blue]Futu OpenD ({broker.host}:{broker.port}) — Env: {env_upper}[/bold blue]")
    console.print(f"History K-line Quota: {quota}")

    mkt_list = _parse_markets(markets, settings.execution_guards.allowed_markets)
    accounts, positions = broker.fetch_accounts_and_positions(markets=mkt_list)

    acc_tbl = Table(title=f"Futu Accounts ({env_upper})")
    for col in ["Market", "Currency", "Total Assets", "Cash", "Market Val", "Buying Power"]:
        acc_tbl.add_column(col, justify="right" if col not in {"Market", "Currency"} else "left")
    for a in accounts:
        acc_tbl.add_row(
            a.market,
            a.currency,
            f"{a.total_assets:,.2f}",
            f"{a.cash:,.2f}",
            f"{a.market_val:,.2f}",
            f"{a.buying_power:,.2f}",
        )
    console.print(acc_tbl)

    if positions:
        pos_tbl = Table(title=f"Futu Open Positions ({env_upper})")
        for col in ["Symbol", "Futu Code", "Market", "Qty", "Can Sell", "Cost", "Market Val", "Unrealized PnL"]:
            pos_tbl.add_column(col, justify="right" if col not in {"Symbol", "Futu Code", "Market"} else "left")
        for p in positions:
            pos_tbl.add_row(
                p.symbol,
                p.futu_code,
                p.market,
                f"{p.qty:,.0f}",
                f"{p.can_sell_qty:,.0f}",
                f"{p.cost_price:,.3f}",
                f"{p.market_val_local:,.2f}",
                f"{p.unrealized_pnl:+,.2f}",
            )
        console.print(pos_tbl)
    else:
        console.print("[dim]No open positions found.[/dim]")


@futu_app.command("sync-state")
def futu_sync_state(
    env: str = typer.Option("SIMULATE", help="Futu trade environment: SIMULATE | REAL"),
    markets: str | None = typer.Option(None, help="Comma-separated markets (default: US,HK)."),
    state_file: Path | None = typer.Option(None, help="Override path to portfolio_state.json."),
) -> None:
    """Sync live Futu account equity and positions into local portfolio_state.json."""
    universe = load_universe()
    settings = load_settings()
    store = DuckDBStore()
    fx_map = _latest_fx_map(store, universe, settings.base_currency)

    env_upper = env.upper()
    if env_upper not in {"SIMULATE", "REAL"}:
        raise typer.BadParameter("env must be SIMULATE or REAL")

    broker = FutuBroker(settings=settings, universe=universe, env=env_upper)  # type: ignore[arg-type]
    mkt_list = _parse_markets(markets, settings.execution_guards.allowed_markets)
    state, _, positions = broker.sync_portfolio_state(
        fx_to_base=fx_map,
        markets=mkt_list,
        state_path=state_file,
    )
    console.print(
        f"[green]Synced Futu ({env_upper}) state:[/green] "
        f"Total Equity={state.total_equity:,.2f} {state.base_currency}, "
        f"Positions={len(positions)}"
    )
    for sym, w in state.weights.items():
        console.print(f"  {sym}: {w * 100:.2f}%")


@futu_app.command("sync-bars")
def futu_sync_bars(
    markets: str = typer.Option("US,HK", help="Comma-separated markets to fetch via Futu OpenD."),
    start: str = typer.Option("2016-01-01", help="Start date (YYYY-MM-DD)."),
    end: str | None = typer.Option(None, help="End date (YYYY-MM-DD); defaults to today."),
    full: bool = typer.Option(False, help="Force full re-download instead of incremental sync."),
) -> None:
    """Fetch historical daily bars (raw + HFQ) via Futu OpenD into local DuckDB/Parquet store."""
    universe = load_universe()
    settings = load_settings()
    store = DuckDBStore()
    provider = FutuProvider(host=settings.futu.host, port=settings.futu.port)

    start_dt = _parse_date(start) or date(2016, 1, 1)
    end_dt = _parse_date(end) or datetime.now(UTC).date()
    mkt_set = set(_parse_markets(markets, ["US", "HK"]))

    tbl = Table(title=f"Futu Bar Sync ({start_dt} → {end_dt})")
    tbl.add_column("Symbol", style="cyan")
    tbl.add_column("Market")
    tbl.add_column("Result")

    for inst in universe.instruments:
        if inst.market not in mkt_set:
            continue
        latest = None if full else store.latest_bar_date(inst.market, inst.symbol)
        fetch_start = compute_incremental_start(latest, start_dt)
        if fetch_start > end_dt:
            tbl.add_row(inst.symbol, inst.market, "[green]up-to-date[/green]")
            continue
        try:
            df = provider.fetch_bars(inst, fetch_start, end_dt)
            total = store.upsert_bars(inst.market, inst.symbol, df)
            tbl.add_row(inst.symbol, inst.market, f"[green]ok ({len(df)} fetched, {total} total)[/green]")
        except Exception as exc:  # noqa: BLE001
            tbl.add_row(inst.symbol, inst.market, f"[red]ERROR: {exc}[/red]")

    store.refresh_views()
    console.print(tbl)


@futu_app.command("trade")
def futu_trade(
    strategy: str = typer.Option("trend_risk_parity", help="Strategy to run."),
    env: str = typer.Option("SIMULATE", help="Futu trade environment: SIMULATE | REAL"),
    execute: bool = typer.Option(False, help="Actually submit orders to OpenD (default is dry-run preview)."),
    allow_real: bool = typer.Option(False, help="Explicit unlock flag required alongside --env REAL --execute."),
    yes: bool = typer.Option(False, help="Skip interactive confirmation in SIMULATE mode (never skipped in REAL)."),
    markets: str | None = typer.Option(None, help="Comma-separated markets (default from settings: US,HK)."),
) -> None:
    """Generate strategy rebalance orders from live Futu state, run risk guards, and optionally execute."""
    universe = load_universe()
    settings = load_settings()
    env_upper = env.upper()
    if env_upper not in {"SIMULATE", "REAL"}:
        raise typer.BadParameter("env must be SIMULATE or REAL")

    store = DuckDBStore()
    panel = store.load_panel(universe=universe, base_currency=settings.base_currency)
    fx_map = {str(col): float(panel.fx_to_base.iloc[-1][col]) for col in panel.fx_to_base.columns}

    broker = FutuBroker(settings=settings, universe=universe, env=env_upper)  # type: ignore[arg-type]
    mkt_list = _parse_markets(markets, settings.execution_guards.allowed_markets)
    state, _, positions = broker.sync_portfolio_state(fx_to_base=fx_map, markets=mkt_list)

    sig_payload, quality = generate_rebalance_signal(
        panel=panel,
        settings=settings,
        universe=universe,
        strategy_name=strategy,
        state=state,
    )
    if not quality.passed:
        console.print("[red]ABORTED: Data quality gate failed.[/red]")
        for err in quality.errors:
            console.print(f"  - {err}")
        raise typer.Exit(code=1)

    orders = broker.plan_orders(signal=sig_payload, positions=positions, fx_to_base=fx_map)
    if not orders:
        console.print("[green]Portfolio is already within deadband — no orders needed.[/green]")
        return

    ord_tbl = Table(title=f"Futu Planned Orders ({env_upper} | {'EXECUTE' if execute else 'DRY-RUN'})")
    for col in ["Side", "Symbol", "Futu Code", "Mkt", "Qty", "Lot", "Ref Px", "Limit Px", "Est Base", "Status", "Note"]:
        ord_tbl.add_column(col, justify="right" if col in {"Qty", "Lot", "Ref Px", "Limit Px", "Est Base"} else "left")
    for o in orders:
        st_color = "green" if o.status == "READY" else "yellow"
        ord_tbl.add_row(
            f"[{'red' if o.side == 'SELL' else 'cyan'}]{o.side}[/{'red' if o.side == 'SELL' else 'cyan'}]",
            o.symbol,
            o.futu_code,
            o.market,
            str(o.qty),
            str(o.lot_size),
            f"{o.ref_price_local:.3f}",
            f"{o.limit_price_local:.3f}",
            f"{o.est_notional_base:,.0f}",
            f"[{st_color}]{o.status}[/{st_color}]",
            o.reason,
        )
    console.print(ord_tbl)

    ready_count = sum(1 for o in orders if o.status == "READY")
    if execute and ready_count > 0:
        if env_upper == "REAL":
            token = typer.prompt("REAL LIVE ORDER CONFIRMATION — type 'CONFIRM REAL' to submit")
            if token.strip() != "CONFIRM REAL":
                console.print("[yellow]Cancelled by user.[/yellow]")
                raise typer.Exit(code=0)
        elif not yes:
            token = typer.prompt("SIMULATE ORDER CONFIRMATION — type 'CONFIRM' to submit")
            if token.strip() != "CONFIRM":
                console.print("[yellow]Cancelled by user.[/yellow]")
                raise typer.Exit(code=0)

    report = broker.execute_orders(
        strategy_name=strategy,
        orders=orders,
        total_equity_base=state.total_equity,
        dry_run=not execute,
        allow_real=allow_real,
    )
    if not report.guard_passed:
        console.print("[bold red]BLOCKED BY EXECUTION RISK GUARD:[/bold red]")
        for v in report.guard_violations:
            console.print(f"  [red]- {v}[/red]")
        raise typer.Exit(code=2)

    console.print(
        f"\n[bold green]Execution Report ({report.run_id}):[/bold green] "
        f"submitted={len(report.submitted_orders)}, errors={len(report.errors)}"
    )
    for sub in report.submitted_orders:
        console.print(
            f"  {sub.status:9s} | {sub.side:4s} {sub.qty:>6d} {sub.futu_code:10s} @ {sub.limit_price_local:.3f} "
            f"(order_id={sub.order_id or 'N/A'}) {sub.message}"
        )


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
