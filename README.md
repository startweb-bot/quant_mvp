# Quant MVP — Cross-Market Medium/Low-Frequency Quant System

Live Daily Web Dashboard (auto-updated twice daily via GitHub Actions):
**https://startweb-bot.github.io/quant_mvp/**

A clean, strictly causal cross-market (US / CN / HK) quantitative research, backtesting, Walk-Forward validation, and signal generation toolkit built for macOS and cloud automation.

## Quick Start

```bash
# 1. Install dependencies (Python 3.12 managed by uv)
uv sync

# 2. Sync historical cross-market ETF + FX data into local DuckDB/Parquet store
uv run quant sync --start 2016-01-01

# 3. Compare all strategies vs benchmarks and generate interactive HTML report
uv run quant compare --start 2016-01-01

# 4. Run anti-overfitting validation (Parameter Plateau + Walk-Forward OOS)
uv run quant validate --strategy dual_momentum --start 2016-01-01

# 5. Generate latest rebalance signal (dry-run preview)
uv run quant signal --strategy trend_risk_parity --dry-run

# 6. Sync & view daily US/HK market digest (indices, VIX/TNX/HYG macro, sector ETFs, megacap leaders)
uv run quant watch --sync --session all --dry-run

# 6b. Sync & view Fed FOMC, US inflation (CPI/PCE), labor/GDP (NFP/UNRATE/Claims), 10Y/2Y yields, DXY, and VIX term structure
uv run quant macro --sync --dry-run

# 6c. Sync & view top 13F institutional fund holdings changes (SEC EDGAR) & popular US/HK ETF holdings diffs
uv run quant holdings --sync --dry-run

# 6d. Sync & view Four Earnings Seasons, priority US/HK stock earnings countdowns, and FOMC blackout/gap windows
uv run quant earnings --sync --dry-run

# 6e. Sync & view SEC EDGAR 10-K/10-Q/8-K/Form 4 disclosures and forward Guidance / Demand / Gross Margin
uv run quant sec --sync --dry-run

# 6f. Sync & view 2027 Top-3 Risk Radar (Inflation Rebound, AI CapEx Deceleration, Policy & Geopolitical Shocks)
uv run quant radar --sync --dry-run

# 6g. Sync & view Big Shorts/Bulls 13F option bets, Stock Short Interest % of Float, and Bull/Bear ratio changes
uv run quant sentiment --sync --include-13f --dry-run

# 7. Compare strategies with vs without causal MacroRegimeOverlay (VIX / HYG-IEF / TNX)
uv run quant compare --start 2016-01-01 --macro

# 8. One-command daily pipeline (sync all universe + US/HK watchlist + daily digest + rebuild HTML dashboard)
uv run quant daily --open

# 9. Build & open the unified interactive HTML Report Portal (auto-syncs latest daily data by default; pass --no-sync for offline)
uv run quant dashboard --open
# Or serve locally over HTTP:
uv run quant dashboard --serve --port 8765 --open
```

## Daily Scheduled Market Watch (macOS `launchd`)

Two daily schedules (08:30 overnight US + macro + HK digest, and 16:30 HK close digest) plus the weekly signal job can be installed with one command:

```bash
chmod +x scripts/install_launchd.sh
./scripts/install_launchd.sh install   # or uninstall / status
```

## Key Engineering Guarantees

- **Zero Cross-Timezone Look-Ahead Bias**: Every OHLCV and FX bar carries an exact `close_utc` timestamp (`America/New_York`, `Asia/Hong_Kong`, `Asia/Shanghai`). `MarketPanel.slice_as_of(as_of_utc)` masks out any bar closed after the decision timestamp, and trades execute strictly at each exchange's next tradable open (`T+1 Open`).
- **Dual-Price / No Forward-Adjustment Leakage**: Stores raw OHLC alongside back-adjusted prices (`adj_close`, `adj_factor`) in Parquet + DuckDB.
- **Multi-Currency Base Accounting**: Translates USD/HKD/CNY holdings into a unified base currency (`CNY` or `USD`) and tracks market attribution plus FX contribution.
- **Anti-Overfitting First**: Built-in 2D parameter plateau sensitivity scan and rolling In-Sample / Out-of-Sample Walk-Forward engine.

## Notifications & Automation

1. Copy `.env.example` to `.env` and set `FEISHU_WEBHOOK_URL`, `WECOM_WEBHOOK_URL`, `TELEGRAM_BOT_TOKEN`, or `SMTP_*`.
2. Update your real holdings in `data/state/portfolio_state.json`.
3. Run `uv run quant signal --strategy trend_risk_parity --notify`, or install `scripts/com.quantmvp.signal.plist.template` as a macOS `launchd` job.

## Futu OpenD Integration (Paper & Live Trading)

Install the optional Futu SDK extra and keep `FutuOpenD` running locally (`127.0.0.1:11111`):

```bash
# Install optional futu-api dependency
uv sync --extra futu

# Check OpenD connectivity, K-line quota, and SIMULATE balances/positions
uv run quant futu status --env SIMULATE

# Sync live Futu positions into data/state/portfolio_state.json
uv run quant futu sync-state --env SIMULATE

# Fetch historical bars (raw + HFQ) via Futu into local DuckDB/Parquet
uv run quant futu sync-bars --markets US,HK --start 2016-01-01

# Preview risk-checked rebalance orders (dry-run by default)
uv run quant futu trade --strategy trend_risk_parity --env SIMULATE

# Submit to Futu paper trading (prompts for 'CONFIRM')
uv run quant futu trade --strategy trend_risk_parity --env SIMULATE --execute

# Submit to REAL live account (requires FUTU_TRADE_PASSWORD in .env, --allow-real, and typing 'CONFIRM REAL')
uv run quant futu trade --strategy trend_risk_parity --env REAL --execute --allow-real
```
