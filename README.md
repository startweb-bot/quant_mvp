# Quant MVP — Cross-Market Medium/Low-Frequency Quant System

A clean, strictly causal cross-market (US / CN / HK) quantitative research, backtesting, Walk-Forward validation, and signal generation toolkit built for macOS.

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
uv run quant signal --strategy dual_momentum --dry-run
```

## Key Engineering Guarantees

- **Zero Cross-Timezone Look-Ahead Bias**: Every OHLCV and FX bar carries an exact `close_utc` timestamp (`America/New_York`, `Asia/Hong_Kong`, `Asia/Shanghai`). `MarketPanel.slice_as_of(as_of_utc)` masks out any bar closed after the decision timestamp, and trades execute strictly at each exchange's next tradable open (`T+1 Open`).
- **Dual-Price / No Forward-Adjustment Leakage**: Stores raw OHLC alongside back-adjusted prices (`adj_close`, `adj_factor`) in Parquet + DuckDB.
- **Multi-Currency Base Accounting**: Translates USD/HKD/CNY holdings into a unified base currency (`CNY` or `USD`) and tracks market attribution plus FX contribution.
- **Anti-Overfitting First**: Built-in 2D parameter plateau sensitivity scan and rolling In-Sample / Out-of-Sample Walk-Forward engine.

## Notifications & Automation

1. Copy `.env.example` to `.env` and set `FEISHU_WEBHOOK_URL`, `WECOM_WEBHOOK_URL`, `TELEGRAM_BOT_TOKEN`, or `SMTP_*`.
2. Update your real holdings in `data/state/portfolio_state.json`.
3. Run `uv run quant signal --strategy dual_momentum --notify`, or install `scripts/com.quantmvp.signal.plist.template` as a macOS `launchd` job.
