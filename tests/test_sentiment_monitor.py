from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from quant_mvp.config import load_institutional
from quant_mvp.data.providers.sec_13f_provider import FUND_13F_COLUMNS
from quant_mvp.data.providers.sentiment_provider import SENTIMENT_COLUMNS
from quant_mvp.data.store import DuckDBStore
from quant_mvp.watch.sentiment_monitor import build_bull_bear_report


def test_bull_bear_report_tracks_short_interest_changes_and_13f_puts(tmp_path: Path) -> None:
    store = DuckDBStore(data_dir=tmp_path / "data")
    now_ts = pd.Timestamp(datetime.now(UTC))

    # Seed 2 snapshots for NVDA (surge in short interest) and 1 high-short snapshot for MSTR
    s_df = pd.DataFrame(
        [
            {
                "snapshot_date": "2026-12-26",
                "symbol": "NVDA",
                "short_pct_float": 0.018,
                "short_ratio_dtc": 1.2,
                "shares_short": 368_000_000.0,
                "shares_short_prior": 305_000_000.0,
                "short_change_mom_pct": 0.2066,
                "short_interest_date": "2026-12-15",
                "call_oi": 88000,
                "put_oi": 55000,
                "put_call_oi_ratio": 0.625,
                "call_vol": 10000,
                "put_vol": 6000,
                "put_call_vol_ratio": 0.60,
                "opt_bull_pct": 0.6154,
                "opt_bear_pct": 0.3846,
                "anl_bull_0m": 0.785,
                "anl_hold_0m": 0.185,
                "anl_bear_0m": 0.030,
                "anl_total_0m": 65,
                "anl_bull_1m": 0.780,
                "anl_bear_1m": 0.030,
                "anl_bull_2m": 0.770,
                "anl_bear_2m": 0.040,
                "anl_bull_3m": 0.760,
                "anl_bear_3m": 0.045,
                "anl_bull_chg_1m": 0.005,
                "anl_bear_chg_1m": 0.0,
                "anl_bull_chg_3m": 0.025,
                "anl_bear_chg_3m": -0.015,
                "updated_at": now_ts,
            },
            {
                "snapshot_date": "2026-12-26",
                "symbol": "MSTR",
                "short_pct_float": 0.142,
                "short_ratio_dtc": 4.8,
                "shares_short": 28_000_000.0,
                "shares_short_prior": 24_000_000.0,
                "short_change_mom_pct": 0.1667,
                "short_interest_date": "2026-12-15",
                "call_oi": 40000,
                "put_oi": 52000,
                "put_call_oi_ratio": 1.30,
                "call_vol": 9000,
                "put_vol": 11000,
                "put_call_vol_ratio": 1.22,
                "opt_bull_pct": 0.4348,
                "opt_bear_pct": 0.5652,
                "anl_bull_0m": 0.75,
                "anl_hold_0m": 0.10,
                "anl_bear_0m": 0.15,
                "anl_total_0m": 12,
                "anl_bull_1m": 0.80,
                "anl_bear_1m": 0.10,
                "anl_bull_2m": 0.82,
                "anl_bear_2m": 0.08,
                "anl_bull_3m": 0.85,
                "anl_bear_3m": 0.05,
                "anl_bull_chg_1m": -0.05,
                "anl_bear_chg_1m": 0.05,
                "anl_bull_chg_3m": -0.10,
                "anl_bear_chg_3m": 0.10,
                "updated_at": now_ts,
            },
        ]
    )[SENTIMENT_COLUMNS]
    store.upsert_stock_sentiment("NVDA", s_df[s_df["symbol"] == "NVDA"])
    store.upsert_stock_sentiment("MSTR", s_df[s_df["symbol"] == "MSTR"])

    # Seed a Big Short PUT position from Scion on NVDA
    f13_df = pd.DataFrame(
        [
            {
                "fund_id": "scion",
                "fund_name": "迈克尔·伯里 · Scion",
                "cik": "0001649339",
                "report_date": "2026-09-30",
                "filing_date": "2026-11-14",
                "accession": "s1",
                "cusip": "67066G104",
                "ticker": "NVDA",
                "issuer_name": "NVIDIA CORP",
                "title_of_class": "COM",
                "put_call": "PUT",
                "shares": 500_000.0,
                "value_usd": 70_000_000.0,
                "weight": 0.25,
            }
        ]
    )[FUND_13F_COLUMNS]
    store.upsert_fund_13f("scion", f13_df)
    store.refresh_views()

    cfg = load_institutional()
    report = build_bull_bear_report(
        inst_cfg=cfg,
        sentiment_df=store.read_stock_sentiment(),
        fund_13f_df=store.read_fund_13f(),
        reference_date=date(2026, 12, 26),
    )

    assert len(report.stocks) == 2
    assert report.stocks[0].symbol == "MSTR"
    assert report.stocks[0].short_risk_level == "HIGH"
    assert report.stocks[0].sentiment_level == "SQUEEZE"
    assert report.stocks[0].anl_bear_chg_3m == 0.10
    assert report.total_put_bets == 1
    assert report.total_put_usd_m == 70.0
    nvda = next(r for r in report.stocks if r.symbol == "NVDA")
    assert nvda.fund_put_cnt == 1
    assert nvda.short_change_mom_pct == 0.2066
