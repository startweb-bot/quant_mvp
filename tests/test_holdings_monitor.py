from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from quant_mvp.config import (
    Fund13FConfig,
    InstitutionalConfig,
    TrackedEtfConfig,
    load_institutional,
)
from quant_mvp.data.providers.etf_holdings_provider import ETF_HOLDINGS_COLUMNS
from quant_mvp.data.providers.sec_13f_provider import parse_13f_infotable_xml
from quant_mvp.data.store import DuckDBStore
from quant_mvp.watch.holdings_monitor import build_holdings_monitor_report

SAMPLE_13F_Q2_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
  <infoTable>
    <nameOfIssuer>APPLE INC</nameOfIssuer>
    <titleOfClass>COM</titleOfClass>
    <cusip>037833100</cusip>
    <value>600000000</value>
    <shrsOrPrnAmt><sshPrnamt>3000000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
  </infoTable>
  <infoTable>
    <nameOfIssuer>APPLE INC</nameOfIssuer>
    <titleOfClass>COM</titleOfClass>
    <cusip>037833100</cusip>
    <value>200000000</value>
    <shrsOrPrnAmt><sshPrnamt>1000000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
  </infoTable>
  <infoTable>
    <nameOfIssuer>ALIBABA GROUP HLDG LTD</nameOfIssuer>
    <titleOfClass>SPONSORED ADS</titleOfClass>
    <cusip>01609W102</cusip>
    <value>200000000</value>
    <shrsOrPrnAmt><sshPrnamt>2000000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
  </infoTable>
</informationTable>
"""

SAMPLE_13F_Q3_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
  <infoTable>
    <nameOfIssuer>APPLE INC</nameOfIssuer>
    <titleOfClass>COM</titleOfClass>
    <cusip>037833100</cusip>
    <value>660000000</value>
    <shrsOrPrnAmt><sshPrnamt>3000000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
  </infoTable>
  <infoTable>
    <nameOfIssuer>NVIDIA CORPORATION</nameOfIssuer>
    <titleOfClass>COM</titleOfClass>
    <cusip>67066G104</cusip>
    <value>440000000</value>
    <shrsOrPrnAmt><sshPrnamt>3500000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
  </infoTable>
</informationTable>
"""


def test_parse_13f_xml_aggregates_submanagers_and_resolves_tickers() -> None:
    df = parse_13f_infotable_xml(
        xml_bytes=SAMPLE_13F_Q2_XML,
        fund_id="berkshire",
        fund_name="Berkshire",
        cik="0001067983",
        report_date="2026-06-30",
        filing_date="2026-08-14",
        accession="0001-26-0001",
    )
    assert len(df) == 2
    aapl = df[df["ticker"] == "AAPL"].iloc[0]
    assert aapl["shares"] == 4_000_000
    assert aapl["value_usd"] == 800_000_000
    assert abs(aapl["weight"] - 0.80) < 1e-6


def test_holdings_monitor_detects_13f_moves_consensus_and_etf_diffs(tmp_path: Path) -> None:
    store = DuckDBStore(data_dir=tmp_path / "data")
    q2_a = parse_13f_infotable_xml(SAMPLE_13F_Q2_XML, "fund_a", "基金A · Alpha", "0000000001", "2026-06-30", "2026-08-14", "a1")
    q3_a = parse_13f_infotable_xml(SAMPLE_13F_Q3_XML, "fund_a", "基金A · Alpha", "0000000001", "2026-09-30", "2026-11-16", "a2")
    q2_b = parse_13f_infotable_xml(SAMPLE_13F_Q2_XML, "fund_b", "基金B · Beta", "0000000002", "2026-06-30", "2026-08-14", "b1")
    q3_b = parse_13f_infotable_xml(SAMPLE_13F_Q3_XML, "fund_b", "基金B · Beta", "0000000002", "2026-09-30", "2026-11-16", "b2")

    store.upsert_fund_13f("fund_a", pd.concat([q2_a, q3_a], ignore_index=True))
    store.upsert_fund_13f("fund_b", pd.concat([q2_b, q3_b], ignore_index=True))

    sec_json = json.dumps([{"sector": "technology", "weight": 0.55}])
    etf_df = pd.DataFrame(
        [
            {"snapshot_date": "2026-12-20", "etf_symbol": "QQQ", "holding_symbol": "AAPL", "holding_name": "Apple", "weight": 0.090, "rank": 1, "top_sectors_json": sec_json},
            {"snapshot_date": "2026-12-20", "etf_symbol": "QQQ", "holding_symbol": "MSFT", "holding_name": "Microsoft", "weight": 0.080, "rank": 2, "top_sectors_json": sec_json},
            {"snapshot_date": "2026-12-26", "etf_symbol": "QQQ", "holding_symbol": "NVDA", "holding_name": "NVIDIA", "weight": 0.095, "rank": 1, "top_sectors_json": sec_json},
            {"snapshot_date": "2026-12-26", "etf_symbol": "QQQ", "holding_symbol": "AAPL", "holding_name": "Apple", "weight": 0.085, "rank": 2, "top_sectors_json": sec_json},
        ]
    )[ETF_HOLDINGS_COLUMNS]
    store.upsert_etf_holdings("QQQ", etf_df)
    store.refresh_views()

    inst_cfg = InstitutionalConfig(
        funds=[
            Fund13FConfig(fund_id="fund_a", name="基金A · Alpha", cik="0000000001"),
            Fund13FConfig(fund_id="fund_b", name="基金B · Beta", cik="0000000002"),
        ],
        etfs=[TrackedEtfConfig(symbol="QQQ", provider_symbol="QQQ", name="Invesco QQQ", market="US", category="科技宽基")],
    )

    report = build_holdings_monitor_report(
        inst_cfg=inst_cfg,
        fund_13f_df=store.read_fund_13f(),
        etf_holdings_df=store.read_etf_holdings(),
        reference_date=date(2026, 12, 26),
    )

    assert len(report.funds) == 2
    fa = report.funds[0]
    assert fa.new_count == 1
    assert fa.trim_count == 1
    assert fa.exit_count == 1
    by_t = {h.ticker: h for h in fa.holdings}
    assert by_t["NVDA"].action == "NEW"
    assert by_t["AAPL"].action == "TRIM"
    assert by_t["BABA"].action == "EXIT"

    # Cross-fund consensus: NVDA bought by 2 funds, AAPL & BABA sold by 2 funds
    assert any(c.symbol == "NVDA" and c.buy_funds == 2 for c in report.consensus_buys)
    assert any(c.symbol == "BABA" and c.sell_funds == 2 for c in report.consensus_sells)

    # ETF snapshot diff: NVDA is NEW (+950 bps) with 13F fund signals, AAPL dropped -50 bps, MSFT is EXIT
    assert len(report.etfs) == 1
    qqq = report.etfs[0]
    assert qqq.has_snapshot_diff is True
    etf_by_sym = {h.holding_symbol: h for h in qqq.holdings}
    assert etf_by_sym["NVDA"].status == "NEW"
    assert len(etf_by_sym["NVDA"].fund_signals) == 2
    assert etf_by_sym["AAPL"].status == "DOWN"
    assert etf_by_sym["AAPL"].delta_weight_bps == -50.0
    assert etf_by_sym["MSFT"].status == "EXIT"


def test_parse_13f_xml_auto_scales_legacy_thousands_values() -> None:
    legacy_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <informationTable>
      <infoTable>
        <nameOfIssuer>AMAZON COM INC</nameOfIssuer>
        <titleOfClass>COM</titleOfClass>
        <cusip>023135106</cusip>
        <value>192493</value>
        <shrsOrPrnAmt><sshPrnamt>772600</sshPrnamt></shrsOrPrnAmt>
      </infoTable>
    </informationTable>
    """
    df = parse_13f_infotable_xml(legacy_xml, "duquesne", "Duquesne", "0001536411", "2026-09-30", "2026-11-16", "d1")
    assert len(df) == 1
    assert df.iloc[0]["value_usd"] == 192_493_000.0
    assert df.iloc[0]["ticker"] == "AMZN"


def test_default_institutional_config_loads() -> None:
    cfg = load_institutional()
    assert len(cfg.funds) >= 8
    assert len(cfg.etfs) >= 10
