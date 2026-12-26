from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from quant_mvp.config import load_earnings_calendar
from quant_mvp.data.providers.sec_disclosures_provider import (
    GUIDANCE_COLUMNS,
    SEC_FILINGS_COLUMNS,
    classify_8k_items,
    extract_press_release_snippets,
    parse_form4_xml,
)
from quant_mvp.data.store import DuckDBStore
from quant_mvp.watch.sec_guidance_monitor import build_sec_and_guidance_report

SAMPLE_FORM4_XML = b"""<?xml version="1.0"?>
<ownershipDocument>
  <reportingOwner>
    <reportingOwnerId><rptOwnerName>Jensen Huang</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship><isOfficer>1</isOfficer><officerTitle>CEO</officerTitle></reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-12-15</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>10000</value></transactionShares>
        <transactionPricePerShare><value>140.00</value></transactionPricePerShare>
      </transactionAmounts>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-12-15</value></transactionDate>
      <transactionCoding><transactionCode>M</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>50000</value></transactionShares>
        <transactionPricePerShare><value>5.00</value></transactionPricePerShare>
      </transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
"""

SAMPLE_PR_HTML = """
<html><body>
<p>Forward-looking statements involve risks and uncertainties and actual results may differ materially.</p>
<p>Outlook: Revenue for the fourth quarter is expected to be $130.5 billion, plus or minus 2 percent.</p>
<p>CEO commented that customer demand for AI infrastructure remains extraordinary across cloud hyperscalers.</p>
<p>GAAP and non-GAAP gross margins are expected to be 74.8% and 75.2%, respectively.</p>
</body></html>
"""


def test_classify_8k_items_maps_high_severity_and_earnings() -> None:
    cat, sev, summary = classify_8k_items(["5.02", "9.01"])
    assert cat == "高管/董事变动"
    assert sev == "HIGH"
    assert "5.02" in summary

    cat2, sev2, _ = classify_8k_items("2.02,9.01")
    assert cat2 == "业绩与指引发布"
    assert sev2 == "INFO"


def test_parse_form4_xml_filters_open_market_buys_and_sales() -> None:
    df = parse_form4_xml(
        SAMPLE_FORM4_XML,
        symbol="NVDA",
        cik="0001045810",
        filing_date="2026-12-16",
        accession="0001-26-0001",
        doc_url="https://www.sec.gov/example.xml",
    )
    assert len(df) == 1  # M (option exercise) excluded, only open-market P kept
    row = df.iloc[0]
    assert row["action"] == "BUY"
    assert row["insider_name"] == "Jensen Huang"
    assert row["value_usd"] == 1_400_000.0


def test_extract_press_release_snippets_skips_boilerplate() -> None:
    snips = extract_press_release_snippets(SAMPLE_PR_HTML)
    assert "130.5" in snips["guidance"]
    assert "demand" in snips["demand"].lower()
    assert "74.8%" in snips["margin"]
    assert "forward-looking" not in snips["guidance"].lower()


def test_sec_and_guidance_store_and_report_roundtrip(tmp_path: Path) -> None:
    store = DuckDBStore(data_dir=tmp_path / "data")
    now_ts = pd.Timestamp(datetime.now(UTC))

    fil_df = pd.DataFrame(
        [
            {
                "symbol": "NVDA",
                "cik": "0001045810",
                "form": "8-K",
                "filing_date": "2026-12-09",
                "report_date": "2026-12-07",
                "accession": "acc-8k",
                "items": "5.02",
                "category": "高管/董事变动",
                "severity": "HIGH",
                "summary": "Item 5.02 高管/董事离职、任命或薪酬变动",
                "doc_url": "https://www.sec.gov/8k.htm",
                "updated_at": now_ts,
            },
            {
                "symbol": "NVDA",
                "cik": "0001045810",
                "form": "10-Q",
                "filing_date": "2026-12-09",
                "report_date": "2026-10-25",
                "accession": "acc-10q",
                "items": "",
                "category": "季报",
                "severity": "INFO",
                "summary": "10-Q 官方季报",
                "doc_url": "https://www.sec.gov/10q.htm",
                "updated_at": now_ts,
            },
        ]
    )[SEC_FILINGS_COLUMNS]
    store.upsert_sec_filings("NVDA", fil_df)

    f4_df = parse_form4_xml(SAMPLE_FORM4_XML, "NVDA", "0001045810", "2026-12-16", "acc-f4", "https://www.sec.gov/f4.xml")
    store.upsert_sec_form4("NVDA", f4_df)

    g_df = pd.DataFrame(
        [
            {
                "symbol": "NVDA",
                "as_of_date": "2026-12-26",
                "currency": "USD",
                "next_q_rev_est_b": 130.45,
                "next_q_rev_growth": 0.915,
                "next_q_eps_est": 2.87,
                "fy_rev_est_b": 423.37,
                "fy_rev_growth": 0.961,
                "fy_eps_est": 9.8,
                "next_fy_rev_growth": 0.717,
                "rev_up_30d": 33,
                "rev_down_30d": 5,
                "eps_trend_30d_pct": 0.08,
                "gross_margin": 0.749,
                "operating_margin": 0.661,
                "rev_growth_latest": 1.032,
                "guidance_excerpt": "Revenue expected $130.5B.",
                "demand_excerpt": "Extraordinary AI demand.",
                "margin_excerpt": "Gross margin 74.8%.",
                "release_date": "2026-11-17",
                "release_url": "https://www.sec.gov/pr.htm",
                "updated_at": now_ts,
            }
        ]
    )[GUIDANCE_COLUMNS]
    store.upsert_guidance("NVDA", g_df)
    store.refresh_views()

    report = build_sec_and_guidance_report(
        earnings_cfg=load_earnings_calendar(),
        filings_df=store.read_sec_filings(),
        form4_df=store.read_sec_form4(),
        guidance_df=store.read_guidance(),
        reference_date=date(2026, 12, 26),
    )
    assert report.high_sev_8k_count == 1
    assert report.insider_buy_count == 1
    assert report.insider_buy_usd_m == 1.4
    assert report.beat_raise_count == 1
    assert len(report.periodic_reports) == 1
    assert len(report.alerts) >= 2
