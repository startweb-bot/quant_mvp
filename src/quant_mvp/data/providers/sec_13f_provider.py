from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET

import httpx
import pandas as pd

FUND_13F_COLUMNS = [
    "fund_id",
    "fund_name",
    "cik",
    "report_date",
    "filing_date",
    "accession",
    "cusip",
    "ticker",
    "issuer_name",
    "title_of_class",
    "put_call",
    "shares",
    "value_usd",
    "weight",
]

# Curated high-frequency CUSIP & issuer-name to ticker mappings for cross-fund consensus & ETF matching.
CUSIP_TO_TICKER: dict[str, str] = {
    "037833100": "AAPL",
    "67066G104": "NVDA",
    "594918104": "MSFT",
    "023135106": "AMZN",
    "02079K305": "GOOGL",
    "02079K107": "GOOG",
    "30303M102": "META",
    "88160R101": "TSLA",
    "874039100": "TSM",
    "11135F101": "AVGO",
    "007903107": "AMD",
    "595112103": "MU",
    "64110L106": "NFLX",
    "025816109": "AXP",
    "060505104": "BAC",
    "191216100": "KO",
    "166764100": "CVX",
    "674599105": "OXY",
    "H1467J104": "CB",
    "615369105": "MCO",
    "500754106": "KHC",
    "084670702": "BRK.B",
    "722304102": "PDD",
    "01609W102": "BABA",
    "47215P106": "JD",
    "056752108": "BIDU",
    "482497104": "BEKE",
    "36118L106": "FUTU",
    "64110W102": "NTES",
    "89677Q107": "TCOM",
    "92763W103": "VIPS",
    "50202M102": "LI",
    "98422D105": "XPEV",
    "62914V106": "NIO",
    "78462F103": "SPY",
    "46090E103": "QQQ",
    "464287200": "IVV",
    "464287655": "IWM",
    "464287234": "EEM",
    "46434G103": "IEMG",
    "922042858": "VWO",
    "78463V107": "GLD",
    "19260Q107": "COIN",
    "69608A108": "PLTR",
    "770700102": "HOOD",
    "77543R102": "ROKU",
    "852234103": "XYZ",
    "H17182108": "CRSP",
    "88023B103": "TEM",
    "90353T100": "UBER",
    "68389X105": "ORCL",
    "79466L302": "CRM",
    "81762P102": "NOW",
    "92840M102": "VST",
    "21037T109": "CEG",
    "532457108": "LLY",
    "91324P102": "UNH",
    "46625H100": "JPM",
    "92826C839": "V",
    "57636Q104": "MA",
    "22160K105": "COST",
    "931142103": "WMT",
    "458140100": "INTC",
    "747525103": "QCOM",
    "038222105": "AMAT",
    "512807108": "LRCX",
    "482480100": "KLAC",
    "N07059210": "ASML",
    "042068205": "ARM",
    "02005N100": "ALLY",
    "244199105": "DE",
    "254687106": "DIS",
    "580135101": "MCD",
    "742718109": "PG",
    "478160104": "JNJ",
    "30231G102": "XOM",
    "26875P101": "EOG",
    "58933Y105": "MRK",
    "00287Y109": "ABBV",
    "70450Y103": "PYPL",
    "82509L107": "SHOP",
    "833445109": "SNOW",
    "22788C105": "CRWD",
    "697435105": "PANW",
    "03769M106": "APP",
    "81141R100": "SE",
    "58733R102": "MELI",
    "670704105": "NU",
    "20030N101": "CMCSA",
    "872540109": "TJX",
    "74144T108": "TROW",
    "50077B207": "KWEB",
    "464287184": "FXI",
    "92189F676": "SMH",
    "464287523": "SOXX",
    "81369Y803": "XLK",
    "84615Q103": "SPCX",
    "871607107": "SNPS",
    "14040H105": "COF",
    "526057104": "LEN",
    "247361702": "DAL",
    "92343E102": "VRSN",
    "632307104": "NTRA",
    "G7997R103": "STX",
    "91332U101": "U",
    "88034P109": "TME",
    "35969L108": "YMM",
}

ISSUER_PREFIX_TO_TICKER: list[tuple[str, str]] = [
    ("APPLE INC", "AAPL"),
    ("NVIDIA", "NVDA"),
    ("MICROSOFT", "MSFT"),
    ("AMAZON COM", "AMZN"),
    ("ALPHABET INC", "GOOGL"),
    ("META PLATFORMS", "META"),
    ("TESLA INC", "TSLA"),
    ("TAIWAN SEMICONDUCTOR", "TSM"),
    ("BROADCOM INC", "AVGO"),
    ("ADVANCED MICRO DEVICES", "AMD"),
    ("MICRON TECHNOLOGY", "MU"),
    ("NETFLIX INC", "NFLX"),
    ("AMERICAN EXPRESS", "AXP"),
    ("BANK AMERICA", "BAC"),
    ("BANK OF AMERICA", "BAC"),
    ("COCA COLA", "KO"),
    ("CHEVRON CORP", "CVX"),
    ("OCCIDENTAL PETE", "OXY"),
    ("CHUBB LIMITED", "CB"),
    ("MOODYS CORP", "MCO"),
    ("KRAFT HEINZ", "KHC"),
    ("PDD HOLDINGS", "PDD"),
    ("ALIBABA GROUP", "BABA"),
    ("JD.COM", "JD"),
    ("BAIDU INC", "BIDU"),
    ("KE HLDGS", "BEKE"),
    ("FUTU HLDGS", "FUTU"),
    ("NETEASE INC", "NTES"),
    ("TRIP COM", "TCOM"),
    ("COINBASE GLOBAL", "COIN"),
    ("PALANTIR", "PLTR"),
    ("ROBINHOOD", "HOOD"),
    ("ROKU INC", "ROKU"),
    ("TEMPUS AI", "TEM"),
    ("CRISPR THERAPEUTICS", "CRSP"),
    ("UBER TECHNOLOGIES", "UBER"),
    ("ORACLE CORP", "ORCL"),
    ("SALESFORCE", "CRM"),
    ("SERVICENOW", "NOW"),
    ("VISTRA CORP", "VST"),
    ("CONSTELLATION ENERGY", "CEG"),
    ("ELI LILLY", "LLY"),
    ("LILLY ELI", "LLY"),
    ("UNITEDHEALTH", "UNH"),
    ("JPMORGAN CHASE", "JPM"),
    ("VISA INC", "V"),
    ("MASTERCARD", "MA"),
    ("COSTCO WHSL", "COST"),
    ("WALMART INC", "WMT"),
    ("SPDR S&P 500", "SPY"),
    ("INVESCO QQQ", "QQQ"),
    ("ISHARES CORE S&P 500", "IVV"),
    ("ISHARES RUSSELL 2000", "IWM"),
    ("ISHARES CORE MSCI EMERGING", "IEMG"),
    ("VANGUARD FTSE EMERGING", "VWO"),
    ("SPDR GOLD", "GLD"),
    ("APPLOVIN", "APP"),
    ("MERCADOLIBRE", "MELI"),
    ("NU HLDGS", "NU"),
    ("SHOPIFY", "SHOP"),
    ("CROWDSTRIKE", "CRWD"),
    ("PALO ALTO NETWORKS", "PANW"),
    ("ASML HOLDING", "ASML"),
    ("ARM HOLDINGS", "ARM"),
    ("BERKSHIRE HATHAWAY", "BRK.B"),
    ("ALLY FINL", "ALLY"),
    ("KRANESHARES CSI CHINA", "KWEB"),
    ("ISHARES CHINA LARGE", "FXI"),
    ("SPACE EXPLORATION TECHNOLOGIES", "SPCX"),
    ("SYNOPSYS INC", "SNPS"),
    ("CAPITAL ONE FINL", "COF"),
    ("LENNAR CORP", "LEN"),
    ("DELTA AIR LINES", "DAL"),
    ("VERISIGN INC", "VRSN"),
    ("NATERA INC", "NTRA"),
    ("SEAGATE TECH", "STX"),
    ("TENCENT MUSIC", "TME"),
    ("FULL TRUCK ALLIANCE", "YMM"),
]


def resolve_13f_ticker(cusip: str, issuer_name: str) -> str:
    """Resolve a 13F CUSIP/issuer name to a canonical ticker when recognized."""
    clean_cusip = re.sub(r"\s+", "", (cusip or "").upper())
    if clean_cusip in CUSIP_TO_TICKER:
        return CUSIP_TO_TICKER[clean_cusip]
    norm_name = re.sub(r"[^A-Z0-9 .&]+", " ", (issuer_name or "").upper()).strip()
    norm_name = re.sub(r"\s+", " ", norm_name)
    for prefix, ticker in ISSUER_PREFIX_TO_TICKER:
        if norm_name.startswith(prefix):
            return ticker
    # Fallback: compact uppercase issuer key (first 1-2 tokens, max 12 chars)
    return ""


def parse_13f_infotable_xml(
    xml_bytes: bytes,
    fund_id: str,
    fund_name: str,
    cik: str,
    report_date: str,
    filing_date: str,
    accession: str,
) -> pd.DataFrame:
    """Parse an official SEC 13F-HR infotable XML into a normalized, aggregated DataFrame."""
    root = ET.fromstring(xml_bytes)

    def _local(tag: str) -> str:
        return tag.split("}", 1)[-1].lower()

    raw_rows: list[dict[str, object]] = []
    for elem in root.iter():
        if _local(elem.tag) != "infotable":
            continue
        issuer = ""
        title = ""
        cusip = ""
        val_usd = 0.0
        shares = 0.0
        put_call = ""

        for child in elem:
            cname = _local(child.tag)
            txt = (child.text or "").strip()
            if cname == "nameofissuer":
                issuer = txt
            elif cname == "titleofclass":
                title = txt
            elif cname == "cusip":
                cusip = txt.upper()
            elif cname == "value":
                try:
                    val_usd = float(txt.replace(",", ""))
                except ValueError:
                    val_usd = 0.0
            elif cname == "putcall":
                put_call = txt.upper()
            elif cname == "shrsorprnamt":
                for sub in child:
                    if _local(sub.tag) == "sshprnamt":
                        try:
                            shares = float((sub.text or "0").replace(",", ""))
                        except ValueError:
                            shares = 0.0

        if not cusip or val_usd <= 0:
            continue

        raw_rows.append(
            {
                "cusip": cusip,
                "issuer_name": issuer,
                "title_of_class": title,
                "put_call": put_call,
                "shares": shares,
                "value_usd": val_usd,
            }
        )

    if not raw_rows:
        return pd.DataFrame(columns=FUND_13F_COLUMNS)

    df = pd.DataFrame(raw_rows)
    # Aggregate split sub-manager rows for the same security & option side
    agg = (
        df.groupby(["cusip", "put_call"], as_index=False)
        .agg(
            issuer_name=("issuer_name", "first"),
            title_of_class=("title_of_class", "first"),
            shares=("shares", "sum"),
            value_usd=("value_usd", "sum"),
        )
        .sort_values("value_usd", ascending=False)
        .reset_index(drop=True)
    )

    # Auto-detect legacy $1,000s value reporting (some filers still submit thousands after 2023)
    eq_rows = agg[(agg["put_call"] == "") & (agg["shares"] > 0)]
    if not eq_rows.empty:
        median_implied_px = float((eq_rows["value_usd"] / eq_rows["shares"]).median())
        if 0 < median_implied_px < 1.0:
            agg["value_usd"] = agg["value_usd"] * 1000.0

    total_val = float(agg["value_usd"].sum())
    agg["weight"] = agg["value_usd"] / total_val if total_val > 0 else 0.0
    agg["ticker"] = [
        resolve_13f_ticker(c, n) for c, n in zip(agg["cusip"], agg["issuer_name"], strict=True)
    ]
    agg["fund_id"] = fund_id
    agg["fund_name"] = fund_name
    agg["cik"] = str(cik).zfill(10)
    agg["report_date"] = pd.to_datetime(report_date)
    agg["filing_date"] = pd.to_datetime(filing_date)
    agg["accession"] = accession
    return agg[FUND_13F_COLUMNS]


class Sec13FProvider:
    """Zero-API-key SEC EDGAR 13F-HR institutional holdings provider."""

    SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"
    ARCHIVE_INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/index.json"
    ARCHIVE_FILE_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{filename}"

    def __init__(
        self,
        user_agent: str = "QuantMVP/1.0 (quant-research@example.com)",
        timeout_sec: float = 25.0,
        rate_limit_sleep: float = 0.15,
    ) -> None:
        self.headers = {
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
        }
        self.timeout_sec = timeout_sec
        self.rate_limit_sleep = rate_limit_sleep

    def _get(self, client: httpx.Client, url: str) -> httpx.Response:
        if self.rate_limit_sleep > 0:
            time.sleep(self.rate_limit_sleep)
        resp = client.get(url, headers=self.headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        return resp

    def fetch_recent_filings(
        self,
        fund_id: str,
        fund_name: str,
        cik: str,
        num_quarters: int = 2,
    ) -> pd.DataFrame:
        """Fetch and parse the latest `num_quarters` official 13F-HR filings for a CIK."""
        cik10 = str(cik).strip().zfill(10)
        cik_int = str(int(cik10))

        with httpx.Client(follow_redirects=True) as client:
            sub_resp = self._get(client, self.SUBMISSIONS_URL.format(cik10=cik10))
            sub_data = sub_resp.json()
            recent = sub_data.get("filings", {}).get("recent", {})
            forms = recent.get("form", [])
            filing_dates = recent.get("filingDate", [])
            report_dates = recent.get("reportDate", [])
            accessions = recent.get("accessionNumber", [])

            # Pick latest `num_quarters` unique report_dates of Form 13F-HR
            selected: list[tuple[str, str, str]] = []
            seen_reports: set[str] = set()
            for idx, form in enumerate(forms):
                if form != "13F-HR":
                    continue
                rep = str(report_dates[idx])
                if rep in seen_reports:
                    continue
                seen_reports.add(rep)
                selected.append((rep, str(filing_dates[idx]), str(accessions[idx])))
                if len(selected) >= num_quarters:
                    break

            frames: list[pd.DataFrame] = []
            for rep_date, fil_date, acc in selected:
                acc_nodash = acc.replace("-", "")
                idx_url = self.ARCHIVE_INDEX_URL.format(cik_int=cik_int, acc_nodash=acc_nodash)
                idx_json = self._get(client, idx_url).json()
                items = idx_json.get("directory", {}).get("item", [])
                xml_candidates = [
                    it["name"]
                    for it in items
                    if isinstance(it.get("name"), str)
                    and it["name"].lower().endswith(".xml")
                    and "primary_doc" not in it["name"].lower()
                ]
                # Prefer explicit infotable filenames first
                xml_candidates.sort(
                    key=lambda fn: (
                        0 if ("infotable" in fn.lower() or "form13f" in fn.lower()) else 1,
                        fn.lower(),
                    )
                )

                parsed_df = pd.DataFrame(columns=FUND_13F_COLUMNS)
                for xml_name in xml_candidates:
                    xml_url = self.ARCHIVE_FILE_URL.format(
                        cik_int=cik_int,
                        acc_nodash=acc_nodash,
                        filename=xml_name,
                    )
                    xml_resp = self._get(client, xml_url)
                    if b"infoTable" not in xml_resp.content and b"infotable" not in xml_resp.content.lower():
                        continue
                    candidate_df = parse_13f_infotable_xml(
                        xml_bytes=xml_resp.content,
                        fund_id=fund_id,
                        fund_name=fund_name,
                        cik=cik10,
                        report_date=rep_date,
                        filing_date=fil_date,
                        accession=acc,
                    )
                    if not candidate_df.empty:
                        parsed_df = candidate_df
                        break
                if not parsed_df.empty:
                    frames.append(parsed_df)

        if not frames:
            return pd.DataFrame(columns=FUND_13F_COLUMNS)
        return pd.concat(frames, ignore_index=True)
