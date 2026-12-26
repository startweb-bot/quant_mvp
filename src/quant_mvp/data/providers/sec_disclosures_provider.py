from __future__ import annotations

import html
import re
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

SEC_FILINGS_COLUMNS = [
    "symbol",
    "cik",
    "form",
    "filing_date",
    "report_date",
    "accession",
    "items",
    "category",
    "severity",
    "summary",
    "doc_url",
    "updated_at",
]

SEC_FORM4_COLUMNS = [
    "symbol",
    "cik",
    "filing_date",
    "trade_date",
    "accession",
    "insider_name",
    "insider_title",
    "tx_code",
    "action",
    "shares",
    "price",
    "value_usd",
    "doc_url",
    "updated_at",
]

GUIDANCE_COLUMNS = [
    "symbol",
    "as_of_date",
    "currency",
    "next_q_rev_est_b",
    "next_q_rev_growth",
    "next_q_eps_est",
    "fy_rev_est_b",
    "fy_rev_growth",
    "fy_eps_est",
    "next_fy_rev_growth",
    "rev_up_30d",
    "rev_down_30d",
    "eps_trend_30d_pct",
    "gross_margin",
    "operating_margin",
    "rev_growth_latest",
    "guidance_excerpt",
    "demand_excerpt",
    "margin_excerpt",
    "release_date",
    "release_url",
    "updated_at",
]

# Official SEC Form 8-K Item code descriptions & severity classification
EIGHT_K_ITEM_MAP: dict[str, tuple[str, str, str]] = {
    "1.01": ("重大协议/并购", "MEDIUM", "签署重大协议或合作"),
    "1.02": ("重大协议终止", "HIGH", "重大合同/协议终止"),
    "1.03": ("破产/接管", "HIGH", "破产或接管程序"),
    "1.05": ("重大网络安全", "HIGH", "重大网络安全事件披露"),
    "2.01": ("并购/资产收购", "HIGH", "完成重大收购或资产处置"),
    "2.02": ("业绩与指引发布", "INFO", "发布季度/年度业绩与业绩指引"),
    "2.03": ("重大债务融资", "MEDIUM", "新增直接财务债务/信贷"),
    "2.05": ("业务重组/裁员", "HIGH", "重大退出或业务重组成本"),
    "2.06": ("重大资产减值", "HIGH", "重大资产减值计提"),
    "3.01": ("退市/合规警示", "HIGH", "交易所合规/退市通知"),
    "3.02": ("增发/非公开融资", "HIGH", "未注册股权证券出售/增发融资"),
    "3.03": ("股权变更/拆股", "MEDIUM", "股东权利重大修改（含拆股/分拆）"),
    "4.01": ("审计师变更", "HIGH", "更换独立审计机构"),
    "4.02": ("财报重述警示", "HIGH", "前期财务报表不可依赖/重述"),
    "5.01": ("控制权变更", "HIGH", "公司控制权发生变更"),
    "5.02": ("高管/董事变动", "HIGH", "高管/董事离职、任命或薪酬变动"),
    "5.03": ("章程/拆股修改", "MEDIUM", "公司章程修改（常含拆股/股权结构）"),
    "5.07": ("股东大会投票", "INFO", "年度/特别股东大会表决结果"),
    "7.01": ("FD 重大公开披露", "INFO", "管理层对外披露/路演/业务更新"),
    "8.01": ("其他重大事项", "MEDIUM", "回购、诉讼、分红或监管重大更新"),
}

_BOILERPLATE_RE = re.compile(
    r"(forward-looking|safe harbor|private securities litigation|actual results may differ|"
    r"risk factors|uncertainties|form 10-k|form 10-q|cautionary statement|reconciliation of gaap)",
    re.I,
)


def classify_8k_items(items_raw: object) -> tuple[str, str, str]:
    """Map SEC 8-K item list/string into (category, severity, summary_zh)."""
    if isinstance(items_raw, list):
        codes = [str(x).strip() for x in items_raw if str(x).strip()]
    else:
        codes = [c.strip() for c in str(items_raw or "").split(",") if c.strip()]

    sev_rank = {"HIGH": 3, "MEDIUM": 2, "INFO": 1}
    best_cat = "重大事项披露"
    best_sev = "INFO"
    notes: list[str] = []

    for code in codes:
        if code == "9.01":
            continue
        if code in EIGHT_K_ITEM_MAP:
            cat, sev, desc = EIGHT_K_ITEM_MAP[code]
            notes.append(f"Item {code} {desc}")
            if sev_rank[sev] > sev_rank[best_sev] or best_cat == "重大事项披露":
                best_cat = cat
                best_sev = sev
        else:
            notes.append(f"Item {code}")

    if not notes:
        return ("临时公告", "INFO", "临时重大事项公告")
    return (best_cat, best_sev, "；".join(notes[:3]))


def parse_form4_xml(
    xml_bytes: bytes,
    symbol: str,
    cik: str,
    filing_date: str,
    accession: str,
    doc_url: str,
) -> pd.DataFrame:
    """Parse official SEC Form 4 XML and extract open-market insider buys (P) and sales (S)."""
    root = ET.fromstring(xml_bytes)
    owner = (root.findtext(".//rptOwnerName") or "").strip()
    title = (root.findtext(".//officerTitle") or "").strip()
    if not title:
        is_dir = (root.findtext(".//isDirector") or "").strip().lower() in {"1", "true"}
        is_ten = (root.findtext(".//isTenPercentOwner") or "").strip().lower() in {"1", "true"}
        title = "Director" if is_dir else ("10% Owner" if is_ten else "Insider")

    now_ts = pd.Timestamp(datetime.now(UTC))
    # Aggregate open-market Buy (P) and Sale (S) legs within the same Form 4 filing by (trade_date, tx_code)
    agg: dict[tuple[str, str], dict[str, float]] = {}
    for tx in root.findall(".//nonDerivativeTransaction"):
        code = (tx.findtext(".//transactionCoding/transactionCode") or "").strip().upper()
        if code not in {"P", "S"}:
            continue
        t_date = (tx.findtext(".//transactionDate/value") or filing_date).strip()[:10]
        try:
            sh = float((tx.findtext(".//transactionAmounts/transactionShares/value") or "0").replace(",", ""))
        except ValueError:
            sh = 0.0
        try:
            px = float((tx.findtext(".//transactionAmounts/transactionPricePerShare/value") or "0").replace(",", ""))
        except ValueError:
            px = 0.0
        if sh <= 0:
            continue
        val = sh * px
        bucket = agg.setdefault((t_date, code), {"shares": 0.0, "value": 0.0})
        bucket["shares"] += sh
        bucket["value"] += val

    rows: list[dict[str, object]] = []
    for (t_date, code), stats in agg.items():
        sh = stats["shares"]
        val = stats["value"]
        avg_px = (val / sh) if sh > 0 and val > 0 else 0.0
        rows.append(
            {
                "symbol": symbol,
                "cik": str(cik).zfill(10),
                "filing_date": pd.Timestamp(filing_date),
                "trade_date": pd.Timestamp(t_date),
                "accession": accession,
                "insider_name": owner or "Unknown",
                "insider_title": title,
                "tx_code": code,
                "action": "BUY" if code == "P" else "SELL",
                "shares": round(sh, 2),
                "price": round(avg_px, 4),
                "value_usd": round(val, 2),
                "doc_url": doc_url,
                "updated_at": now_ts,
            }
        )
    if not rows:
        return pd.DataFrame(columns=SEC_FORM4_COLUMNS)
    return pd.DataFrame(rows)[SEC_FORM4_COLUMNS]


def extract_press_release_snippets(raw_html: str) -> dict[str, str]:
    """Extract concise Guidance/Outlook, Demand, and Gross Margin statements from an 8-K earnings release."""
    # Remove script/style blocks then strip tags & decode HTML entities
    cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S)
    cleaned = html.unescape(re.sub(r"<[^>]+>", " ", cleaned))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return {"guidance": "", "demand": "", "margin": ""}

    # Split into sentences without breaking decimal numbers like 74.9% or $35.5 billion
    sentences = [s.strip() for s in re.split(r"(?<!\d)\.(?:\s+|$)", cleaned) if 28 <= len(s.strip()) <= 360]

    def _pick(pattern: re.Pattern[str], prefer_numeric: bool = False) -> str:
        candidates: list[tuple[int, str]] = []
        for s in sentences[:220]:
            if _BOILERPLATE_RE.search(s):
                continue
            if not pattern.search(s):
                continue
            score = 0
            if prefer_numeric and re.search(r"(\$|\d+%|\bbillion\b|\bmillion\b)", s, re.I):
                score += 3
            if re.search(r"(said|commented|outlook|expect|guidance|quarter|fiscal)", s, re.I):
                score += 2
            if 50 <= len(s) <= 220:
                score += 1
            candidates.append((score, s))
        if not candidates:
            return ""
        candidates.sort(key=lambda x: x[0], reverse=True)
        txt = candidates[0][1]
        return (txt[:220] + "…") if len(txt) > 220 else (txt + ".")

    guidance = _pick(
        re.compile(r"\b(outlook|guidance|expects?\s+revenue|revenue\s+is\s+expected|full[- ]year\s+outlook|next\s+quarter)\b", re.I),
        prefer_numeric=True,
    )
    demand = _pick(
        re.compile(r"\b(demand|orders|backlog|pipeline|customer\s+adoption|ai\s+infrastructure|strong\s+growth)\b", re.I),
        prefer_numeric=False,
    )
    margin = _pick(
        re.compile(r"\b(gross\s+margins?|operating\s+margins?|margin\s+expansion|margin\s+was|margins\s+were)\b", re.I),
        prefer_numeric=True,
    )
    return {"guidance": guidance, "demand": demand, "margin": margin}


class SecDisclosuresProvider:
    """Official SEC EDGAR 10-K/10-Q/20-F, 8-K/6-K, Form 4, and 8-K 2.02 press release provider."""

    SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"
    ARCHIVE_INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/index.json"
    ARCHIVE_FILE_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{filename}"

    def __init__(
        self,
        user_agent: str = "QuantMVP/1.0 (quant-research@example.com)",
        timeout_sec: float = 20.0,
        rate_limit_sleep: float = 0.13,
    ) -> None:
        self.headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        self.timeout_sec = timeout_sec
        self.rate_limit_sleep = rate_limit_sleep

    def _get(self, client: httpx.Client, url: str) -> httpx.Response:
        if self.rate_limit_sleep > 0:
            time.sleep(self.rate_limit_sleep)
        resp = client.get(url, headers=self.headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        return resp

    def fetch_company_disclosures(
        self,
        symbol: str,
        cik: str,
        lookback_days: int = 120,
        max_form4: int = 6,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
        """Fetch recent 10-K/10-Q/8-K/6-K filings, Form 4 insider trades, and latest 8-K 2.02 snippets."""
        cik10 = str(cik).strip().zfill(10)
        cik_int = str(int(cik10))
        now_ts = pd.Timestamp(datetime.now(UTC))
        cutoff_str = (now_ts.date() - timedelta(days=lookback_days)).isoformat()

        filings_rows: list[dict[str, object]] = []
        form4_frames: list[pd.DataFrame] = []
        release_info: dict[str, str] = {"guidance": "", "demand": "", "margin": "", "release_date": "", "release_url": ""}

        with httpx.Client(follow_redirects=True) as client:
            sub = self._get(client, self.SUBMISSIONS_URL.format(cik10=cik10)).json()
            rec = sub.get("filings", {}).get("recent", {})
            forms = rec.get("form", [])
            f_dates = rec.get("filingDate", [])
            r_dates = rec.get("reportDate", [])
            accs = rec.get("accessionNumber", [])
            items_col = rec.get("items", [])
            p_docs = rec.get("primaryDocument", [])

            periodic_counts = {"10-K": 0, "10-Q": 0, "20-F": 0}
            eight_k_count = 0
            form4_checked = 0
            latest_202: tuple[str, str, str] | None = None

            for idx, form_raw in enumerate(forms):
                form = str(form_raw).strip().upper()
                f_date = str(f_dates[idx])
                r_date = str(r_dates[idx] or f_date)
                acc = str(accs[idx])
                acc_nodash = acc.replace("-", "")
                p_doc = str(p_docs[idx] or "")
                raw_doc = p_doc.split("/")[-1] if "/" in p_doc else p_doc
                doc_url = self.ARCHIVE_FILE_URL.format(cik_int=cik_int, acc_nodash=acc_nodash, filename=raw_doc)

                if form in periodic_counts and periodic_counts[form] < 2:
                    periodic_counts[form] += 1
                    cat = "年报" if form in {"10-K", "20-F"} else "季报"
                    filings_rows.append(
                        {
                            "symbol": symbol,
                            "cik": cik10,
                            "form": form,
                            "filing_date": pd.Timestamp(f_date),
                            "report_date": pd.Timestamp(r_date),
                            "accession": acc,
                            "items": "",
                            "category": cat,
                            "severity": "INFO",
                            "summary": f"{form} 官方{cat}（报告期 {r_date}）",
                            "doc_url": doc_url,
                            "updated_at": now_ts,
                        }
                    )
                elif form in {"8-K", "6-K"} and f_date >= cutoff_str and eight_k_count < 8:
                    eight_k_count += 1
                    raw_items = items_col[idx] if idx < len(items_col) else ""
                    if form == "8-K":
                        cat, sev, summary = classify_8k_items(raw_items)
                        items_str = ",".join(raw_items) if isinstance(raw_items, list) else str(raw_items or "")
                        if latest_202 is None and "2.02" in items_str:
                            latest_202 = (f_date, acc_nodash, raw_doc)
                    else:
                        cat, sev, summary = ("海外重大公告", "INFO", "Form 6-K 海外发行人重大公告/业绩披露")
                        items_str = "6-K"
                    filings_rows.append(
                        {
                            "symbol": symbol,
                            "cik": cik10,
                            "form": form,
                            "filing_date": pd.Timestamp(f_date),
                            "report_date": pd.Timestamp(r_date),
                            "accession": acc,
                            "items": items_str,
                            "category": cat,
                            "severity": sev,
                            "summary": summary,
                            "doc_url": doc_url,
                            "updated_at": now_ts,
                        }
                    )
                elif form == "4" and f_date >= cutoff_str and form4_checked < max_form4:
                    form4_checked += 1
                    if raw_doc.lower().endswith(".xml"):
                        try:
                            xml_resp = self._get(client, doc_url)
                            f4_df = parse_form4_xml(
                                xml_bytes=xml_resp.content,
                                symbol=symbol,
                                cik=cik10,
                                filing_date=f_date,
                                accession=acc,
                                doc_url=doc_url,
                            )
                            if not f4_df.empty:
                                form4_frames.append(f4_df)
                        except Exception:  # noqa: BLE001
                            continue

            # Extract official Guidance / Demand / Margin snippets from latest 8-K Item 2.02 Exhibit 99.1
            if latest_202 is not None:
                rel_date, acc_nodash, prim_doc = latest_202
                try:
                    idx_url = self.ARCHIVE_INDEX_URL.format(cik_int=cik_int, acc_nodash=acc_nodash)
                    items_dir = self._get(client, idx_url).json().get("directory", {}).get("item", [])
                    htm_files = [
                        (it["name"], int(it.get("size") or 0))
                        for it in items_dir
                        if isinstance(it.get("name"), str)
                        and it["name"].lower().endswith((".htm", ".html"))
                        and "-index" not in it["name"].lower()
                        and not re.match(r"^R\d+\.htm$", it["name"], re.I)
                        and it["name"].lower() != prim_doc.lower()
                    ]
                    if htm_files:
                        # Prefer Exhibit 99.1 / press release / largest HTML exhibit
                        htm_files.sort(
                            key=lambda x: (
                                0 if ("99" in x[0].lower() or "pr" in x[0].lower() or "earn" in x[0].lower() or "release" in x[0].lower()) else 1,
                                -x[1],
                            )
                        )
                        pr_name = htm_files[0][0]
                        pr_url = self.ARCHIVE_FILE_URL.format(cik_int=cik_int, acc_nodash=acc_nodash, filename=pr_name)
                        pr_html = self._get(client, pr_url).text
                        snips = extract_press_release_snippets(pr_html)
                        release_info = {
                            "guidance": snips["guidance"],
                            "demand": snips["demand"],
                            "margin": snips["margin"],
                            "release_date": rel_date,
                            "release_url": pr_url,
                        }
                except Exception:  # noqa: BLE001
                    pass

        filings_df = pd.DataFrame(filings_rows)[SEC_FILINGS_COLUMNS] if filings_rows else pd.DataFrame(columns=SEC_FILINGS_COLUMNS)
        form4_df = pd.concat(form4_frames, ignore_index=True) if form4_frames else pd.DataFrame(columns=SEC_FORM4_COLUMNS)
        return filings_df, form4_df, release_info


def _safe_float(val: object) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


class EarningsGuidanceProvider:
    """Zero-API-key forward guidance (next quarter & full year), analyst revisions, and gross margin provider."""

    def fetch_guidance(
        self,
        symbol: str,
        provider_symbol: str | None = None,
        release_info: dict[str, str] | None = None,
    ) -> pd.DataFrame:
        t = yf.Ticker(provider_symbol or symbol)
        now_ts = pd.Timestamp(datetime.now(UTC))
        as_of = now_ts.date().isoformat()
        rel = release_info or {}

        next_q_rev_b = next_q_rev_g = fy_rev_b = fy_rev_g = next_fy_rev_g = None
        next_q_eps = fy_eps = None
        up_30d = down_30d = 0
        eps_trend_30d_pct = None
        gross_m = op_m = rev_g_latest = None
        ccy = "USD"

        try:
            rev_df = t.revenue_estimate
            if rev_df is not None and not rev_df.empty:
                if "0q" in rev_df.index:
                    v = _safe_float(rev_df.loc["0q"].get("avg"))
                    next_q_rev_b = round(v / 1e9, 2) if v is not None else None
                    next_q_rev_g = _safe_float(rev_df.loc["0q"].get("growth"))
                if "0y" in rev_df.index:
                    v = _safe_float(rev_df.loc["0y"].get("avg"))
                    fy_rev_b = round(v / 1e9, 2) if v is not None else None
                    fy_rev_g = _safe_float(rev_df.loc["0y"].get("growth"))
                if "+1y" in rev_df.index:
                    next_fy_rev_g = _safe_float(rev_df.loc["+1y"].get("growth"))
        except Exception:  # noqa: BLE001
            pass

        try:
            eps_df = t.earnings_estimate
            if eps_df is not None and not eps_df.empty:
                if "0q" in eps_df.index:
                    next_q_eps = _safe_float(eps_df.loc["0q"].get("avg"))
                if "0y" in eps_df.index:
                    fy_eps = _safe_float(eps_df.loc["0y"].get("avg"))
        except Exception:  # noqa: BLE001
            pass

        try:
            rev_cnt = t.eps_revisions
            if rev_cnt is not None and not rev_cnt.empty:
                for period in ("0q", "0y"):
                    if period in rev_cnt.index:
                        u = _safe_float(rev_cnt.loc[period].get("upLast30days")) or 0.0
                        d = _safe_float(rev_cnt.loc[period].get("downLast30days")) or 0.0
                        up_30d += int(u)
                        down_30d += int(d)
        except Exception:  # noqa: BLE001
            pass

        try:
            tr_df = t.eps_trend
            if tr_df is not None and not tr_df.empty and "0q" in tr_df.index:
                curr_e = _safe_float(tr_df.loc["0q"].get("current"))
                ago30 = _safe_float(tr_df.loc["0q"].get("30daysAgo"))
                if curr_e is not None and ago30 is not None and abs(ago30) > 1e-6:
                    eps_trend_30d_pct = round((curr_e - ago30) / abs(ago30), 4)
        except Exception:  # noqa: BLE001
            pass

        try:
            info = t.info or {}
            gross_m = _safe_float(info.get("grossMargins"))
            op_m = _safe_float(info.get("operatingMargins"))
            rev_g_latest = _safe_float(info.get("revenueGrowth"))
            ccy = str(info.get("financialCurrency") or info.get("currency") or "USD")
        except Exception:  # noqa: BLE001
            pass

        row = {
            "symbol": symbol,
            "as_of_date": pd.Timestamp(as_of),
            "currency": ccy,
            "next_q_rev_est_b": next_q_rev_b,
            "next_q_rev_growth": round(next_q_rev_g, 4) if next_q_rev_g is not None else None,
            "next_q_eps_est": round(next_q_eps, 3) if next_q_eps is not None else None,
            "fy_rev_est_b": fy_rev_b,
            "fy_rev_growth": round(fy_rev_g, 4) if fy_rev_g is not None else None,
            "fy_eps_est": round(fy_eps, 3) if fy_eps is not None else None,
            "next_fy_rev_growth": round(next_fy_rev_g, 4) if next_fy_rev_g is not None else None,
            "rev_up_30d": int(up_30d),
            "rev_down_30d": int(down_30d),
            "eps_trend_30d_pct": eps_trend_30d_pct,
            "gross_margin": round(gross_m, 4) if gross_m is not None else None,
            "operating_margin": round(op_m, 4) if op_m is not None else None,
            "rev_growth_latest": round(rev_g_latest, 4) if rev_g_latest is not None else None,
            "guidance_excerpt": rel.get("guidance", ""),
            "demand_excerpt": rel.get("demand", ""),
            "margin_excerpt": rel.get("margin", ""),
            "release_date": rel.get("release_date", ""),
            "release_url": rel.get("release_url", ""),
            "updated_at": now_ts,
        }
        return pd.DataFrame([row])[GUIDANCE_COLUMNS]
