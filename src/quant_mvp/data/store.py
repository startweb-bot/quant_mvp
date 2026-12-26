from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from quant_mvp.config import (
    EarningsCalendarConfig,
    FxPairConfig,
    InstitutionalConfig,
    InstrumentConfig,
    MacroCalendarConfig,
    RiskRadar2027Config,
    UniverseConfig,
    WatchlistConfig,
    project_root,
)
from quant_mvp.data.models import BAR_COLUMNS, FX_COLUMNS, MarketPanel
from quant_mvp.data.providers.capex_provider import CAPEX_COLUMNS, HyperscalerCapExProvider
from quant_mvp.data.providers.earnings_provider import (
    EARNINGS_COLUMNS,
    EarningsCalendarProvider,
)
from quant_mvp.data.providers.etf_holdings_provider import (
    ETF_HOLDINGS_COLUMNS,
    EtfHoldingsProvider,
)
from quant_mvp.data.providers.fred_provider import MACRO_COLUMNS, FredMacroProvider
from quant_mvp.data.providers.sec_13f_provider import FUND_13F_COLUMNS, Sec13FProvider
from quant_mvp.data.providers.sec_disclosures_provider import (
    GUIDANCE_COLUMNS,
    SEC_FILINGS_COLUMNS,
    SEC_FORM4_COLUMNS,
    EarningsGuidanceProvider,
    SecDisclosuresProvider,
)
from quant_mvp.data.providers.sentiment_provider import (
    SENTIMENT_COLUMNS,
    StockSentimentProvider,
)


def _safe_filename(symbol: str) -> str:
    return symbol.replace("/", "_").replace("=", "_")


class DuckDBStore:
    """Local Parquet + DuckDB data warehouse for cross-market bars and FX rates."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or (project_root() / "data")
        self.bars_dir = self.data_dir / "parquet" / "bars"
        self.fx_dir = self.data_dir / "parquet" / "fx"
        self.watchlist_dir = self.data_dir / "parquet" / "watchlist"
        self.macro_dir = self.data_dir / "parquet" / "macro"
        self.fund_13f_dir = self.data_dir / "parquet" / "fund_13f"
        self.etf_holdings_dir = self.data_dir / "parquet" / "etf_holdings"
        self.earnings_dir = self.data_dir / "parquet" / "earnings"
        self.sec_filings_dir = self.data_dir / "parquet" / "sec_filings"
        self.sec_form4_dir = self.data_dir / "parquet" / "sec_form4"
        self.guidance_dir = self.data_dir / "parquet" / "guidance"
        self.capex_dir = self.data_dir / "parquet" / "capex"
        self.sentiment_dir = self.data_dir / "parquet" / "sentiment"
        self.db_path = self.data_dir / "quant.duckdb"
        self.bars_dir.mkdir(parents=True, exist_ok=True)
        self.fx_dir.mkdir(parents=True, exist_ok=True)
        self.watchlist_dir.mkdir(parents=True, exist_ok=True)
        self.macro_dir.mkdir(parents=True, exist_ok=True)
        self.fund_13f_dir.mkdir(parents=True, exist_ok=True)
        self.etf_holdings_dir.mkdir(parents=True, exist_ok=True)
        self.earnings_dir.mkdir(parents=True, exist_ok=True)
        self.sec_filings_dir.mkdir(parents=True, exist_ok=True)
        self.sec_form4_dir.mkdir(parents=True, exist_ok=True)
        self.guidance_dir.mkdir(parents=True, exist_ok=True)
        self.capex_dir.mkdir(parents=True, exist_ok=True)
        self.sentiment_dir.mkdir(parents=True, exist_ok=True)

    def bar_path(self, market: str, symbol: str) -> Path:
        market_dir = self.bars_dir / market
        market_dir.mkdir(parents=True, exist_ok=True)
        return market_dir / f"{_safe_filename(symbol)}.parquet"

    def fx_path(self, symbol: str) -> Path:
        return self.fx_dir / f"{_safe_filename(symbol)}.parquet"

    def macro_path(self, series_id: str) -> Path:
        return self.macro_dir / f"{_safe_filename(series_id)}.parquet"

    def fund_13f_path(self, fund_id: str) -> Path:
        return self.fund_13f_dir / f"{_safe_filename(fund_id)}.parquet"

    def etf_holdings_path(self, etf_symbol: str) -> Path:
        return self.etf_holdings_dir / f"{_safe_filename(etf_symbol)}.parquet"

    def earnings_path(self, symbol: str) -> Path:
        return self.earnings_dir / f"{_safe_filename(symbol)}.parquet"

    def sec_filings_path(self, symbol: str) -> Path:
        return self.sec_filings_dir / f"{_safe_filename(symbol)}.parquet"

    def sec_form4_path(self, symbol: str) -> Path:
        return self.sec_form4_dir / f"{_safe_filename(symbol)}.parquet"

    def guidance_path(self, symbol: str) -> Path:
        return self.guidance_dir / f"{_safe_filename(symbol)}.parquet"

    def capex_path(self, symbol: str) -> Path:
        return self.capex_dir / f"{_safe_filename(symbol)}.parquet"

    def sentiment_path(self, symbol: str) -> Path:
        return self.sentiment_dir / f"{_safe_filename(symbol)}.parquet"

    def upsert_stock_sentiment(self, symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.sentiment_path(symbol)
        incoming = df[SENTIMENT_COLUMNS].copy()
        incoming["snapshot_date"] = pd.to_datetime(incoming["snapshot_date"])
        incoming["updated_at"] = pd.to_datetime(incoming["updated_at"], utc=True)
        for col in [
            "short_pct_float",
            "short_ratio_dtc",
            "shares_short",
            "shares_short_prior",
            "short_change_mom_pct",
            "put_call_oi_ratio",
            "put_call_vol_ratio",
            "opt_bull_pct",
            "opt_bear_pct",
            "anl_bull_0m",
            "anl_hold_0m",
            "anl_bear_0m",
            "anl_bull_1m",
            "anl_bear_1m",
            "anl_bull_2m",
            "anl_bear_2m",
            "anl_bull_3m",
            "anl_bear_3m",
            "anl_bull_chg_1m",
            "anl_bear_chg_1m",
            "anl_bull_chg_3m",
            "anl_bear_chg_3m",
        ]:
            incoming[col] = pd.to_numeric(incoming[col], errors="coerce").astype("float64")
        if path.exists():
            existing = pd.read_parquet(path)
            existing["snapshot_date"] = pd.to_datetime(existing["snapshot_date"])
            existing["updated_at"] = pd.to_datetime(existing["updated_at"], utc=True)
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming
        merged = (
            merged.sort_values(["snapshot_date", "updated_at"])
            .drop_duplicates(subset=["symbol", "snapshot_date"], keep="last")
            .sort_values("snapshot_date", ascending=False)
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def read_stock_sentiment(self, symbols: list[str] | None = None) -> pd.DataFrame:
        files = sorted(self.sentiment_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=SENTIMENT_COLUMNS)
        glob_s = str(self.sentiment_dir / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if symbols:
            placeholders = ", ".join(["?"] * len(symbols))
            clauses.append(f"symbol IN ({placeholders})")
            params.extend(symbols)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM read_parquet('{glob_s}', union_by_name=true){where_sql} ORDER BY symbol, snapshot_date DESC"
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
            df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True)
        return df

    def upsert_capex(self, symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.capex_path(symbol)
        incoming = df[CAPEX_COLUMNS].copy()
        incoming["quarter_end"] = pd.to_datetime(incoming["quarter_end"])
        incoming["updated_at"] = pd.to_datetime(incoming["updated_at"], utc=True)
        if path.exists():
            existing = pd.read_parquet(path)
            existing["quarter_end"] = pd.to_datetime(existing["quarter_end"])
            existing["updated_at"] = pd.to_datetime(existing["updated_at"], utc=True)
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming
        merged = (
            merged.sort_values(["quarter_end", "updated_at"])
            .drop_duplicates(subset=["symbol", "quarter_end"], keep="last")
            .sort_values("quarter_end", ascending=False)
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def read_capex(self, symbols: list[str] | None = None) -> pd.DataFrame:
        files = sorted(self.capex_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=CAPEX_COLUMNS)
        glob_s = str(self.capex_dir / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if symbols:
            placeholders = ", ".join(["?"] * len(symbols))
            clauses.append(f"symbol IN ({placeholders})")
            params.extend(symbols)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM read_parquet('{glob_s}', union_by_name=true){where_sql} ORDER BY symbol, quarter_end DESC"
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["quarter_end"] = pd.to_datetime(df["quarter_end"])
            df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True)
        return df

    def upsert_sec_filings(self, symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.sec_filings_path(symbol)
        incoming = df[SEC_FILINGS_COLUMNS].copy()
        incoming["filing_date"] = pd.to_datetime(incoming["filing_date"])
        incoming["report_date"] = pd.to_datetime(incoming["report_date"])
        incoming["updated_at"] = pd.to_datetime(incoming["updated_at"], utc=True)
        if path.exists():
            existing = pd.read_parquet(path)
            existing["filing_date"] = pd.to_datetime(existing["filing_date"])
            existing["report_date"] = pd.to_datetime(existing["report_date"])
            existing["updated_at"] = pd.to_datetime(existing["updated_at"], utc=True)
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming
        merged = (
            merged.sort_values(["filing_date", "updated_at"])
            .drop_duplicates(subset=["symbol", "accession", "form"], keep="last")
            .sort_values("filing_date", ascending=False)
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def read_sec_filings(self, symbols: list[str] | None = None) -> pd.DataFrame:
        files = sorted(self.sec_filings_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=SEC_FILINGS_COLUMNS)
        glob_s = str(self.sec_filings_dir / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if symbols:
            placeholders = ", ".join(["?"] * len(symbols))
            clauses.append(f"symbol IN ({placeholders})")
            params.extend(symbols)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM read_parquet('{glob_s}'){where_sql} ORDER BY filing_date DESC, symbol"
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["filing_date"] = pd.to_datetime(df["filing_date"])
            df["report_date"] = pd.to_datetime(df["report_date"])
            df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True)
        return df

    def upsert_sec_form4(self, symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.sec_form4_path(symbol)
        incoming = df[SEC_FORM4_COLUMNS].copy()
        incoming["filing_date"] = pd.to_datetime(incoming["filing_date"])
        incoming["trade_date"] = pd.to_datetime(incoming["trade_date"])
        incoming["updated_at"] = pd.to_datetime(incoming["updated_at"], utc=True)
        if path.exists():
            existing = pd.read_parquet(path)
            existing["filing_date"] = pd.to_datetime(existing["filing_date"])
            existing["trade_date"] = pd.to_datetime(existing["trade_date"])
            existing["updated_at"] = pd.to_datetime(existing["updated_at"], utc=True)
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming
        merged = (
            merged.sort_values(["trade_date", "updated_at"])
            .drop_duplicates(subset=["symbol", "accession", "trade_date", "tx_code"], keep="last")
            .sort_values("trade_date", ascending=False)
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def read_sec_form4(self, symbols: list[str] | None = None) -> pd.DataFrame:
        files = sorted(self.sec_form4_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=SEC_FORM4_COLUMNS)
        glob_s = str(self.sec_form4_dir / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if symbols:
            placeholders = ", ".join(["?"] * len(symbols))
            clauses.append(f"symbol IN ({placeholders})")
            params.extend(symbols)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM read_parquet('{glob_s}'){where_sql} ORDER BY trade_date DESC, value_usd DESC"
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["filing_date"] = pd.to_datetime(df["filing_date"])
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True)
        return df

    def upsert_guidance(self, symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.guidance_path(symbol)
        incoming = df[GUIDANCE_COLUMNS].copy()
        incoming["as_of_date"] = pd.to_datetime(incoming["as_of_date"])
        incoming["updated_at"] = pd.to_datetime(incoming["updated_at"], utc=True)
        if path.exists():
            existing = pd.read_parquet(path)
            existing["as_of_date"] = pd.to_datetime(existing["as_of_date"])
            existing["updated_at"] = pd.to_datetime(existing["updated_at"], utc=True)
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming
        merged = (
            merged.sort_values(["as_of_date", "updated_at"])
            .drop_duplicates(subset=["symbol", "as_of_date"], keep="last")
            .sort_values("as_of_date", ascending=False)
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def read_guidance(self, symbols: list[str] | None = None) -> pd.DataFrame:
        files = sorted(self.guidance_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=GUIDANCE_COLUMNS)
        glob_s = str(self.guidance_dir / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if symbols:
            placeholders = ", ".join(["?"] * len(symbols))
            clauses.append(f"symbol IN ({placeholders})")
            params.extend(symbols)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM read_parquet('{glob_s}', union_by_name=true){where_sql} ORDER BY as_of_date DESC, symbol"
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["as_of_date"] = pd.to_datetime(df["as_of_date"])
            df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True)
        return df

    def upsert_earnings(self, symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.earnings_path(symbol)
        incoming = df[EARNINGS_COLUMNS].copy()
        incoming["earnings_date"] = pd.to_datetime(incoming["earnings_date"])
        incoming["updated_at"] = pd.to_datetime(incoming["updated_at"], utc=True)

        if path.exists():
            existing = pd.read_parquet(path)
            existing["earnings_date"] = pd.to_datetime(existing["earnings_date"])
            existing["updated_at"] = pd.to_datetime(existing["updated_at"], utc=True)
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming

        merged = (
            merged.sort_values(["earnings_date", "updated_at"])
            .drop_duplicates(subset=["symbol", "earnings_date"], keep="last")
            .sort_values("earnings_date", ascending=False)
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def read_earnings(self, symbols: list[str] | None = None) -> pd.DataFrame:
        files = sorted(self.earnings_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=EARNINGS_COLUMNS)
        er_glob = str(self.earnings_dir / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if symbols:
            placeholders = ", ".join(["?"] * len(symbols))
            clauses.append(f"symbol IN ({placeholders})")
            params.extend(symbols)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM read_parquet('{er_glob}', union_by_name=true){where_sql} ORDER BY symbol, earnings_date DESC"
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["earnings_date"] = pd.to_datetime(df["earnings_date"])
            df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True)
        return df

    def upsert_fund_13f(self, fund_id: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.fund_13f_path(fund_id)
        incoming = df[FUND_13F_COLUMNS].copy()
        incoming["report_date"] = pd.to_datetime(incoming["report_date"])
        incoming["filing_date"] = pd.to_datetime(incoming["filing_date"])

        if path.exists():
            existing = pd.read_parquet(path)
            existing["report_date"] = pd.to_datetime(existing["report_date"])
            existing["filing_date"] = pd.to_datetime(existing["filing_date"])
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming

        merged = (
            merged.sort_values(["report_date", "filing_date", "value_usd"])
            .drop_duplicates(subset=["fund_id", "report_date", "cusip", "put_call"], keep="last")
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def read_fund_13f(self, fund_ids: list[str] | None = None) -> pd.DataFrame:
        files = sorted(self.fund_13f_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=FUND_13F_COLUMNS)
        f_glob = str(self.fund_13f_dir / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if fund_ids:
            placeholders = ", ".join(["?"] * len(fund_ids))
            clauses.append(f"fund_id IN ({placeholders})")
            params.extend(fund_ids)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM read_parquet('{f_glob}'){where_sql} "
            "ORDER BY fund_id, report_date DESC, value_usd DESC"
        )
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["report_date"] = pd.to_datetime(df["report_date"])
            df["filing_date"] = pd.to_datetime(df["filing_date"])
        return df

    def upsert_etf_holdings(self, etf_symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.etf_holdings_path(etf_symbol)
        incoming = df[ETF_HOLDINGS_COLUMNS].copy()
        incoming["snapshot_date"] = pd.to_datetime(incoming["snapshot_date"])

        if path.exists():
            existing = pd.read_parquet(path)
            existing["snapshot_date"] = pd.to_datetime(existing["snapshot_date"])
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming

        merged = (
            merged.sort_values(["snapshot_date", "rank"])
            .drop_duplicates(subset=["etf_symbol", "snapshot_date", "holding_symbol"], keep="last")
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def read_etf_holdings(self, etf_symbols: list[str] | None = None) -> pd.DataFrame:
        files = sorted(self.etf_holdings_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=ETF_HOLDINGS_COLUMNS)
        e_glob = str(self.etf_holdings_dir / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if etf_symbols:
            placeholders = ", ".join(["?"] * len(etf_symbols))
            clauses.append(f"etf_symbol IN ({placeholders})")
            params.extend(etf_symbols)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM read_parquet('{e_glob}'){where_sql} "
            "ORDER BY etf_symbol, snapshot_date DESC, rank ASC"
        )
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
        return df

    def upsert_macro_series(self, series_id: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.macro_path(series_id)
        incoming = df[MACRO_COLUMNS].copy()
        incoming["obs_date"] = pd.to_datetime(incoming["obs_date"])

        if path.exists():
            existing = pd.read_parquet(path)
            existing["obs_date"] = pd.to_datetime(existing["obs_date"])
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming

        merged = (
            merged.sort_values("obs_date")
            .drop_duplicates(subset=["series_id", "obs_date"], keep="last")
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def read_macro_series(
        self,
        series_ids: list[str] | None = None,
        start_date: date | None = None,
    ) -> pd.DataFrame:
        files = sorted(self.macro_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=MACRO_COLUMNS)

        m_glob = str(self.macro_dir / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if series_ids:
            placeholders = ", ".join(["?"] * len(series_ids))
            clauses.append(f"series_id IN ({placeholders})")
            params.extend(series_ids)
        if start_date:
            clauses.append("obs_date >= ?")
            params.append(pd.Timestamp(start_date))
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM read_parquet('{m_glob}'){where_sql} ORDER BY obs_date, series_id"
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["obs_date"] = pd.to_datetime(df["obs_date"])
        return df

    def watchlist_path(self, market: str, symbol: str) -> Path:
        market_dir = self.watchlist_dir / market
        market_dir.mkdir(parents=True, exist_ok=True)
        return market_dir / f"{_safe_filename(symbol)}.parquet"

    def latest_watchlist_date(self, market: str, symbol: str) -> date | None:
        path = self.watchlist_path(market, symbol)
        if not path.exists():
            return None
        df = pd.read_parquet(path, columns=["trade_date"])
        if df.empty:
            return None
        return pd.to_datetime(df["trade_date"]).max().date()

    def upsert_watchlist_bars(self, market: str, symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.watchlist_path(market, symbol)
        incoming = df[BAR_COLUMNS].copy()
        incoming["trade_date"] = pd.to_datetime(incoming["trade_date"])
        incoming["close_utc"] = pd.to_datetime(incoming["close_utc"], utc=True)

        if path.exists():
            existing = pd.read_parquet(path)
            existing["trade_date"] = pd.to_datetime(existing["trade_date"])
            existing["close_utc"] = pd.to_datetime(existing["close_utc"], utc=True)
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming

        merged = (
            merged.sort_values("trade_date")
            .drop_duplicates(subset=["symbol", "trade_date"], keep="last")
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def read_watchlist_bars(
        self,
        symbols: list[str] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        files = sorted(self.watchlist_dir.glob("*/*.parquet"))
        if not files:
            return pd.DataFrame(columns=BAR_COLUMNS)

        w_glob = str(self.watchlist_dir / "*" / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if symbols:
            placeholders = ", ".join(["?"] * len(symbols))
            clauses.append(f"symbol IN ({placeholders})")
            params.extend(symbols)
        if start_date:
            clauses.append("trade_date >= ?")
            params.append(pd.Timestamp(start_date))
        if end_date:
            clauses.append("trade_date <= ?")
            params.append(pd.Timestamp(end_date))

        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM read_parquet('{w_glob}'){where_sql} ORDER BY trade_date, symbol"
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            df["close_utc"] = pd.to_datetime(df["close_utc"], utc=True)
        return df

    def latest_bar_date(self, market: str, symbol: str) -> date | None:
        path = self.bar_path(market, symbol)
        if not path.exists():
            return None
        df = pd.read_parquet(path, columns=["trade_date"])
        if df.empty:
            return None
        return pd.to_datetime(df["trade_date"]).max().date()

    def latest_fx_date(self, symbol: str) -> date | None:
        path = self.fx_path(symbol)
        if not path.exists():
            return None
        df = pd.read_parquet(path, columns=["trade_date"])
        if df.empty:
            return None
        return pd.to_datetime(df["trade_date"]).max().date()

    def upsert_bars(self, market: str, symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.bar_path(market, symbol)
        incoming = df[BAR_COLUMNS].copy()
        incoming["trade_date"] = pd.to_datetime(incoming["trade_date"])
        incoming["close_utc"] = pd.to_datetime(incoming["close_utc"], utc=True)

        if path.exists():
            existing = pd.read_parquet(path)
            existing["trade_date"] = pd.to_datetime(existing["trade_date"])
            existing["close_utc"] = pd.to_datetime(existing["close_utc"], utc=True)
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming

        merged = (
            merged.sort_values("trade_date")
            .drop_duplicates(subset=["symbol", "trade_date"], keep="last")
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def upsert_fx(self, symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        path = self.fx_path(symbol)
        incoming = df[FX_COLUMNS].copy()
        incoming["trade_date"] = pd.to_datetime(incoming["trade_date"])
        incoming["close_utc"] = pd.to_datetime(incoming["close_utc"], utc=True)

        if path.exists():
            existing = pd.read_parquet(path)
            existing["trade_date"] = pd.to_datetime(existing["trade_date"])
            existing["close_utc"] = pd.to_datetime(existing["close_utc"], utc=True)
            merged = pd.concat([existing, incoming], ignore_index=True)
        else:
            merged = incoming

        merged = (
            merged.sort_values("trade_date")
            .drop_duplicates(subset=["symbol", "trade_date"], keep="last")
            .reset_index(drop=True)
        )
        tmp_path = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        return len(merged)

    def refresh_views(self) -> None:
        """Register DuckDB views over Parquet files for ad-hoc SQL exploration."""
        bar_files = list(self.bars_dir.glob("*/*.parquet"))
        fx_files = list(self.fx_dir.glob("*.parquet"))
        watch_files = list(self.watchlist_dir.glob("*/*.parquet"))
        macro_files = list(self.macro_dir.glob("*.parquet"))
        fund_13f_files = list(self.fund_13f_dir.glob("*.parquet"))
        etf_hold_files = list(self.etf_holdings_dir.glob("*.parquet"))
        earnings_files = list(self.earnings_dir.glob("*.parquet"))
        sec_fil_files = list(self.sec_filings_dir.glob("*.parquet"))
        sec_f4_files = list(self.sec_form4_dir.glob("*.parquet"))
        guid_files = list(self.guidance_dir.glob("*.parquet"))
        capex_files = list(self.capex_dir.glob("*.parquet"))
        sent_files = list(self.sentiment_dir.glob("*.parquet"))
        with duckdb.connect(str(self.db_path)) as conn:
            if bar_files:
                bar_glob = str(self.bars_dir / "*" / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_bars AS SELECT * FROM read_parquet('{bar_glob}')"
                )
            if fx_files:
                fx_glob = str(self.fx_dir / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_fx AS SELECT * FROM read_parquet('{fx_glob}')"
                )
            if watch_files:
                w_glob = str(self.watchlist_dir / "*" / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_watchlist AS SELECT * FROM read_parquet('{w_glob}')"
                )
            if macro_files:
                m_glob = str(self.macro_dir / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_macro AS SELECT * FROM read_parquet('{m_glob}')"
                )
            if fund_13f_files:
                f_glob = str(self.fund_13f_dir / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_fund_13f AS SELECT * FROM read_parquet('{f_glob}')"
                )
            if etf_hold_files:
                e_glob = str(self.etf_holdings_dir / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_etf_holdings AS SELECT * FROM read_parquet('{e_glob}')"
                )
            if earnings_files:
                er_glob = str(self.earnings_dir / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_earnings AS SELECT * FROM read_parquet('{er_glob}', union_by_name=true)"
                )
            if sec_fil_files:
                sf_glob = str(self.sec_filings_dir / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_sec_filings AS SELECT * FROM read_parquet('{sf_glob}', union_by_name=true)"
                )
            if sec_f4_files:
                f4_glob = str(self.sec_form4_dir / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_sec_form4 AS SELECT * FROM read_parquet('{f4_glob}', union_by_name=true)"
                )
            if guid_files:
                g_glob = str(self.guidance_dir / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_guidance AS SELECT * FROM read_parquet('{g_glob}', union_by_name=true)"
                )
            if capex_files:
                c_glob = str(self.capex_dir / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_capex AS SELECT * FROM read_parquet('{c_glob}', union_by_name=true)"
                )
            if sent_files:
                s_glob = str(self.sentiment_dir / "*.parquet").replace("'", "''")
                conn.execute(
                    f"CREATE OR REPLACE VIEW v_stock_sentiment AS SELECT * FROM read_parquet('{s_glob}', union_by_name=true)"
                )

    def read_all_bars(
        self,
        symbols: list[str] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        bar_files = sorted(self.bars_dir.glob("*/*.parquet"))
        if not bar_files:
            return pd.DataFrame(columns=BAR_COLUMNS)

        bar_glob = str(self.bars_dir / "*" / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if symbols:
            placeholders = ", ".join(["?"] * len(symbols))
            clauses.append(f"symbol IN ({placeholders})")
            params.extend(symbols)
        if start_date:
            clauses.append("trade_date >= ?")
            params.append(pd.Timestamp(start_date))
        if end_date:
            clauses.append("trade_date <= ?")
            params.append(pd.Timestamp(end_date))

        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM read_parquet('{bar_glob}'){where_sql} ORDER BY trade_date, symbol"
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            df["close_utc"] = pd.to_datetime(df["close_utc"], utc=True)
        return df

    def read_all_fx(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        fx_files = sorted(self.fx_dir.glob("*.parquet"))
        if not fx_files:
            return pd.DataFrame(columns=FX_COLUMNS)

        fx_glob = str(self.fx_dir / "*.parquet").replace("'", "''")
        clauses: list[str] = []
        params: list[object] = []
        if start_date:
            clauses.append("trade_date >= ?")
            params.append(pd.Timestamp(start_date))
        if end_date:
            clauses.append("trade_date <= ?")
            params.append(pd.Timestamp(end_date))

        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM read_parquet('{fx_glob}'){where_sql} ORDER BY trade_date, symbol"
        with duckdb.connect(str(self.db_path)) as conn:
            df = conn.execute(sql, params).df()
        if not df.empty:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            df["close_utc"] = pd.to_datetime(df["close_utc"], utc=True)
        return df

    def load_panel(
        self,
        universe: UniverseConfig,
        base_currency: str = "CNY",
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> MarketPanel:
        symbols = [inst.symbol for inst in universe.instruments]
        bars = self.read_all_bars(symbols=symbols, start_date=start_date, end_date=end_date)
        if bars.empty:
            raise RuntimeError("No market bars found in local store. Run `quant sync` first.")

        fx_df = self.read_all_fx(start_date=start_date, end_date=end_date)

        # Build unified trading calendar across all markets
        all_dates = pd.DatetimeIndex(sorted(bars["trade_date"].unique()))
        available_symbols = [s for s in symbols if s in set(bars["symbol"].unique())]

        raw_close_piv = bars.pivot(index="trade_date", columns="symbol", values="close").reindex(
            index=all_dates, columns=available_symbols
        )
        raw_open_piv = bars.pivot(index="trade_date", columns="symbol", values="open").reindex(
            index=all_dates, columns=available_symbols
        )
        adj_close_piv = bars.pivot(
            index="trade_date", columns="symbol", values="adj_close"
        ).reindex(index=all_dates, columns=available_symbols)
        adj_factor_piv = bars.pivot(
            index="trade_date", columns="symbol", values="adj_factor"
        ).reindex(index=all_dates, columns=available_symbols)
        close_utc_piv = bars.pivot(
            index="trade_date", columns="symbol", values="close_utc"
        ).reindex(index=all_dates, columns=available_symbols)

        tradable = raw_close_piv.notna() & raw_open_piv.notna()
        adj_open_piv = raw_open_piv * adj_factor_piv

        adj_close_ffill = adj_close_piv.ffill()
        raw_close_ffill = raw_close_piv.ffill()
        adj_factor_ffill = adj_factor_piv.ffill()

        currencies = {inst.symbol: inst.currency for inst in universe.instruments if inst.symbol in available_symbols}
        markets = {inst.symbol: inst.market for inst in universe.instruments if inst.symbol in available_symbols}
        needed_ccys = sorted(set(currencies.values()) | {base_currency})

        fx_to_base, fx_close_utc = self._build_fx_tables(
            fx_df=fx_df,
            all_dates=all_dates,
            needed_ccys=needed_ccys,
            base_currency=base_currency,
        )

        adj_close_base = pd.DataFrame(index=all_dates, columns=available_symbols, dtype=float)
        adj_open_base = pd.DataFrame(index=all_dates, columns=available_symbols, dtype=float)
        for sym in available_symbols:
            ccy = currencies[sym]
            fx_series = fx_to_base[ccy]
            adj_close_base[sym] = adj_close_ffill[sym] * fx_series
            adj_open_base[sym] = adj_open_piv[sym] * fx_series

        return MarketPanel(
            adj_close=adj_close_ffill,
            adj_open=adj_open_piv,
            raw_open=raw_open_piv,
            raw_close=raw_close_ffill,
            adj_factor=adj_factor_ffill,
            close_utc=close_utc_piv,
            tradable=tradable,
            fx_to_base=fx_to_base,
            fx_close_utc=fx_close_utc,
            adj_close_base=adj_close_base,
            adj_open_base=adj_open_base,
            currencies=currencies,
            markets=markets,
            base_currency=base_currency,
        )

    def _build_fx_tables(
        self,
        fx_df: pd.DataFrame,
        all_dates: pd.DatetimeIndex,
        needed_ccys: list[str],
        base_currency: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        fx_to_base = pd.DataFrame(index=all_dates, columns=needed_ccys, dtype=float)
        fx_close_utc = pd.DataFrame(index=all_dates, columns=needed_ccys, dtype="datetime64[ns, UTC]")
        fx_to_base[base_currency] = 1.0

        pair_rates: dict[tuple[str, str], pd.Series] = {}
        pair_utc: dict[tuple[str, str], pd.Series] = {}

        if not fx_df.empty:
            for (b_ccy, q_ccy), grp in fx_df.groupby(["base_currency", "quote_currency"]):
                s_rate = (
                    grp.drop_duplicates("trade_date", keep="last")
                    .set_index("trade_date")["rate"]
                    .reindex(all_dates)
                )
                s_utc = (
                    grp.drop_duplicates("trade_date", keep="last")
                    .set_index("trade_date")["close_utc"]
                    .reindex(all_dates)
                )
                pair_rates[(str(b_ccy), str(q_ccy))] = s_rate
                pair_utc[(str(b_ccy), str(q_ccy))] = s_utc
                pair_rates[(str(q_ccy), str(b_ccy))] = 1.0 / s_rate
                pair_utc[(str(q_ccy), str(b_ccy))] = s_utc

        for ccy in needed_ccys:
            if ccy == base_currency:
                continue
            if (ccy, base_currency) in pair_rates:
                fx_to_base[ccy] = pair_rates[(ccy, base_currency)]
                fx_close_utc[ccy] = pair_utc[(ccy, base_currency)]
            elif (ccy, "USD") in pair_rates and ("USD", base_currency) in pair_rates:
                fx_to_base[ccy] = pair_rates[(ccy, "USD")] * pair_rates[("USD", base_currency)]
                fx_close_utc[ccy] = pair_utc[("USD", base_currency)]
            else:
                # Graceful fallback if FX was not yet synced (e.g., single-currency test)
                fx_to_base[ccy] = 1.0

        fx_to_base = fx_to_base.ffill().bfill().fillna(1.0)
        return fx_to_base, fx_close_utc


def compute_incremental_start(
    latest_existing: date | None,
    requested_start: date,
    overlap_days: int = 5,
) -> date:
    if latest_existing is None:
        return requested_start
    return max(requested_start, latest_existing - timedelta(days=overlap_days))


def sync_universe(
    store: DuckDBStore,
    universe: UniverseConfig,
    providers: dict[str, object],
    start_date: date,
    end_date: date,
    full_refresh: bool = False,
) -> dict[str, str]:
    """Incrementally sync all instruments and FX pairs into the local DuckDB/Parquet store."""
    results: dict[str, str] = {}

    for inst in universe.instruments:
        provider = providers[inst.provider]
        latest = None if full_refresh else store.latest_bar_date(inst.market, inst.symbol)
        fetch_start = compute_incremental_start(latest, start_date)
        if fetch_start > end_date:
            results[inst.symbol] = "up-to-date"
            continue
        try:
            df = provider.fetch_bars(inst, fetch_start, end_date)  # type: ignore[attr-defined]
            total = store.upsert_bars(inst.market, inst.symbol, df)
            results[inst.symbol] = f"ok ({len(df)} fetched, {total} total)"
        except Exception as exc:  # noqa: BLE001
            results[inst.symbol] = f"ERROR: {exc}"

    for pair in universe.fx_pairs:
        provider = providers[pair.provider]
        latest = None if full_refresh else store.latest_fx_date(pair.symbol)
        fetch_start = compute_incremental_start(latest, start_date)
        if fetch_start > end_date:
            results[pair.symbol] = "up-to-date"
            continue
        try:
            df = provider.fetch_fx(pair, fetch_start, end_date)  # type: ignore[attr-defined]
            total = store.upsert_fx(pair.symbol, df)
            results[pair.symbol] = f"ok ({len(df)} fetched, {total} total)"
        except Exception as exc:  # noqa: BLE001
            results[pair.symbol] = f"ERROR: {exc}"

    store.refresh_views()
    return results


def sync_macro_series(
    store: DuckDBStore,
    macro_calendar: MacroCalendarConfig,
    start_date: date = date(2016, 1, 1),
    provider: FredMacroProvider | None = None,
) -> dict[str, str]:
    """Fetch official FRED economic & policy series into local DuckDB/Parquet store."""
    fred = provider or FredMacroProvider()
    results: dict[str, str] = {}
    for item in macro_calendar.fred_series:
        try:
            df = fred.fetch_series(item.series_id, start_date=start_date)
            total = store.upsert_macro_series(item.series_id, df)
            results[item.series_id] = f"ok ({len(df)} fetched, {total} total)"
        except Exception as exc:  # noqa: BLE001
            results[item.series_id] = f"ERROR: {exc}"
    store.refresh_views()
    return results


def sync_watchlist(
    store: DuckDBStore,
    watchlist: WatchlistConfig,
    providers: dict[str, object],
    start_date: date,
    end_date: date,
    markets: set[str] | None = None,
    full_refresh: bool = False,
) -> dict[str, str]:
    """Incrementally sync US/HK watchlist indices, macro barometers, sector ETFs, and leaders."""
    results: dict[str, str] = {}
    items = watchlist.filter_markets(markets)

    for item in items:
        inst = item.to_instrument()
        provider = providers[item.provider]
        latest = None if full_refresh else store.latest_watchlist_date(item.market, item.symbol)
        fetch_start = compute_incremental_start(latest, start_date)
        if fetch_start > end_date:
            results[item.symbol] = "up-to-date"
            continue
        try:
            df = provider.fetch_bars(inst, fetch_start, end_date)  # type: ignore[attr-defined]
            total = store.upsert_watchlist_bars(item.market, item.symbol, df)
            results[item.symbol] = f"ok ({len(df)} fetched, {total} total)"
        except Exception as exc:  # noqa: BLE001
            results[item.symbol] = f"ERROR: {exc}"

    store.refresh_views()
    return results


def sync_institutional_holdings(
    store: DuckDBStore,
    inst_cfg: InstitutionalConfig,
    num_quarters: int = 2,
    sync_13f: bool = True,
    sync_etfs: bool = True,
    sec_provider: Sec13FProvider | None = None,
    etf_provider: EtfHoldingsProvider | None = None,
) -> dict[str, str]:
    """Sync SEC 13F institutional filings and popular ETF holdings snapshots into DuckDB."""
    results: dict[str, str] = {}

    if sync_13f:
        sec = sec_provider or Sec13FProvider(user_agent=inst_cfg.sec_user_agent)
        for fund in inst_cfg.funds:
            try:
                df = sec.fetch_recent_filings(
                    fund_id=fund.fund_id,
                    fund_name=fund.name,
                    cik=fund.cik,
                    num_quarters=num_quarters,
                )
                total = store.upsert_fund_13f(fund.fund_id, df)
                n_q = int(df["report_date"].nunique()) if not df.empty else 0
                results[f"13F:{fund.fund_id}"] = f"ok ({n_q}q, {len(df)} rows, {total} total)"
            except Exception as exc:  # noqa: BLE001
                results[f"13F:{fund.fund_id}"] = f"ERROR: {exc}"

    if sync_etfs:
        etf_prov = etf_provider or EtfHoldingsProvider()
        for etf in inst_cfg.etfs:
            try:
                df = etf_prov.fetch_snapshot(
                    etf_symbol=etf.symbol,
                    provider_symbol=etf.provider_symbol,
                )
                total = store.upsert_etf_holdings(etf.symbol, df)
                results[f"ETF:{etf.symbol}"] = f"ok ({len(df)} holdings, {total} total)"
            except Exception as exc:  # noqa: BLE001
                results[f"ETF:{etf.symbol}"] = f"ERROR: {exc}"

    store.refresh_views()
    return results


def sync_earnings_calendar(
    store: DuckDBStore,
    earnings_cfg: EarningsCalendarConfig,
    provider: EarningsCalendarProvider | None = None,
) -> dict[str, str]:
    """Fetch upcoming & historical earnings dates and EPS estimates for priority stocks."""
    prov = provider or EarningsCalendarProvider()
    results: dict[str, str] = {}
    for stock in earnings_cfg.focus_stocks:
        try:
            df = prov.fetch_stock_earnings(
                symbol=stock.symbol,
                provider_symbol=stock.provider_symbol,
            )
            total = store.upsert_earnings(stock.symbol, df)
            results[stock.symbol] = f"ok ({len(df)} dates, {total} total)"
        except Exception as exc:  # noqa: BLE001
            results[stock.symbol] = f"ERROR: {exc}"
    store.refresh_views()
    return results


def sync_sec_disclosures_and_guidance(
    store: DuckDBStore,
    earnings_cfg: EarningsCalendarConfig,
    sec_user_agent: str = "QuantMVP/1.0 (quant-research@example.com)",
    sec_provider: SecDisclosuresProvider | None = None,
    guidance_provider: EarningsGuidanceProvider | None = None,
) -> dict[str, str]:
    """Sync SEC 10-K/10-Q/8-K/Form 4 filings and forward guidance + gross margin for focus stocks."""
    sec_prov = sec_provider or SecDisclosuresProvider(user_agent=sec_user_agent)
    guid_prov = guidance_provider or EarningsGuidanceProvider()
    results: dict[str, str] = {}

    for stock in earnings_cfg.focus_stocks:
        rel_info: dict[str, str] = {}
        sec_msg = ""
        if stock.cik:
            try:
                f_df, f4_df, rel_info = sec_prov.fetch_company_disclosures(
                    symbol=stock.symbol,
                    cik=stock.cik,
                )
                n_fil = store.upsert_sec_filings(stock.symbol, f_df)
                n_f4 = store.upsert_sec_form4(stock.symbol, f4_df)
                sec_msg = f"SEC({len(f_df)} fil/{n_fil}, {len(f4_df)} f4/{n_f4})"
            except Exception as exc:  # noqa: BLE001
                sec_msg = f"SEC_ERR({exc})"

        try:
            g_df = guid_prov.fetch_guidance(
                symbol=stock.symbol,
                provider_symbol=stock.provider_symbol,
                release_info=rel_info,
            )
            store.upsert_guidance(stock.symbol, g_df)
            results[stock.symbol] = f"ok {sec_msg} + Guidance".strip()
        except Exception as exc:  # noqa: BLE001
            results[stock.symbol] = f"ERROR: {sec_msg} | Guidance({exc})"

    store.refresh_views()
    return results


def sync_hyperscaler_capex(
    store: DuckDBStore,
    radar_cfg: RiskRadar2027Config,
    provider: HyperscalerCapExProvider | None = None,
) -> dict[str, str]:
    """Fetch quarterly Capital Expenditure for cloud hyperscalers into DuckDB."""
    prov = provider or HyperscalerCapExProvider()
    results: dict[str, str] = {}
    for hs in radar_cfg.hyperscalers:
        try:
            df = prov.fetch_quarterly_capex(hs.symbol)
            total = store.upsert_capex(hs.symbol, df)
            results[hs.symbol] = f"ok ({len(df)}q, {total} total)"
        except Exception as exc:  # noqa: BLE001
            results[hs.symbol] = f"ERROR: {exc}"
    store.refresh_views()
    return results


def sync_stock_sentiment(
    store: DuckDBStore,
    inst_cfg: InstitutionalConfig,
    provider: StockSentimentProvider | None = None,
) -> dict[str, str]:
    """Fetch short interest, options Put/Call bull-bear ratio, and 4M rating trend snapshots."""
    prov = provider or StockSentimentProvider()
    results: dict[str, str] = {}
    for st in inst_cfg.sentiment_stocks:
        try:
            df = prov.fetch_snapshot(symbol=st.symbol, market=st.market)
            total = store.upsert_stock_sentiment(st.symbol, df)
            results[st.symbol] = f"ok ({total} snapshots)"
        except Exception as exc:  # noqa: BLE001
            results[st.symbol] = f"ERROR: {exc}"
    store.refresh_views()
    return results


def build_default_providers() -> dict[str, object]:
    from quant_mvp.data.providers.akshare_provider import AKShareProvider
    from quant_mvp.data.providers.futu_provider import FutuProvider
    from quant_mvp.data.providers.yfinance_provider import YFinanceProvider

    return {
        "yfinance": YFinanceProvider(),
        "akshare": AKShareProvider(),
        "futu": FutuProvider(),
    }


def instrument_map(instruments: list[InstrumentConfig]) -> dict[str, InstrumentConfig]:
    return {inst.symbol: inst for inst in instruments}


def fx_map(pairs: list[FxPairConfig]) -> dict[str, FxPairConfig]:
    return {p.symbol: p for p in pairs}
