from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from quant_mvp.config import (
    FxPairConfig,
    InstrumentConfig,
    MacroCalendarConfig,
    UniverseConfig,
    WatchlistConfig,
    project_root,
)
from quant_mvp.data.models import BAR_COLUMNS, FX_COLUMNS, MarketPanel
from quant_mvp.data.providers.fred_provider import MACRO_COLUMNS, FredMacroProvider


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
        self.db_path = self.data_dir / "quant.duckdb"
        self.bars_dir.mkdir(parents=True, exist_ok=True)
        self.fx_dir.mkdir(parents=True, exist_ok=True)
        self.watchlist_dir.mkdir(parents=True, exist_ok=True)
        self.macro_dir.mkdir(parents=True, exist_ok=True)

    def bar_path(self, market: str, symbol: str) -> Path:
        market_dir = self.bars_dir / market
        market_dir.mkdir(parents=True, exist_ok=True)
        return market_dir / f"{_safe_filename(symbol)}.parquet"

    def fx_path(self, symbol: str) -> Path:
        return self.fx_dir / f"{_safe_filename(symbol)}.parquet"

    def macro_path(self, series_id: str) -> Path:
        return self.macro_dir / f"{_safe_filename(series_id)}.parquet"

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
