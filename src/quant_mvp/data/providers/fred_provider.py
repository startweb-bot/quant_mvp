from __future__ import annotations

import io
from datetime import date

import httpx
import pandas as pd

from quant_mvp.data.providers.base import retry_call

MACRO_COLUMNS = ["series_id", "obs_date", "value", "source"]
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def parse_fred_csv(series_id: str, csv_text: str, start_date: date | None = None) -> pd.DataFrame:
    """Parse official FRED CSV response into standardized MACRO_COLUMNS DataFrame."""
    raw = pd.read_csv(io.StringIO(csv_text))
    if raw.empty or len(raw.columns) < 2:
        return pd.DataFrame(columns=MACRO_COLUMNS)

    date_col = raw.columns[0]
    val_col = raw.columns[1]
    out = pd.DataFrame(
        {
            "series_id": series_id,
            "obs_date": pd.to_datetime(raw[date_col], errors="coerce"),
            "value": pd.to_numeric(raw[val_col], errors="coerce"),
            "source": "fred",
        }
    )
    out = out.dropna(subset=["obs_date", "value"])
    if start_date is not None:
        out = out[out["obs_date"] >= pd.Timestamp(start_date)]
    out = out.sort_values("obs_date").drop_duplicates("obs_date", keep="last").reset_index(drop=True)
    return out[MACRO_COLUMNS]


class FredMacroProvider:
    """Zero-API-key official Federal Reserve FRED CSV data provider."""

    name = "fred"

    def __init__(self, timeout: float = 20.0, http_client: httpx.Client | None = None) -> None:
        self.timeout = timeout
        self._http_client = http_client

    def fetch_series(self, series_id: str, start_date: date | None = None) -> pd.DataFrame:
        params: dict[str, str] = {"id": series_id}
        if start_date is not None:
            params["cosd"] = start_date.isoformat()

        def _get() -> str:
            if self._http_client is not None:
                resp = self._http_client.get(FRED_CSV_URL, params=params)
                resp.raise_for_status()
                return resp.text
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                resp = client.get(FRED_CSV_URL, params=params)
                resp.raise_for_status()
                return resp.text

        text = retry_call(_get, retries=3, initial_delay=1.0)
        return parse_fred_csv(series_id=series_id, csv_text=text, start_date=start_date)
