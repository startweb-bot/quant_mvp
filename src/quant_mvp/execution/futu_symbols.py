from __future__ import annotations

from quant_mvp.config import InstrumentConfig


def to_futu_code(symbol: str, market: str | None = None) -> str:
    """Convert canonical quant_mvp symbol to Futu OpenAPI security code.

    Examples:
      SPY (US)        -> US.SPY
      2800.HK (HK)    -> HK.02800  (Futu requires 5-digit zero-padded HK codes)
      510300.SH (CN)  -> SH.510300
      159915.SZ (CN)  -> SZ.159915
    """
    sym = symbol.strip().upper()
    if sym.startswith(("US.", "HK.", "SH.", "SZ.")):
        prefix, body = sym.split(".", 1)
        if prefix == "HK" and body.isdigit():
            return f"HK.{body.zfill(5)}"
        return f"{prefix}.{body}"

    if sym.endswith(".HK"):
        code = sym[:-3]
        return f"HK.{code.zfill(5)}"
    if sym.endswith(".SH"):
        return f"SH.{sym[:-3]}"
    if sym.endswith(".SZ"):
        return f"SZ.{sym[:-3]}"

    mkt = (market or "US").upper()
    if mkt == "HK":
        return f"HK.{sym.zfill(5)}"
    if mkt == "CN":
        prefix = "SH" if sym.startswith(("5", "6")) else "SZ"
        return f"{prefix}.{sym}"
    return f"US.{sym}"


def from_futu_code(
    futu_code: str,
    universe_by_symbol: dict[str, InstrumentConfig] | None = None,
) -> str:
    """Convert Futu security code back to canonical quant_mvp symbol."""
    raw = futu_code.strip().upper()
    if "." not in raw:
        return raw

    prefix, body = raw.split(".", 1)
    if prefix == "US":
        candidate = body
    elif prefix == "HK":
        # Strip leading zeros to at least 4 digits (e.g. 02800 -> 2800.HK, 00700 -> 0700.HK)
        stripped = body.lstrip("0") or "0"
        candidate = f"{stripped.zfill(4)}.HK"
    elif prefix in {"SH", "SZ"}:
        candidate = f"{body}.{prefix}"
    else:
        candidate = raw

    if universe_by_symbol:
        if candidate in universe_by_symbol:
            return candidate
        # Exact match via reverse lookup in case user defined custom zero-padding
        for sym, inst in universe_by_symbol.items():
            if to_futu_code(sym, inst.market) == raw:
                return sym
    return candidate


def market_from_futu_code(futu_code: str) -> str:
    prefix = futu_code.strip().upper().split(".", 1)[0]
    if prefix == "US":
        return "US"
    if prefix == "HK":
        return "HK"
    if prefix in {"SH", "SZ"}:
        return "CN"
    return "OTHER"
