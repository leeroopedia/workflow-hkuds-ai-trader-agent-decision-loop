"""
Price data utilities and position management for the trading agent.

Provides:
- Trading day validation against merged JSONL price files
- Open / close price lookups for constructing the system prompt
- Position retrieval and no-trade record appending
"""

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.tools.general_tools import get_config_value


# ---------------------------------------------------------------------------
# Symbol lists
# ---------------------------------------------------------------------------

NASDAQ_100_SYMBOLS: List[str] = [
    "NVDA", "MSFT", "AAPL", "GOOG", "GOOGL", "AMZN", "META", "AVGO",
    "TSLA", "NFLX", "PLTR", "COST", "ASML", "AMD", "CSCO", "AZN",
    "TMUS", "MU", "LIN", "PEP", "SHOP", "APP", "INTU", "AMAT",
    "LRCX", "PDD", "QCOM", "ARM", "INTC", "BKNG", "AMGN", "TXN",
    "ISRG", "GILD", "KLAC", "PANW", "ADBE", "HON", "CRWD", "CEG",
    "ADI", "ADP", "DASH", "CMCSA", "VRTX", "MELI", "SBUX", "CDNS",
    "ORLY", "SNPS", "MSTR", "MDLZ", "ABNB", "MRVL", "CTAS", "TRI",
    "MAR", "MNST", "CSX", "ADSK", "PYPL", "FTNT", "AEP", "WDAY",
    "REGN", "ROP", "NXPI", "DDOG", "AXON", "ROST", "IDXX", "EA",
    "PCAR", "FAST", "EXC", "TTWO", "XEL", "ZS", "PAYX", "WBD",
    "BKR", "CPRT", "CCEP", "FANG", "TEAM", "CHTR", "KDP", "MCHP",
    "GEHC", "VRSK", "CTSH", "CSGP", "KHC", "ODFL", "DXCM", "TTD",
    "ON", "BIIB", "LULU", "CDW", "GFS",
]

SSE_50_SYMBOLS: List[str] = [
    "600519.SH", "601318.SH", "600036.SH", "601899.SH", "600900.SH",
    "601166.SH", "600276.SH", "600030.SH", "603259.SH", "688981.SH",
    "688256.SH", "601398.SH", "688041.SH", "601211.SH", "601288.SH",
    "601328.SH", "688008.SH", "600887.SH", "600150.SH", "601816.SH",
    "601127.SH", "600031.SH", "688012.SH", "603501.SH", "601088.SH",
    "600309.SH", "601601.SH", "601668.SH", "603993.SH", "601012.SH",
    "601728.SH", "600690.SH", "600809.SH", "600941.SH", "600406.SH",
    "601857.SH", "601766.SH", "601919.SH", "600050.SH", "600760.SH",
    "601225.SH", "600028.SH", "601988.SH", "688111.SH", "601985.SH",
    "601888.SH", "601628.SH", "601600.SH", "601658.SH", "600048.SH",
]


# ---------------------------------------------------------------------------
# Market type detection
# ---------------------------------------------------------------------------

def get_market_type() -> str:
    """Detect the active market type from runtime configuration.

    Resolution order:
        1. ``MARKET`` key in runtime config.
        2. Inferred from ``LOG_PATH`` (``astock`` -> ``"cn"``, ``crypto`` -> ``"crypto"``).
        3. Default: ``"us"``.

    Returns:
        One of ``"us"``, ``"cn"``, or ``"crypto"``.
    """
    market = get_config_value("MARKET", None)
    if market in ("cn", "us", "crypto"):
        return market

    log_path = get_config_value("LOG_PATH", "./data/agent_data")
    if "astock" in log_path.lower() or "a_stock" in log_path.lower():
        return "cn"
    if "crypto" in log_path.lower():
        return "crypto"
    return "us"


# ---------------------------------------------------------------------------
# Merged JSONL file resolution
# ---------------------------------------------------------------------------

def get_merged_file_path(market: str = "us") -> Path:
    """Return the ``merged.jsonl`` path for the given market.

    Args:
        market: ``"us"``, ``"cn"``, or ``"crypto"``.

    Returns:
        Path to the merged data file.
    """
    base_dir = Path(__file__).resolve().parents[2]
    if market == "cn":
        return base_dir / "data" / "A_stock" / "merged.jsonl"
    if market == "crypto":
        return base_dir / "data" / "crypto" / "crypto_merged.jsonl"
    return base_dir / "data" / "merged.jsonl"


def _resolve_merged_file(
    today_date: Optional[str], market: str, merged_path: Optional[str] = None
) -> Path:
    """Resolve the correct merged data file, accounting for hourly A-share data."""
    if merged_path is not None:
        return Path(merged_path)
    base_dir = Path(__file__).resolve().parents[2]
    if market == "cn" and today_date and " " in today_date:
        return base_dir / "data" / "A_stock" / "merged_hourly.jsonl"
    return get_merged_file_path(market)


# ---------------------------------------------------------------------------
# Trading day utilities
# ---------------------------------------------------------------------------

def is_trading_day(date: str, market: str = "us") -> bool:
    """Check whether *date* is a valid trading day by looking up merged.jsonl.

    Args:
        date: Date string ``YYYY-MM-DD``.
        market: ``"us"``, ``"cn"``, or ``"crypto"``.

    Returns:
        ``True`` if the date appears in the merged price file.
    """
    merged_file_path = get_merged_file_path(market)
    if not merged_file_path.exists():
        return False

    try:
        with open(merged_file_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    time_series = data.get("Time Series (Daily)", {})
                    if date in time_series:
                        return True
                    for key, value in data.items():
                        if key.startswith("Time Series") and isinstance(value, dict):
                            for timestamp in value:
                                if timestamp.startswith(date):
                                    return True
                except json.JSONDecodeError:
                    continue
        return False
    except Exception:
        return False


def get_yesterday_date(
    today_date: str, merged_path: Optional[str] = None, market: str = "us"
) -> str:
    """Return the previous trading day/timestamp before *today_date*.

    Reads timestamps from the merged JSONL file and finds the latest one
    strictly before *today_date*.  Falls back to simple calendar subtraction
    (skipping weekends for daily data) when the file is unavailable.

    Args:
        today_date: ``YYYY-MM-DD`` or ``YYYY-MM-DD HH:MM:SS``.
        merged_path: Optional explicit path to merged file.
        market: Market type.

    Returns:
        Previous trading date/time string in the same format as input.
    """
    date_only = " " not in today_date
    fmt = "%Y-%m-%d" if date_only else "%Y-%m-%d %H:%M:%S"
    input_dt = datetime.strptime(today_date, fmt)

    merged_file = _resolve_merged_file(today_date, market, merged_path)

    if not merged_file.exists():
        if date_only:
            yesterday_dt = input_dt - timedelta(days=1)
            while yesterday_dt.weekday() >= 5:
                yesterday_dt -= timedelta(days=1)
            return yesterday_dt.strftime("%Y-%m-%d")
        return (input_dt - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")

    all_timestamps: set = set()
    with merged_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
                for key, value in doc.items():
                    if key.startswith("Time Series") and isinstance(value, dict):
                        all_timestamps.update(value.keys())
                        break
            except Exception:
                continue

    previous_timestamp = None
    for ts_str in all_timestamps:
        try:
            ts_dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            try:
                ts_dt = datetime.strptime(ts_str, "%Y-%m-%d")
            except ValueError:
                continue
        if ts_dt < input_dt:
            if previous_timestamp is None or ts_dt > previous_timestamp:
                previous_timestamp = ts_dt

    if previous_timestamp is None:
        if date_only:
            yesterday_dt = input_dt - timedelta(days=1)
            while yesterday_dt.weekday() >= 5:
                yesterday_dt -= timedelta(days=1)
            return yesterday_dt.strftime("%Y-%m-%d")
        return (input_dt - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")

    return previous_timestamp.strftime("%Y-%m-%d" if date_only else "%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Price lookups
# ---------------------------------------------------------------------------

def get_open_prices(
    today_date: str,
    symbols: List[str],
    merged_path: Optional[str] = None,
    market: str = "us",
) -> Dict[str, Optional[float]]:
    """Read opening (buy) prices for *symbols* on *today_date* from merged JSONL.

    Args:
        today_date: Date string ``YYYY-MM-DD`` or ``YYYY-MM-DD HH:MM:SS``.
        symbols: Stock ticker symbols to look up.
        merged_path: Optional explicit path to merged file.
        market: Market type.

    Returns:
        Dict mapping ``"{symbol}_price"`` to the buy price float or ``None``.
    """
    wanted = set(symbols)
    results: Dict[str, Optional[float]] = {}
    merged_file = _resolve_merged_file(today_date, market, merged_path)

    if not merged_file.exists():
        return results

    with merged_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
            except Exception:
                continue
            meta = doc.get("Meta Data", {}) if isinstance(doc, dict) else {}
            sym = meta.get("2. Symbol")
            if sym not in wanted:
                continue
            series = None
            for key, value in doc.items():
                if key.startswith("Time Series"):
                    series = value
                    break
            if not isinstance(series, dict):
                continue
            bar = series.get(today_date)
            if isinstance(bar, dict):
                open_val = bar.get("1. buy price")
                try:
                    results[f"{sym}_price"] = float(open_val) if open_val is not None else None
                except (ValueError, TypeError):
                    results[f"{sym}_price"] = None

    return results


def get_yesterday_open_and_close_price(
    today_date: str,
    symbols: List[str],
    merged_path: Optional[str] = None,
    market: str = "us",
) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]]]:
    """Read yesterday's buy and sell prices for *symbols*.

    Args:
        today_date: Today's date string.
        symbols: Stock ticker symbols.
        merged_path: Optional explicit merged file path.
        market: Market type.

    Returns:
        Tuple of ``(buy_prices, sell_prices)`` dicts keyed by ``"{symbol}_price"``.
    """
    wanted = set(symbols)
    buy_results: Dict[str, Optional[float]] = {}
    sell_results: Dict[str, Optional[float]] = {}

    merged_file = _resolve_merged_file(today_date, market, merged_path)
    if not merged_file.exists():
        return buy_results, sell_results

    yesterday_date = get_yesterday_date(today_date, merged_path=merged_path, market=market)

    with merged_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
            except Exception:
                continue
            meta = doc.get("Meta Data", {}) if isinstance(doc, dict) else {}
            sym = meta.get("2. Symbol")
            if sym not in wanted:
                continue
            series = None
            for key, value in doc.items():
                if key.startswith("Time Series"):
                    series = value
                    break
            if not isinstance(series, dict):
                continue
            bar = series.get(yesterday_date)
            if isinstance(bar, dict):
                buy_val = bar.get("1. buy price")
                sell_val = bar.get("4. sell price")
                try:
                    buy_results[f"{sym}_price"] = float(buy_val) if buy_val is not None else None
                    sell_results[f"{sym}_price"] = float(sell_val) if sell_val is not None else None
                except (ValueError, TypeError):
                    buy_results[f"{sym}_price"] = None
                    sell_results[f"{sym}_price"] = None
            else:
                buy_results[f"{sym}_price"] = None
                sell_results[f"{sym}_price"] = None

    return buy_results, sell_results


# ---------------------------------------------------------------------------
# Position management
# ---------------------------------------------------------------------------

def _resolve_position_file(signature: str) -> Path:
    """Resolve the position.jsonl file path for a given agent signature."""
    base_dir = Path(__file__).resolve().parents[2]
    log_path = get_config_value("LOG_PATH", "./data/agent_data")

    if os.path.isabs(log_path):
        return Path(log_path) / signature / "position" / "position.jsonl"

    if log_path.startswith("./data/"):
        log_path = log_path[7:]
    return base_dir / "data" / log_path / signature / "position" / "position.jsonl"


def get_today_init_position(today_date: str, signature: str) -> Dict[str, float]:
    """Get the agent's portfolio positions at the start of *today_date*.

    Reads the latest record before *today_date* from ``position.jsonl`` for
    the given agent *signature*.

    Args:
        today_date: Current trading date.
        signature: Agent model signature (folder name).

    Returns:
        Dict mapping symbol -> share count (includes ``"CASH"``).
    """
    position_file = _resolve_position_file(signature)
    if not position_file.exists():
        return {}

    all_records: List[Dict[str, Any]] = []
    with position_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
                record_date = doc.get("date")
                if record_date and record_date < today_date:
                    all_records.append(doc)
            except Exception:
                continue

    if not all_records:
        return {}

    all_records.sort(key=lambda x: (x.get("date", ""), x.get("id", 0)), reverse=True)
    return all_records[0].get("positions", {})


def get_latest_position(
    today_date: str, signature: str
) -> Tuple[Dict[str, float], int]:
    """Get the most recent position record for the agent.

    Looks first for records on *today_date*, then falls back to the previous
    trading day.

    Args:
        today_date: Current trading date.
        signature: Agent model signature.

    Returns:
        Tuple of ``(positions_dict, max_id)``.
    """
    position_file = _resolve_position_file(signature)
    if not position_file.exists():
        return {}, -1

    market = get_market_type()

    # Try today first
    max_id_today = -1
    latest_today: Dict[str, float] = {}
    with position_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
                if doc.get("date") == today_date:
                    current_id = doc.get("id", -1)
                    if current_id > max_id_today:
                        max_id_today = current_id
                        latest_today = doc.get("positions", {})
            except Exception:
                continue

    if max_id_today >= 0 and latest_today:
        return latest_today, max_id_today

    # Fallback to previous trading day
    prev_date = get_yesterday_date(today_date, market=market)
    max_id_prev = -1
    latest_prev: Dict[str, float] = {}
    with position_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
                if doc.get("date") == prev_date:
                    current_id = doc.get("id", -1)
                    if current_id > max_id_prev:
                        max_id_prev = current_id
                        latest_prev = doc.get("positions", {})
            except Exception:
                continue

    if max_id_prev >= 0 and latest_prev:
        return latest_prev, max_id_prev

    # Final fallback: most recent record before today
    all_records: List[Dict[str, Any]] = []
    with position_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
                doc_date = doc.get("date")
                if doc_date and doc_date < today_date and doc.get("positions"):
                    all_records.append(doc)
            except Exception:
                continue

    if all_records:
        all_records.sort(key=lambda x: (x.get("date", ""), x.get("id", 0)), reverse=True)
        return all_records[0].get("positions", {}), all_records[0].get("id", -1)

    return {}, -1


def add_no_trade_record(today_date: str, signature: str) -> None:
    """Append a no-trade record carrying forward previous positions.

    When the agent decides not to trade on a given day, this function writes
    a record to ``position.jsonl`` so that every trading day has an entry.

    Args:
        today_date: Trading date.
        signature: Agent model signature.
    """
    current_position, current_action_id = get_latest_position(today_date, signature)

    save_item = {
        "date": today_date,
        "id": current_action_id + 1,
        "this_action": {"action": "no_trade", "symbol": "", "amount": 0},
        "positions": current_position,
    }

    position_file = _resolve_position_file(signature)
    with position_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(save_item) + "\n")
