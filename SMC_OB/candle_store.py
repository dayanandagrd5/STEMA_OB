"""
Persistent SQLite cache for OHLCV candles.
Survives server restarts — serves data when Kite API is unavailable.

Schema: candles(symbol, interval, ts, open, high, low, close, volume)
  symbol   — yfinance-style key: "^NSEI", "^NSEBANK", "SENSEX"
  interval — kite interval string: "5minute", "15minute", "3minute"
  ts       — ISO-8601 string with IST offset, e.g. "2024-01-15T09:15:00+05:30"
  PK       — (symbol, interval, ts)  →  INSERT OR REPLACE for upserts
"""
import sqlite3
import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytz

log = logging.getLogger("candle_store")
IST = pytz.timezone("Asia/Kolkata")

DB_PATH = Path(__file__).parent / "candles.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
    symbol   TEXT    NOT NULL,
    interval TEXT    NOT NULL,
    ts       TEXT    NOT NULL,
    open     REAL    NOT NULL,
    high     REAL    NOT NULL,
    low      REAL    NOT NULL,
    close    REAL    NOT NULL,
    volume   INTEGER DEFAULT 0,
    PRIMARY KEY (symbol, interval, ts)
);
CREATE INDEX IF NOT EXISTS idx_candles_lookup
    ON candles(symbol, interval, ts);
"""

_UPSERT = """
    INSERT OR REPLACE INTO candles
        (symbol, interval, ts, open, high, low, close, volume)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""

_lock = threading.Lock()


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(str(DB_PATH), timeout=15)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=NORMAL")
    c.execute("PRAGMA cache_size=-16000")
    return c


def init_db() -> None:
    """Create tables if they don't exist. Safe to call on every startup."""
    with _lock, _conn() as c:
        c.executescript(_SCHEMA)
    log.info("[CandleStore] %s ready", DB_PATH.name)


def upsert_df(symbol: str, interval: str, df: pd.DataFrame) -> int:
    """Write (or overwrite) OHLCV rows from a DataFrame. Returns rows written."""
    if df.empty:
        return 0
    rows = [
        (symbol, interval, idx.isoformat(),
         float(r.Open), float(r.High), float(r.Low), float(r.Close), int(r.Volume))
        for idx, r in df.iterrows()
    ]
    with _lock, _conn() as c:
        c.executemany(_UPSERT, rows)
    log.debug("[CandleStore] upserted %d rows  %s %s", len(rows), symbol, interval)
    return len(rows)


def read_df(symbol: str, interval: str, days: int = 90) -> pd.DataFrame:
    """Return up to `days` of stored candles as an OHLCV DataFrame indexed by IST datetime."""
    cutoff = (datetime.now(IST) - timedelta(days=days + 2)).isoformat()
    sql = """
        SELECT ts, open, high, low, close, volume
        FROM candles
        WHERE symbol=? AND interval=? AND ts >= ?
        ORDER BY ts ASC
    """
    with _lock, _conn() as c:
        rows = c.execute(sql, (symbol, interval, cutoff)).fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"])
    if df["Date"].dt.tz is None:
        df["Date"] = df["Date"].dt.tz_localize("Asia/Kolkata")
    else:
        df["Date"] = df["Date"].dt.tz_convert("Asia/Kolkata")
    df.set_index("Date", inplace=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def latest_ts(symbol: str, interval: str):
    """Return the most recent stored timestamp as a timezone-aware datetime, or None."""
    with _lock, _conn() as c:
        row = c.execute(
            "SELECT MAX(ts) FROM candles WHERE symbol=? AND interval=?",
            (symbol, interval)
        ).fetchone()
    if not row or not row[0]:
        return None
    dt = pd.to_datetime(row[0])
    if dt.tzinfo is None:
        dt = dt.tz_localize("Asia/Kolkata")
    else:
        dt = dt.tz_convert("Asia/Kolkata")
    return dt


def row_count(symbol: str, interval: str) -> int:
    with _lock, _conn() as c:
        return c.execute(
            "SELECT COUNT(*) FROM candles WHERE symbol=? AND interval=?",
            (symbol, interval)
        ).fetchone()[0]
