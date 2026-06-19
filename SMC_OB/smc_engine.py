"""
smc_engine.py — SMC Order Block + MTF Trading Engine (Standalone)
=================================================================
Version: 1.0

Strategy: Smart Money Concepts (no AI/ML — pure data confirmations)
  1. Liquidity Sweep  : price wicks through swing high/low and reverses
  2. Order Block      : last candle before the strong impulse (with volume %)
  3. MTF Alignment    : 15m trend bias must agree with 5m signal direction
  4. Trigger          : EMA 9/13 cross OR SuperTrend flip (soft agreement)
  5. Data Scoring     : OB volume quality + HTF confluence + sweep strength

Bug Fixes vs Flux_913ema.py:
  Bug 1 — Trail was entry_price*0.85 on NIFTY spot (=20,400 for 24k index) — never fires.
           FIX: trail = SuperTrend line from signal (st_dn for BUY, st_up for SELL),
                ratcheted up/down each candle.
  Bug 2 — Entry required close ABOVE OB top: `if c <= ob["top"]: continue`
           This means price must BREAK OUT past OB, losing the premium retest entry.
           FIX: `if c < ob["bottom"]: continue` — price inside OB = valid entry zone.
  Bug 3 — OB touch window was only 2 bars before trigger → OB tested 3+ bars back = skip.
           FIX: window = trigger_bar - 5.
  Bug 4 — ST must strictly agree: `if st_dir[i] != 1: continue` blocks EMA cross setups
           where ST lags 1-2 bars.
           FIX: soft check — block only if ST was against for all 3 consecutive recent bars.
  Bug 5 — Sweep lookback 10 bars: OB created 11+ bars before trigger = not found.
           FIX: lookback = 15 bars.

MTF Logic:
  • 15m: HTF bias  — EMA 9/13 + SuperTrend direction → "BUY", "SELL", or "NEUTRAL"
  • 5m:  Signal    — Sweep + OB touch + EMA/ST trigger
  • 3m:  (optional) — entry timing; used only for live confirmation, not backtesting

Orders: NRML LIMIT only (no SL-M, no Market except LTP-unavailable fallback)
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os, json, time, threading, logging
from datetime import datetime, timedelta, date
from typing import Optional

import numpy as np
import pandas as pd
import pytz
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO
from kiteconnect import KiteConnect, KiteTicker

from Auto_toptp_Engine import initialize_kite_session
import candle_store

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)-20s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("smc_trades.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("smc_engine")

# ── App & Kite ─────────────────────────────────────────────────────────────────
app      = Flask(__name__, template_folder="templates")
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading",
                    logger=False, engineio_logger=False, allow_upgrades=False)
kite: KiteConnect = initialize_kite_session()
IST  = pytz.timezone("Asia/Kolkata")

# ── Constants ──────────────────────────────────────────────────────────────────
ST_PERIOD = 7
ST_MULT   = 2.0
EMA_FAST  = 9
EMA_SLOW  = 13
RSI_OB_EXIT = 88    # RSI overbought exit for BUY positions
RSI_OS_EXIT = 12    # RSI oversold exit for SELL positions

MIN_OB_VOL_PCT   = 10.0   # OB must be >= this % of session volume
MIN_SIGNAL_SCORE = 45     # index instruments max ~75 pts (no volume from Kite)
SWEEP_LOOKBACK   = 15     # bars for liquidity sweep detection (Bug 5 fix)
OB_TOUCH_BARS    = 5      # bars before trigger to check OB touch (Bug 3 fix)

# Candle intervals
YF_TO_KITE = {
    "3m": "3minute", "5m": "5minute", "10m": "10minute",
    "15m": "15minute", "30m": "30minute",
}
LOOKBACK_DAYS = {"3minute": 10, "5minute": 20, "15minute": 30}

# Index config
OPTIONS_CFG = {
    "NIFTY":     {"exchange": "NFO", "strike_gap": 50},
    "BANKNIFTY": {"exchange": "NFO", "strike_gap": 100},
    "SENSEX":    {"exchange": "BFO", "strike_gap": 100},
}
INSTRUMENT_ALIAS = {
    "^NSEI":    ("NSE", "NIFTY 50"),
    "NSEBANK":  ("NSE", "NIFTY BANK"),
    "^NSEBANK": ("NSE", "NIFTY BANK"),
    "SENSEX":   ("BSE", "SENSEX"),
}
INDEX_KEY_MAP = {
    "^NSEI": "NIFTY", "NSEBANK": "BANKNIFTY",
    "^NSEBANK": "BANKNIFTY", "SENSEX": "SENSEX",
}
INDEX_ALLOWED_DAYS = {
    "NIFTY":     {3, 4, 0},
    "SENSEX":    {0, 1, 2},
    "BANKNIFTY": {0, 1, 2, 3, 4},
}
INDEX_POLL_CFG = {
    "NIFTY":     {"symbol": "^NSEI",    "interval": "5m", "poll_minutes": 5},
    "BANKNIFTY": {"symbol": "^NSEBANK", "interval": "5m", "poll_minutes": 5},
    "SENSEX":    {"symbol": "SENSEX",   "interval": "5m", "poll_minutes": 5},
}
HTF_INTERVAL = "15m"   # Higher timeframe for bias

_USABLE_FUNDS_PCT   = 0.90
_PAPER_DELTA        = 0.45   # ATM option delta for paper P&L estimate
_PAPER_LOT_SIZES    = {"^NSEI": 65, "^NSEBANK": 30, "SENSEX": 20}
_IV_CRUSH_MIN_PTS   = 25     # only check after spot moves 25 pts in trade direction
_IV_CRUSH_RATIO     = 0.40   # option must gain ≥ 40% of (pts × delta) else it's crushing

# ── Global state ───────────────────────────────────────────────────────────────
_active_trades: dict = {}
_closed_trades: list = []
_trade_lock = threading.Lock()

_day_pnl = {"realised_rs": 0.0, "trade_count": 0, "date": date.today().isoformat()}
_day_targets = {"profit_target_rs": None, "max_loss_rs": None,
                "max_trades": None, "trading_halted": False, "halt_reason": None}
_day_lock = threading.Lock()

_auto_cfg = {"enabled": True, "max_lots": 1, "min_score": MIN_SIGNAL_SCORE}
_auto_lock = threading.Lock()

# Per-index ON/OFF — independent of global auto toggle
_index_enabled: dict = {"NIFTY": True, "BANKNIFTY": True, "SENSEX": True}
_index_lock = threading.Lock()

# ── Paper trading (active when auto is OFF) ───────────────────────────────────
_paper_trades: dict = {}
_paper_lock = threading.Lock()
_paper_pnl = {
    "realised_pts": 0.0, "realised_rs": 0.0,
    "trade_count": 0, "wins": 0,
    "date": date.today().isoformat(),
}
_paper_day_lock = threading.Lock()

# Per-strategy enable/disable + running stats
_strategy_cfg = {
    "SMC_OB":  {
        "enabled": True,  "name": "Order Block",
        "desc":    "Liquidity sweep → OB retest → EMA/ST trigger",
        "trades":  0, "wins": 0,
    },
    "SMC_FVG": {
        "enabled": True,  "name": "Fair Value Gap",
        "desc":    "3-bar price imbalance retest with HTF bias",
        "trades":  0, "wins": 0,
    },

}
_strategy_lock = threading.Lock()

CAPITAL_SPLIT_THRESHOLD = 200_000   # 2L — above this, split across 3 indexes
CAPITAL_SPLIT_SLOTS     = 3         # NIFTY + BANKNIFTY + SENSEX

_poller_state: dict = {}
_poller_lock  = threading.Lock()
_poller_threads: dict = {}

# VIX cache — fetched fresh at most once per 5 minutes
_vix_cache: dict = {"value": 0.0, "ts": 0.0}
_vix_lock  = threading.Lock()
VIX_TTL    = 300  # seconds

# Affordable lots cache — updated in background every 60s, served instantly from /account
_affordable_cache: dict = {}
_affordable_lock  = threading.Lock()
_user_name_cache: str   = ""
_market_pulse_cache: dict = {}
_market_pulse_lock  = threading.Lock()
# ── WebSocket tick cache ─────────────────────────────────────────────────────
_ws_ltp:       dict = {}   # instrument_token → float last_price
_ws_ltp_lock   = threading.Lock()
_INDEX_TOKENS: dict = {}   # instrument_token → underlying symbol ("^NSEI" etc.)
_ticker              = None


# ════════════════════════════════════════════════════════════════════════════════
# INDIA VIX
# ════════════════════════════════════════════════════════════════════════════════

def get_vix() -> float:
    """
    Fetch India VIX from NSE. Cached for VIX_TTL seconds.
    Returns 0.0 on failure (caller should treat as unknown).

    Lot-sizing gates (applied in _run_auto_trade):
      VIX < 15  → full lots
      15 - 20   → 75% lots
      20 - 25   → 50% lots
      > 25      → skip trade (market in panic, spreads wide)

    Score adjustment (applied in score_signal):
      12 - 18   → +5 pts  (sweet spot for SMC moves)
      > 22      → −5 pts  (elevated vol = noisier entries)
    """
    now_ts = time.time()
    with _vix_lock:
        if _vix_cache["value"] > 0 and (now_ts - _vix_cache["ts"]) < VIX_TTL:
            return _vix_cache["value"]
    try:
        data  = kite.ltp(["NSE:INDIA VIX"])
        value = float(data.get("NSE:INDIA VIX", {}).get("last_price", 0))
        if value > 0:
            with _vix_lock:
                _vix_cache["value"] = value
                _vix_cache["ts"]    = now_ts
            log.info("[VIX] India VIX = %.2f", value)
            return value
    except Exception as e:
        log.warning("[VIX] fetch failed: %s", e)
    with _vix_lock:
        return _vix_cache.get("value", 0.0)


def vix_lot_multiplier(vix: float) -> float:
    """
    Position sizing gate based on volatility.
    High VIX = wide bid-ask spreads + whipsaws → smaller size.
    """
    if vix <= 0:      return 1.0   # unknown — full size
    if vix < 15.0:    return 1.00  # ideal range
    if vix < 20.0:    return 0.75  # elevated
    if vix < 25.0:    return 0.50  # high vol
    return 0.0                     # extreme — skip trade


def vix_expected_range(spot: float, vix: float) -> float:
    """
    1-day expected range for the index using VIX.
    Formula: Spot × (VIX/100) / √365
    e.g. NIFTY 24,500 with VIX 14 → 24,500 × 0.14 / 19.1 ≈ 180 pts per day.
    """
    if spot <= 0 or vix <= 0:
        return 0.0
    return round(spot * (vix / 100.0) / (365 ** 0.5), 1)


# ════════════════════════════════════════════════════════════════════════════════
# INSTRUMENT HELPERS
# ════════════════════════════════════════════════════════════════════════════════

_instruments_cache: dict = {}
_instruments_lock = threading.Lock()
_INSTRUMENTS_TTL  = 300


def _get_instruments(exchange: str) -> list:
    now_ts = time.time()
    with _instruments_lock:
        cached = _instruments_cache.get(exchange)
        if cached and (now_ts - cached["ts"]) < _INSTRUMENTS_TTL:
            return cached["data"]
    try:
        data = kite.instruments(exchange)
    except Exception as e:
        log.error("instruments(%s) failed: %s", exchange, e)
        with _instruments_lock:
            cached = _instruments_cache.get(exchange)
        return cached["data"] if cached else []
    with _instruments_lock:
        _instruments_cache[exchange] = {"ts": time.time(), "data": data}
    return data


def _nearest_expiry(cfg_key: str) -> Optional[date]:
    cfg = OPTIONS_CFG.get(cfg_key)
    if not cfg:
        return None
    today = datetime.now(IST).date()
    insts = _get_instruments(cfg["exchange"])
    expiries = sorted({
        i["expiry"] for i in insts
        if i.get("name", "").upper() == cfg_key
        and i.get("expiry") and i["expiry"] >= today
    })
    return expiries[0] if expiries else None


def is_index_tradeable(cfg_key: str) -> tuple:
    now     = datetime.now(IST)
    today   = now.date()
    weekday = today.weekday()
    allowed = INDEX_ALLOWED_DAYS.get(cfg_key, set())
    if weekday not in allowed:
        return False, f"{cfg_key} not traded on {today.strftime('%A')}"
    expiry = _nearest_expiry(cfg_key)
    if expiry is None:
        return True, "expiry unknown"
    if today == expiry and now.hour >= 11:
        return False, f"{cfg_key} expiry day cutoff (past 11 AM)"
    if cfg_key == "BANKNIFTY":
        dte = (expiry - today).days
        if dte > 9:
            return False, f"BANKNIFTY: {dte}d to expiry — last 10 days only"
    return True, f"allowed (expiry={expiry})"


def is_market_hours() -> bool:
    now = datetime.now(IST)
    return (now.hour, now.minute) >= (9, 15) and (now.hour, now.minute) < (15, 30)


def _index_key(symbol: str) -> str:
    return INDEX_KEY_MAP.get(symbol, "NIFTY")


def resolve_token(symbol: str) -> int:
    if symbol in INSTRUMENT_ALIAS:
        exchange, ts = INSTRUMENT_ALIAS[symbol]
    elif ":" in symbol:
        exchange, ts = symbol.split(":", 1)
    else:
        exchange, ts = "NSE", symbol
    for inst in _get_instruments(exchange):
        if inst["tradingsymbol"] == ts:
            return int(inst["instrument_token"])
    raise ValueError(f"Token not found: {symbol}")


def get_atm_option(underlying: str, spot: float, direction: str) -> Optional[dict]:
    cfg_key = INDEX_KEY_MAP.get(underlying)
    if not cfg_key or cfg_key not in OPTIONS_CFG:
        cfg_key = next((k for k in OPTIONS_CFG if k in underlying.upper()), None)
    if not cfg_key:
        return None
    cfg      = OPTIONS_CFG[cfg_key]
    atm      = round(spot / cfg["strike_gap"]) * cfg["strike_gap"]
    opt_type = "CE" if direction == "BUY" else "PE"
    today    = datetime.now(IST).date()
    insts    = _get_instruments(cfg["exchange"])
    cands    = [
        i for i in insts
        if i.get("name", "").upper() == cfg_key
        and i.get("instrument_type") == opt_type
        and i.get("expiry") and i["expiry"] >= today
    ]
    if not cands:
        return None
    nearest_expiry = min(c["expiry"] for c in cands)
    cands = [c for c in cands if c["expiry"] == nearest_expiry]
    inst  = min(cands, key=lambda c: abs((c.get("strike") or 0) - atm))
    lot_size = int(inst.get("lot_size") or 0)
    if lot_size <= 0:
        return None
    return {
        "tradingsymbol":    inst["tradingsymbol"],
        "instrument_token": int(inst["instrument_token"]),
        "lot_size":         lot_size,
        "exchange":         cfg["exchange"],
        "strike":           inst.get("strike", atm),
        "opt_type":         opt_type,
        "expiry":           str(inst["expiry"]),
    }


# ════════════════════════════════════════════════════════════════════════════════
# KITE TICKER (WebSocket real-time LTP)
# ════════════════════════════════════════════════════════════════════════════════

def _ticker_subscribe(token: int):
    """Subscribe an instrument token to the live ticker."""
    global _ticker
    if _ticker and token:
        try:
            _ticker.subscribe([token])
            _ticker.set_mode(_ticker.MODE_LTP, [token])
        except Exception as e:
            log.debug("[TICKER] subscribe %d error: %s", token, e)


def _ticker_unsubscribe(token: int):
    """Unsubscribe an instrument token from the live ticker."""
    global _ticker
    if _ticker and token:
        try:
            _ticker.unsubscribe([token])
        except Exception as e:
            log.debug("[TICKER] unsubscribe %d error: %s", token, e)


def _ws_get_ltp(token: int, fallback_sym: str = "") -> float:
    """Read LTP from WS cache; fall back to REST if not yet available."""
    with _ws_ltp_lock:
        v = _ws_ltp.get(token, 0.0)
    if v > 0:
        return v
    if fallback_sym:
        try:
            raw = kite.ltp([fallback_sym])
            return float(list(raw.values())[0]["last_price"])
        except Exception:
            pass
    return 0.0


def _start_ticker():
    global _ticker

    _IDX_SYMS = ("^NSEI", "^NSEBANK", "SENSEX")   # resolved via INSTRUMENT_ALIAS

    def _on_ticks(ws, ticks):
        with _ws_ltp_lock:
            for t in ticks:
                lp = t.get("last_price")
                if lp is not None:
                    _ws_ltp[t["instrument_token"]] = float(lp)

    def _on_connect(ws, response):
        global _INDEX_TOKENS
        tokens = []
        for sym in _IDX_SYMS:
            try:
                tok = resolve_token(sym)
                _INDEX_TOKENS[tok] = sym
                tokens.append(tok)
            except Exception:
                pass
        # Re-subscribe any active option tokens (handles reconnects mid-trade)
        with _trade_lock:
            for tr in _active_trades.values():
                opt_tok = tr.get("option_token")
                if opt_tok and opt_tok not in tokens:
                    tokens.append(opt_tok)
        if tokens:
            ws.subscribe(tokens)
            ws.set_mode(ws.MODE_LTP, tokens)
        log.info("[TICKER] connected — subscribed %d tokens (%s)",
                 len(tokens), list(_INDEX_TOKENS.values()))

    def _on_error(ws, code, reason):
        log.warning("[TICKER] error %s: %s", code, reason)

    def _on_close(ws, code, reason):
        log.info("[TICKER] closed %s: %s", code, reason)

    def _on_reconnect(ws, attempt):
        log.info("[TICKER] reconnecting (attempt %d)…", attempt)

    _ticker = KiteTicker(kite.api_key, kite.access_token)
    _ticker.on_ticks     = _on_ticks
    _ticker.on_connect   = _on_connect
    _ticker.on_error     = _on_error
    _ticker.on_close     = _on_close
    _ticker.on_reconnect = _on_reconnect
    _ticker.connect(threaded=True, disable_ssl_verification=False)
    log.info("[TICKER] KiteTicker launched (threaded)")


def calculate_lots(cfg_key: str, lot_size: int, option_ltp: float = 0.0) -> int:
    """
    Auto lot sizing:
      • Always uses _USABLE_FUNDS_PCT (90%) of available capital.
      • Capital ≤ 2L: full 90% per trade (single active position).
      • Capital >  2L: divide across 3 index slots so all 3 can run
        simultaneously without margin breach.
    """
    try:
        cash = float(kite.margins("equity")["available"]["live_balance"])
    except Exception:
        return 1
    if option_ltp <= 0 or lot_size <= 0:
        return 1
    # Per-slot capital allocation
    per_slot = cash / CAPITAL_SPLIT_SLOTS if cash >= CAPITAL_SPLIT_THRESHOLD else cash
    usable   = per_slot * _USABLE_FUNDS_PCT
    lots     = int(usable // (option_ltp * lot_size))
    lots     = max(1, min(lots, 20))
    log.debug("[LOTS] %s  cash=%.0f  per_slot=%.0f  opt_ltp=%.2f  lot_size=%d  → %d lots",
              cfg_key, cash, per_slot, option_ltp, lot_size, lots)
    return lots


# ════════════════════════════════════════════════════════════════════════════════
# DATA FETCH & CACHE
# ════════════════════════════════════════════════════════════════════════════════

_candle_cache: dict = {}
_cache_lock   = threading.Lock()
_fetch_locks: dict = {}
_fetch_locks_lock = threading.Lock()
MIN_FETCH_INTERVAL = 60

# Symbols and intervals to pre-populate in SQLite
BACKFILL_SYMBOLS   = ["^NSEI", "^NSEBANK", "SENSEX"]
BACKFILL_INTERVALS = ["5m", "15m", "3m"]
BACKFILL_DAYS      = 90   # target history depth
_CHUNK_DAYS        = 55   # safe per-call limit for all intraday intervals


def _get_fetch_lock(key) -> threading.Lock:
    with _fetch_locks_lock:
        if key not in _fetch_locks:
            _fetch_locks[key] = threading.Lock()
        return _fetch_locks[key]


def _candle_boundary(interval_str: str) -> datetime:
    ki  = YF_TO_KITE.get(interval_str, interval_str)
    pm  = int(ki.replace("minute", "")) if "minute" in ki else 15
    now = datetime.now(IST)
    return now.replace(minute=(now.minute // pm) * pm, second=0, microsecond=0)


def _raw_to_df(raw: list) -> pd.DataFrame:
    """Convert Kite historical_data list → clean OHLCV DataFrame (IST index)."""
    if not raw:
        return pd.DataFrame()
    df = pd.DataFrame(raw)
    df.rename(columns={"date": "Date", "open": "Open", "high": "High",
                        "low": "Low", "close": "Close", "volume": "Volume"}, inplace=True)
    df["Date"] = pd.to_datetime(df["Date"])
    if df["Date"].dt.tz is None:
        df["Date"] = df["Date"].dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata")
    else:
        df["Date"] = df["Date"].dt.tz_convert("Asia/Kolkata")
    df.set_index("Date", inplace=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df["Volume"] = df["Volume"].fillna(0).astype(int)
    return df[~df.index.duplicated(keep="last")].sort_index()


def download_candles(symbol: str, interval_str: str, days: int = 0) -> pd.DataFrame:
    """
    Fetch OHLCV from Kite in _CHUNK_DAYS chunks.
    days=0 → use LOOKBACK_DAYS default (incremental update).
    days>0 → override (used by backfill).
    """
    ki       = YF_TO_KITE.get(interval_str, interval_str)
    total    = days if days > 0 else LOOKBACK_DAYS.get(ki, 20)
    now      = datetime.now(IST)
    all_raw: list = []
    end_dt   = now
    remaining = total

    try:
        tok = resolve_token(symbol)
    except Exception as e:
        log.error("resolve_token %s: %s", symbol, e)
        return pd.DataFrame()

    while remaining > 0:
        chunk    = min(_CHUNK_DAYS, remaining)
        start_dt = (end_dt - timedelta(days=chunk)).replace(
                    hour=9, minute=0, second=0, microsecond=0)
        try:
            part = kite.historical_data(tok, start_dt, end_dt, ki, False, False)
            all_raw.extend(part)
            log.debug("[DOWNLOAD] %s %s [%s..%s] +%d rows",
                      symbol, ki, start_dt.date(), end_dt.date(), len(part))
        except Exception as e:
            log.warning("[DOWNLOAD] %s %s chunk error: %s", symbol, interval_str, e)
            break
        remaining -= chunk
        end_dt    = start_dt
        time.sleep(0.3)

    return _raw_to_df(all_raw)


def backfill_history():
    """
    Download BACKFILL_DAYS of history for every symbol × interval into SQLite.
    Skips any combination that already has enough rows.
    Runs in a daemon thread so it doesn't block startup.
    """
    # Approximate minimum bars for "enough" data
    min_bars = {"3minute": 55*75, "5minute": 55*75, "15minute": 55*26}
    log.info("[BACKFILL] Starting — target %d days", BACKFILL_DAYS)
    for sym in BACKFILL_SYMBOLS:
        for iv in BACKFILL_INTERVALS:
            ki      = YF_TO_KITE.get(iv, iv)
            current = candle_store.row_count(sym, iv)
            needed  = min_bars.get(ki, 1000)
            if current >= needed:
                log.info("[BACKFILL] %s %s already has %d rows — skipping", sym, iv, current)
                continue
            log.info("[BACKFILL] %s %s  current=%d  fetching %dd …", sym, iv, current, BACKFILL_DAYS)
            try:
                df = download_candles(sym, iv, days=BACKFILL_DAYS)
                if not df.empty:
                    n = candle_store.upsert_df(sym, iv, df)
                    log.info("[BACKFILL] %s %s  stored %d rows", sym, iv, n)
            except Exception as e:
                log.error("[BACKFILL] %s %s failed: %s", sym, iv, e)
            time.sleep(1.0)
    log.info("[BACKFILL] Complete.")


def _get_cached_candles(symbol: str, interval_str: str) -> pd.DataFrame:
    """
    Priority order:
      1. In-memory dict  (fastest, cleared on restart)
      2. SQLite          (persistent, survives restarts / offline mode)
      3. Kite API        (live update when a new candle has closed)
    """
    key         = (symbol, interval_str)
    candle_open = _candle_boundary(interval_str)
    now_ts      = time.time()

    # ── 1. In-memory hit ──────────────────────────────────────────────────────
    with _cache_lock:
        cached = _candle_cache.get(key)
        if (cached and cached["candle_open"] == candle_open
                and not cached["df"].empty
                and (now_ts - cached.get("fetched_at", 0)) < MIN_FETCH_INTERVAL * 20):
            return cached["df"]

    # ── 2. SQLite ─────────────────────────────────────────────────────────────
    df = candle_store.read_df(symbol, interval_str, days=BACKFILL_DAYS)

    # ── 3. Kite update if stale / empty ───────────────────────────────────────
    need_kite = df.empty
    if not df.empty:
        last = candle_store.latest_ts(symbol, interval_str)
        need_kite = last is None or last < candle_open

    if need_kite:
        fetch_lock = _get_fetch_lock(key)
        # Non-blocking: if another thread is already fetching, use SQLite data
        if fetch_lock.acquire(blocking=False):
            try:
                df_new = download_candles(symbol, interval_str)
                if not df_new.empty:
                    candle_store.upsert_df(symbol, interval_str, df_new)
                    df = candle_store.read_df(symbol, interval_str, days=BACKFILL_DAYS)
            except Exception as e:
                log.warning("[CACHE] Kite fetch failed %s %s: %s", symbol, interval_str, e)
            finally:
                fetch_lock.release()
        # else: serve whatever SQLite has (offline graceful degradation)

    # ── 4. Populate in-memory cache ───────────────────────────────────────────
    if not df.empty:
        with _cache_lock:
            _candle_cache[key] = {
                "df":         df,
                "candle_open": candle_open,
                "fetched_at":  time.time(),
            }

    return df


# ════════════════════════════════════════════════════════════════════════════════
# INDICATORS
# ════════════════════════════════════════════════════════════════════════════════

def calc_ema(s: pd.Series, p: int) -> pd.Series:
    return s.ewm(span=p, adjust=False).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"]  - df["Close"].shift()).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1).ewm(
        alpha=1 / period, adjust=False).mean()


def compute_supertrend(df: pd.DataFrame, period=7, mult=2.0):
    """Returns (direction_array, upper_band, lower_band). dir=1 → bullish."""
    atr = compute_atr(df, period)
    hl2 = (df["High"] + df["Low"]) / 2
    up  = (hl2 + mult * atr).values
    dn  = (hl2 - mult * atr).values
    cl  = df["Close"].values
    n   = len(df)
    fup = np.zeros(n); fdn = np.zeros(n); dire = np.ones(n, dtype=int)
    fup[0] = up[0]; fdn[0] = dn[0]
    for i in range(1, n):
        fup[i] = up[i] if up[i] < fup[i-1] or cl[i-1] > fup[i-1] else fup[i-1]
        fdn[i] = dn[i] if dn[i] > fdn[i-1] or cl[i-1] < fdn[i-1] else fdn[i-1]
        if   dire[i-1] == -1 and cl[i] > fup[i]: dire[i] =  1
        elif dire[i-1] ==  1 and cl[i] < fdn[i]: dire[i] = -1
        else: dire[i] = dire[i-1]
    return dire, fup, fdn


def compute_rsi(s: pd.Series, period=14) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    return 100 - (100 / (1 + (g / l.replace(0, np.nan))))


# ════════════════════════════════════════════════════════════════════════════════
# MTF BIAS  (15m candles → HTF direction)
# ════════════════════════════════════════════════════════════════════════════════

def htf_bias_from_df(df: pd.DataFrame) -> str:
    """
    Pure-DataFrame version of HTF bias (no Kite call).
    Used by both get_htf_bias() and backtest_smc_ob.py.
    """
    try:
        if df.empty or len(df) < 15:
            return "NEUTRAL"
        e9       = calc_ema(df["Close"], EMA_FAST).values
        e13      = calc_ema(df["Close"], EMA_SLOW).values
        st_dir, _, _ = compute_supertrend(df, ST_PERIOD, ST_MULT)
        ema_bull = e9[-1] > e13[-1]
        ema_bear = e9[-1] < e13[-1]
        st_bull  = st_dir[-1] == 1
        st_bear  = st_dir[-1] == -1
        # Both agree → strong bias
        if ema_bull and st_bull: return "BUY"
        if ema_bear and st_bear: return "SELL"
        # One agrees → weak bias (still directional, avoids NEUTRAL trap)
        if ema_bull or st_bull:  return "BUY"
        if ema_bear or st_bear:  return "SELL"
        return "NEUTRAL"
    except Exception:
        return "NEUTRAL"


def get_htf_bias(symbol: str) -> str:
    """Returns "BUY", "SELL", or "NEUTRAL" based on live 15-minute candles."""
    try:
        df = _get_cached_candles(symbol, HTF_INTERVAL)
        return htf_bias_from_df(df)
    except Exception as e:
        log.warning("HTF bias error: %s", e)
        return "NEUTRAL"


# ════════════════════════════════════════════════════════════════════════════════
# ORDER BLOCK DETECTION  (unchanged — OB detection is correct)
# ════════════════════════════════════════════════════════════════════════════════

def detect_order_blocks(df, swing_length=10, atr_period=10, max_atr_mult=3.5, max_obs=30):
    if df.empty:
        return [], []
    H = df["High"].values; L = df["Low"].values
    C = df["Close"].values; O = df["Open"].values
    V = df["Volume"].values; n = len(df)
    atr = compute_atr(df, atr_period)
    total_vol = float(V.sum()) if V.sum() > 0 else 1.0
    bulls = []; bears = []; last_top = None; last_bot = None

    for i in range(swing_length, n):
        p  = i - swing_length
        fh = H[p+1:i+1]; fl = L[p+1:i+1]
        if fh.size > 0 and H[p] > fh.max():
            if last_top is None or last_top["x"] != p:
                last_top = {"x": p, "y": float(H[p]), "crossed": False}
        if fl.size > 0 and L[p] < fl.min():
            if last_bot is None or last_bot["x"] != p:
                last_bot = {"x": p, "y": float(L[p]), "crossed": False}

        for ob in bulls[:]:
            if not ob.get("breaker"):
                if L[i] < ob["bottom"]:
                    ob["breaker"] = True; ob["break_idx"] = i
            else:
                if H[i] > ob["top"]:
                    bulls.remove(ob)
        for ob in bears[:]:
            if not ob.get("breaker"):
                if H[i] > ob["top"]:
                    ob["breaker"] = True; ob["break_idx"] = i
            else:
                if L[i] < ob["bottom"]:
                    bears.remove(ob)

        if last_top and C[i] > last_top["y"] and not last_top["crossed"]:
            last_top["crossed"] = True
            s, e = last_top["x"] + 1, i - 1
            if s <= e:
                sl = L[s:e+1]; sh = H[s:e+1]
                rp = int(np.argmin(sl))
                bb, bt, bl = float(sl.min()), float(sh[rp]), s + rp
            else:
                fi = min(last_top["x"] + 1, n - 1)
                bb, bt, bl = float(L[fi]), float(H[fi]), fi
            body_lo = min(float(O[bl]), float(C[bl]))
            body_hi = max(float(O[bl]), float(C[bl]))
            bb = min(bb, body_lo); bt = max(bt, body_hi)
            ov   = sum(int(V[max(0, i-k)]) for k in range(3))
            vpct = round(ov / total_vol * 100, 1)
            av   = float(atr.iloc[i]) if not np.isnan(atr.iloc[i]) else 0.0
            if av == 0.0 or abs(bt - bb) <= av * max_atr_mult:
                key = (round(bt, 1), round(bb, 1))
                bulls.insert(0, {"top": bt, "bottom": bb, "start_idx": bl,
                    "start_time": df.index[bl], "obVolume": ov, "vol_pct": vpct,
                    "fut_vol_pct": 0.0, "type": "Bull",
                    "breaker": False, "break_idx": None, "key": key})
                if len(bulls) > max_obs:
                    bulls.pop()

        if last_bot and C[i] < last_bot["y"] and not last_bot["crossed"]:
            last_bot["crossed"] = True
            s, e = last_bot["x"] + 1, i - 1
            if s <= e:
                sh = H[s:e+1]; sl = L[s:e+1]
                rp = int(np.argmax(sh))
                bt, bb, bl = float(sh.max()), float(sl[rp]), s + rp
            else:
                fi = min(last_bot["x"] + 1, n - 1)
                bt, bb, bl = float(H[fi]), float(L[fi]), fi
            body_lo = min(float(O[bl]), float(C[bl]))
            body_hi = max(float(O[bl]), float(C[bl]))
            bb = min(bb, body_lo); bt = max(bt, body_hi)
            ov   = sum(int(V[max(0, i-k)]) for k in range(3))
            vpct = round(ov / total_vol * 100, 1)
            av   = float(atr.iloc[i]) if not np.isnan(atr.iloc[i]) else 0.0
            if av == 0.0 or abs(bt - bb) <= av * max_atr_mult:
                key = (round(bt, 1), round(bb, 1))
                bears.insert(0, {"top": bt, "bottom": bb, "start_idx": bl,
                    "start_time": df.index[bl], "obVolume": ov, "vol_pct": vpct,
                    "fut_vol_pct": 0.0, "type": "Bear",
                    "breaker": False, "break_idx": None, "key": key})
                if len(bears) > max_obs:
                    bears.pop()

    return bulls, bears


# ════════════════════════════════════════════════════════════════════════════════
# LIQUIDITY SWEEP DETECTION  (lookback fixed: 5 → 15 bars, Bug 5)
# ════════════════════════════════════════════════════════════════════════════════

def detect_liquidity_sweeps(df: pd.DataFrame, lookback: int = 5) -> list:
    if df.empty or len(df) < lookback + 2:
        return []
    H = df["High"].values; L = df["Low"].values; C = df["Close"].values
    n = len(df); sweeps = []
    for i in range(lookback, n - 1):
        window_H  = H[i - lookback:i]
        window_L  = L[i - lookback:i]
        swing_hi  = float(window_H.max())
        swing_lo  = float(window_L.min())
        if H[i] > swing_hi and C[i] < swing_hi:
            sweeps.append({"bar_idx": i, "type": "sweep_high",
                           "swept_level": round(swing_hi, 2)})
        if L[i] < swing_lo and C[i] > swing_lo:
            sweeps.append({"bar_idx": i, "type": "sweep_low",
                           "swept_level": round(swing_lo, 2)})
    return sweeps


# ════════════════════════════════════════════════════════════════════════════════
# DATA INTELLIGENCE  (replaces hermes_brain — pure data confirmations, no AI)
# ════════════════════════════════════════════════════════════════════════════════

def _score_sweep_quality(df: pd.DataFrame, sig: dict, sweep_by_bar: dict) -> int:
    """
    0-20 pts: how clean was the liquidity sweep that preceded this signal?
    Strong rejection wick + volume spike = institutional sweep = higher score.
    """
    bar_idx = sig.get("bar_idx", len(df) - 1)
    C = df["Close"].values; H = df["High"].values
    L = df["Low"].values;   V = df["Volume"].values
    avg_vol = float(V[max(0, bar_idx - 20):bar_idx].mean()) if bar_idx >= 5 else 1.0

    no_vol_instrument = avg_vol == 0
    best = 5  # base score
    for bi in range(max(0, bar_idx - SWEEP_LOOKBACK), bar_idx + 1):
        if bi not in sweep_by_bar:
            continue
        for sw in sweep_by_bar[bi]:
            if bi >= len(H):
                continue
            bar_rng  = float(H[bi] - L[bi])
            body     = abs(float(C[bi]) - (float(H[bi]) + float(L[bi])) / 2)
            wick_sc  = min(10, int(bar_rng / max(1, body) * 2)) if bar_rng > 0 else 0
            if no_vol_instrument:
                vol_sc = 0  # no volume from Kite for indices — wick score only
            else:
                vol_sc = min(10, int(V[bi] / max(1, avg_vol) * 4)) if avg_vol > 0 else 0
            sc       = wick_sc + vol_sc
            if sc > best:
                best = sc
    return min(20, best)


def _has_htf_ob_confluence(sig: dict, bulls_htf: list, bears_htf: list) -> bool:
    """True if the 5m entry price overlaps with a 15m Order Block (OB confluence)."""
    entry     = sig.get("entry", 0)
    direction = sig.get("direction", "")
    if direction == "BUY":
        return any(
            not ob.get("breaker") and ob["bottom"] <= entry <= ob["top"] * 1.02
            for ob in bulls_htf
        )
    else:
        return any(
            not ob.get("breaker") and ob["bottom"] * 0.98 <= entry <= ob["top"]
            for ob in bears_htf
        )


def score_signal(sig: dict, df_5m: pd.DataFrame,
                 htf_bias: str, bulls_htf: list, bears_htf: list,
                 sweep_by_bar: dict, vix: float = 0.0) -> tuple:
    """
    Score 0-100 using pure data confirmations. No AI or ML.
    Returns (score: int, reasons: list[str])

    Breakdown:
      30 pts — 15m HTF bias alignment
      25 pts — OB volume quality (% of session volume)
      20 pts — Liquidity sweep quality (wick + volume spike)
      15 pts — OB confluence on 15m (HTF OB at same price level)
      10 pts — Risk/Reward quality (T2 RR)
      ±5 pts — India VIX adjustment (12-18 = ideal = +5, >22 = noisy = -5)
    """
    direction = sig.get("direction", "")
    score = 0
    reasons = []

    # Indices (NIFTY/SENSEX/BANKNIFTY) carry zero volume from Kite — use structure-only scoring
    _no_vol = float(df_5m["Volume"].sum()) == 0

    # ── 1. HTF Bias (15m) — 30 pts ─────────────────────────────────────────────
    if htf_bias == direction:
        score += 30
        reasons.append(f"HTF 15m={htf_bias} ✓ +30")
    elif htf_bias == "NEUTRAL":
        score += 10
        reasons.append("HTF neutral +10")
    else:
        score -= 10
        reasons.append(f"HTF AGAINST ({htf_bias}) -10")

    # ── 2. OB Volume Quality — 25 pts (skipped for index instruments, no vol from Kite) ──
    if not _no_vol:
        vol = sig.get("ob_vol_pct", 0) or 0
        if vol >= 40:
            score += 25; reasons.append(f"Premium OB vol={vol:.0f}% +25")
        elif vol >= 25:
            score += 18; reasons.append(f"Strong OB vol={vol:.0f}% +18")
        elif vol >= 15:
            score += 10; reasons.append(f"Moderate OB vol={vol:.0f}% +10")
        elif vol >= 10:
            score += 5;  reasons.append(f"Weak OB vol={vol:.0f}% +5")
        else:
            reasons.append(f"Low OB vol ({vol:.0f}%) +0")

    # ── 3. Sweep Quality — 20 pts ──────────────────────────────────────────────
    sw_sc = _score_sweep_quality(df_5m, sig, sweep_by_bar)
    score += sw_sc
    reasons.append(f"Sweep quality={sw_sc}/20")

    # ── 4. HTF OB Confluence — 15 pts ──────────────────────────────────────────
    if _has_htf_ob_confluence(sig, bulls_htf, bears_htf):
        score += 15
        reasons.append("HTF 15m OB confluence ✓ +15")
    else:
        reasons.append("No HTF OB confluence +0")

    # ── 5. R:R Quality — 10 pts ────────────────────────────────────────────────
    rr = sig.get("rr2", 0) or 0
    if rr >= 3.0:
        score += 10; reasons.append(f"RR={rr:.1f} excellent +10")
    elif rr >= 2.0:
        score += 7;  reasons.append(f"RR={rr:.1f} good +7")
    elif rr >= 1.5:
        score += 3;  reasons.append(f"RR={rr:.1f} ok +3")
    else:
        reasons.append(f"RR={rr:.1f} poor +0")

    # ── 6. India VIX ± 5 pts ───────────────────────────────────────────────────
    if vix > 0:
        if 12.0 <= vix <= 18.0:
            score += 5
            reasons.append(f"VIX={vix:.1f} ideal +5")
        elif vix > 25.0:
            score -= 10
            reasons.append(f"VIX={vix:.1f} extreme PANIC -10")
        elif vix > 22.0:
            score -= 5
            reasons.append(f"VIX={vix:.1f} high vol -5")
        elif vix > 18.0:
            reasons.append(f"VIX={vix:.1f} elevated +0")
        else:
            reasons.append(f"VIX={vix:.1f} very low (thin) +0")
    else:
        reasons.append("VIX unknown")

    return max(0, min(100, score)), reasons


# ════════════════════════════════════════════════════════════════════════════════
# SMC_FVG — Fair Value Gap detection & signals
# ════════════════════════════════════════════════════════════════════════════════

def find_fvg(df: pd.DataFrame, lookback: int = 40) -> list:
    """
    3-candle imbalance (Fair Value Gap).
    Bullish FVG: df[i].high < df[i+2].low  (gap up — price left unfilled space)
    Bearish FVG: df[i].low  > df[i+2].high (gap down)
    Only gaps >= 3 pts (noise filter) and not yet mitigated are returned.
    Mitigation is checked from formation to the end of the passed df — no
    lookahead since the caller controls what slice is passed.
    """
    result = []
    n = len(df)
    for offset in range(2, min(lookback + 2, n)):
        i = n - 1 - offset
        if i < 0:
            break
        c0h = float(df["High"].iloc[i])
        c0l = float(df["Low"].iloc[i])
        c2h = float(df["High"].iloc[i + 2])
        c2l = float(df["Low"].iloc[i + 2])

        if c2l > c0h and (c2l - c0h) >= 3.0:          # Bullish FVG
            top, bot = c2l, c0h
            mid = (top + bot) / 2
            recent_low = float(df["Low"].iloc[i + 2:].min())
            if recent_low <= bot:                       # fully mitigated — skip
                continue
            result.append({"type": "bullish", "top": top, "bottom": bot, "mid": mid,
                           "size": top - bot, "bar_idx": i,
                           "start_time": df.index[i].isoformat(),
                           "end_time":   df.index[i + 2].isoformat(),
                           "mitigated":  recent_low <= mid})

        elif c0l > c2h and (c0l - c2h) >= 3.0:        # Bearish FVG
            top, bot = c0l, c2h
            mid = (top + bot) / 2
            recent_high = float(df["High"].iloc[i + 2:].max())
            if recent_high >= top:                      # fully mitigated — skip
                continue
            result.append({"type": "bearish", "top": top, "bottom": bot, "mid": mid,
                           "size": top - bot, "bar_idx": i,
                           "start_time": df.index[i].isoformat(),
                           "end_time":   df.index[i + 2].isoformat(),
                           "mitigated":  recent_high >= mid})
    return result


def generate_fvg_signals(df: pd.DataFrame, fvgs: list, htf_bias: str) -> list:
    """
    Signal fires when price retraces inside an unmitigated FVG
    that aligns with HTF bias.
    Entry = 50% level of FVG; SL = far edge + 50% of gap size; T2 = 1:2 RR.
    """
    if df.empty or not fvgs:
        return []
    cur = float(df["Close"].iloc[-1])
    signals = []
    for fvg in fvgs[:8]:
        top, bot, mid = fvg["top"], fvg["bottom"], fvg["mid"]
        if fvg["mitigated"]:
            continue
        if fvg["type"] == "bullish" and htf_bias in ("BUY", "NEUTRAL"):
            if bot <= cur <= top:                        # price inside gap
                sl   = bot - (top - bot) * 0.5
                risk = mid - sl
                if risk <= 0:
                    continue
                signals.append({
                    "direction":  "BUY",
                    "strategy":   "SMC_FVG",
                    "entry":      round(mid, 2),
                    "sl":         round(sl, 2),
                    "sl_ob":      round(bot, 2),
                    "t1":         round(mid + risk, 2),
                    "t2":         round(mid + risk * 2, 2),
                    "t3":         round(mid + risk * 3, 2),
                    "t4":         round(mid + risk * 4, 2),
                    "risk_pts":   round(risk, 2),
                    "rr2":        round(risk * 2 / risk, 1),
                    "ob_vol_pct": 0,
                    "trigger":    "fvg_retest",
                    "bar_time":   fvg["end_time"],   # FVG formation bar — stable dedup key
                    "exit_reason": None,
                    "trail_init": round(sl, 2),
                })
                break
        elif fvg["type"] == "bearish" and htf_bias in ("SELL", "NEUTRAL"):
            if bot <= cur <= top:
                sl   = top + (top - bot) * 0.5
                risk = sl - mid
                if risk <= 0:
                    continue
                signals.append({
                    "direction":  "SELL",
                    "strategy":   "SMC_FVG",
                    "entry":      round(mid, 2),
                    "sl":         round(sl, 2),
                    "sl_ob":      round(top, 2),
                    "t1":         round(mid - risk, 2),
                    "t2":         round(mid - risk * 2, 2),
                    "t3":         round(mid - risk * 3, 2),
                    "t4":         round(mid - risk * 4, 2),
                    "risk_pts":   round(risk, 2),
                    "rr2":        round(risk * 2 / risk, 1),
                    "ob_vol_pct": 0,
                    "trigger":    "fvg_retest",
                    "bar_time":   fvg["end_time"],   # FVG formation bar — stable dedup key
                    "exit_reason": None,
                    "trail_init": round(sl, 2),
                })
                break
    return signals


# ════════════════════════════════════════════════════════════════════════════════
# SMC_BRK — Breaker Block signals (failed OBs that flip polarity)
# ════════════════════════════════════════════════════════════════════════════════

def generate_breaker_signals(df: pd.DataFrame, bulls: list, bears: list,
                             htf_bias: str) -> list:
    """
    A breaker block is a former OB that price has traded through — invalidated.
    Bullish OB broken to downside → bearish breaker → sell when price retests from below.
    Bearish OB broken to upside  → bullish breaker → buy when price retests from above.
    In detect_order_blocks() these are already tagged with breaker=True.
    """
    if df.empty:
        return []
    cur = float(df["Close"].iloc[-1])
    signals = []

    # Bearish breakers (former bullish OBs that got broken) → SELL on retest
    for ob in bulls:
        if not ob.get("breaker"):
            continue
        top, bot = ob["top"], ob["bottom"]
        if htf_bias not in ("SELL", "NEUTRAL"):
            continue
        if bot <= cur <= top + (top - bot) * 0.3:  # price retesting from below
            mid  = (top + bot) / 2
            sl   = top + (top - bot) * 0.5
            risk = sl - mid
            if risk <= 0:
                continue
            signals.append({
                "direction":  "SELL",
                "strategy":   "SMC_BRK",
                "entry":      round(mid, 2),
                "sl":         round(sl, 2),
                "sl_ob":      round(top, 2),
                "t1":         round(mid - risk, 2),
                "t2":         round(mid - risk * 2, 2),
                "t3":         round(mid - risk * 3, 2),
                "t4":         round(mid - risk * 4, 2),
                "risk_pts":   round(risk, 2),
                "rr2":        2.0,
                "ob_vol_pct": ob.get("vol_pct", 0),
                "trigger":    "breaker_retest",
                "bar_time":   ob["start_time"].isoformat() if hasattr(ob["start_time"], "isoformat") else str(ob["start_time"]),
                "exit_reason": None,
                "trail_init": round(sl, 2),
            })
            break

    # Bullish breakers (former bearish OBs that got broken) → BUY on retest
    for ob in bears:
        if not ob.get("breaker"):
            continue
        top, bot = ob["top"], ob["bottom"]
        if htf_bias not in ("BUY", "NEUTRAL"):
            continue
        if bot - (top - bot) * 0.3 <= cur <= top:  # price retesting from above
            mid  = (top + bot) / 2
            sl   = bot - (top - bot) * 0.5
            risk = mid - sl
            if risk <= 0:
                continue
            signals.append({
                "direction":  "BUY",
                "strategy":   "SMC_BRK",
                "entry":      round(mid, 2),
                "sl":         round(sl, 2),
                "sl_ob":      round(bot, 2),
                "t1":         round(mid + risk, 2),
                "t2":         round(mid + risk * 2, 2),
                "t3":         round(mid + risk * 3, 2),
                "t4":         round(mid + risk * 4, 2),
                "risk_pts":   round(risk, 2),
                "rr2":        2.0,
                "ob_vol_pct": ob.get("vol_pct", 0),
                "trigger":    "breaker_retest",
                "bar_time":   ob["start_time"].isoformat() if hasattr(ob["start_time"], "isoformat") else str(ob["start_time"]),
                "exit_reason": None,
                "trail_init": round(sl, 2),
            })
            break

    return signals


def score_alt_signal(sig: dict, df_5m: pd.DataFrame,
                     htf_bias: str, vix: float = 0.0) -> tuple:
    """
    Simplified scoring for FVG / Breaker signals (no OB volume component).
    Returns (score 0-100, reasons list).
    """
    score   = 40    # base
    reasons = [f"strategy={sig.get('strategy','?')}"]

    direction = sig["direction"]

    # HTF alignment
    if (direction == "BUY"  and htf_bias == "BUY")  or \
       (direction == "SELL" and htf_bias == "SELL"):
        score += 20; reasons.append("htf_aligned+20")
    elif htf_bias == "NEUTRAL":
        score += 5;  reasons.append("htf_neutral+5")
    else:
        score -= 15; reasons.append("htf_against-15")

    # RR check
    risk = sig.get("risk_pts", 0)
    if risk > 0:
        rr2 = abs(sig["t2"] - sig["entry"]) / risk
        if rr2 >= 2.0:
            score += 10; reasons.append(f"rr2={rr2:.1f}+10")

    # VIX adjustment
    if 12 <= vix <= 18:
        score += 5;  reasons.append("vix_sweet_spot+5")
    elif vix > 22:
        score -= 5;  reasons.append(f"vix_high({vix:.0f})-5")

    # EMA direction agreement
    try:
        e9  = float(df_5m["Close"].ewm(span=9,  adjust=False).mean().iloc[-1])
        e13 = float(df_5m["Close"].ewm(span=13, adjust=False).mean().iloc[-1])
        if direction == "BUY"  and e9 > e13: score += 10; reasons.append("ema_bull+10")
        if direction == "SELL" and e9 < e13: score += 10; reasons.append("ema_bear+10")
    except Exception:
        pass

    return max(0, min(100, score)), reasons


# ════════════════════════════════════════════════════════════════════════════════
# SIGNAL GENERATION  (all 5 bugs fixed)
# ════════════════════════════════════════════════════════════════════════════════

def generate_signals(df, bulls, bears, sweeps=None):
    """
    SMC Entry: Sweep → OB Retest → EMA/ST Trigger.

    Bug fixes applied:
      Bug 2: Entry when price INSIDE OB (c < ob_bottom = reject) not after breakout
      Bug 3: OB touch window = 5 bars before trigger (was 2)
      Bug 4: Soft ST check — block only when ST disagrees all 3 last bars
      Bug 5: Sweep lookback = 15 bars (was 10)
    """
    if df.empty or len(df) < 20:
        return []
    if sweeps is None:
        sweeps = detect_liquidity_sweeps(df)

    # Index data (^NSEI etc.) carries zero volume from Kite — skip vol filter
    _has_volume = float(df["Volume"].sum()) > 0

    C  = df["Close"].values; H = df["High"].values
    L  = df["Low"].values;   ts = df.index
    e9  = calc_ema(df["Close"], EMA_FAST).values
    e13 = calc_ema(df["Close"], EMA_SLOW).values
    st_dir, st_up, st_dn = compute_supertrend(df, ST_PERIOD, ST_MULT)
    atr_arr = compute_atr(df, 14).values
    signals = []; fired = {}

    sweep_by_bar = {}
    for sw in sweeps:
        sweep_by_bar.setdefault(sw["bar_idx"], []).append(sw)

    for i in range(4, len(df)):
        c = C[i]

        # Dead-bar guard
        atr_now = atr_arr[i] if not np.isnan(atr_arr[i]) else 0
        atr_avg = float(np.nanmean(atr_arr[max(0, i-20):i])) if i >= 5 else atr_now
        if atr_avg > 0 and atr_now / atr_avg < 0.20:
            continue

        # ── Trigger: EMA cross (last 6 bars) OR ST flip (last 4 bars) ────────────
        # Widened from 3/2 → 6/4 so OB retests a few bars after the cross still fire.
        cross_bar = None; cross_dir = None
        for k in range(6):
            j = i - k
            if j < 1: break
            if e9[j] > e13[j] and e9[j-1] <= e13[j-1]:
                cross_bar = j; cross_dir = "BUY"; break
            if e9[j] < e13[j] and e9[j-1] >= e13[j-1]:
                cross_bar = j; cross_dir = "SELL"; break

        st_flip_dir = None
        if i >= 4:
            if st_dir[i] == 1  and st_dir[i-4] == -1: st_flip_dir = "BUY"
            if st_dir[i] == -1 and st_dir[i-4] ==  1: st_flip_dir = "SELL"

        trigger_dir = cross_dir or st_flip_dir
        trigger_bar = cross_bar if cross_dir else i
        if trigger_dir is None:
            continue

        # ── Bug 4 Fix: SOFT ST agreement ───────────────────────────────────────
        # For EMA cross triggers: ST always lags in OB-retest setups — don't block.
        # For ST flip triggers: verify the flip is real (not just 1 bar noise).
        if not cross_dir:   # ST flip trigger — check it's sustained
            required_st = 1 if trigger_dir == "BUY" else -1
            st_disagree_count = sum(
                1 for k in range(min(3, i + 1))
                if st_dir[i - k] != required_st
            )
            if st_disagree_count >= 3:  # ST strongly against in all 3 recent bars
                continue

        # ── Bug 5 Fix: Sweep lookback = 15 bars ────────────────────────────────
        sweep_window   = range(max(0, i - SWEEP_LOOKBACK), i + 1)
        required_sweep = "sweep_low" if trigger_dir == "BUY" else "sweep_high"
        sweep_found    = any(
            sw["type"] == required_sweep
            for bi in sweep_window
            for sw in sweep_by_bar.get(bi, [])
        )
        if not sweep_found:
            continue

        # ── Bug 3 Fix: OB touch window = 5 bars ────────────────────────────────
        check_range = range(max(1, trigger_bar - OB_TOUCH_BARS), i + 1)

        if trigger_dir == "BUY":
            for ob in bulls:
                ob_key = ob["key"]
                if ob_key in fired and (i - fired[ob_key]) < 25: continue
                if ob.get("breaker"): continue
                if ob["start_idx"] >= trigger_bar: continue
                if _has_volume and ob.get("vol_pct", 0) < MIN_OB_VOL_PCT: continue
                if (ob["top"] - ob["bottom"]) / max(c, 1) * 100 < 0.10: continue

                touched = any(
                    L[j] <= ob["top"] and H[j] >= ob["bottom"]
                    for j in check_range if j < len(L)
                )
                if not touched: continue

                # Bug 2 Fix: allow entry INSIDE OB (not just above OB top)
                # OLD: if c <= ob["top"]: continue  ← requires breakout = too late
                # NEW: if c < ob["bottom"]: continue ← allow inside-OB entries
                if c < ob["bottom"]: continue

                sl   = min(L[i], L[i-1], L[trigger_bar], ob["bottom"] - 1)
                risk = round(c - sl, 2)
                if risk <= 0: continue

                atr_val  = float(atr_arr[i]) if not np.isnan(atr_arr[i]) else risk
                st_trail = float(st_dn[i])  # Bug 1 Fix: use ST line, not % of price

                above = sorted(
                    [b for b in bears if b["bottom"] > c and not b.get("breaker")],
                    key=lambda b: b["bottom"]
                )
                def _tgt_b(n, mult):
                    return round(above[n]["bottom"], 2) if len(above) > n \
                           else round(c + risk * mult, 2)

                t1 = _tgt_b(0, 1.0); t2 = _tgt_b(1, 2.0)
                t3 = _tgt_b(2, 3.0); t4 = _tgt_b(3, 4.5)

                signals.append({
                    "bar_time":    ts[i].isoformat(), "bar_idx": i,
                    "direction":   "BUY", "entry": float(c),
                    "sl":          float(sl), "sl_ob": float(ob["bottom"]),
                    "trail_init":  float(st_trail),  # ST line = structural trail
                    "t1": t1, "t2": t2, "t3": t3, "t4": t4,
                    "risk_pts":    risk, "atr": round(atr_val, 2),
                    "rr2": round((t2 - c) / risk, 2),
                    "rr3": round((t3 - c) / risk, 2),
                    "ob_top":       ob["top"],
                    "ob_bottom":    ob["bottom"],
                    "ob_vol_pct":   ob.get("vol_pct", 0),
                    "trigger":      "EMA_CROSS" if cross_dir else "ST_FLIP",
                    "sweep_confirmed": True,
                    "st_line":      float(st_dn[i]),
                    "atr_ratio":    round(atr_now / atr_avg, 2) if atr_avg > 0 else 1.0,
                    "exit_bar":     None, "exit_time":   None,
                    "exit_price":   None, "exit_reason": None,
                    "pts_captured": None, "actual_rr":   None,
                })
                fired[ob_key] = i
                break

        elif trigger_dir == "SELL":
            for ob in bears:
                ob_key = ob["key"]
                if ob_key in fired and (i - fired[ob_key]) < 25: continue
                if ob.get("breaker"): continue
                if ob["start_idx"] >= trigger_bar: continue
                if _has_volume and ob.get("vol_pct", 0) < MIN_OB_VOL_PCT: continue
                if (ob["top"] - ob["bottom"]) / max(c, 1) * 100 < 0.10: continue

                touched = any(
                    H[j] >= ob["bottom"] and L[j] <= ob["top"]
                    for j in check_range if j < len(H)
                )
                if not touched: continue

                # Bug 2 Fix (SELL): allow entry inside OB (price below OB top)
                # OLD: if c >= ob["bottom"]: continue  ← requires breakdown below OB
                # NEW: if c > ob["top"]: continue      ← allow inside-OB entries
                if c > ob["top"]: continue

                sl   = max(H[i], H[i-1], H[trigger_bar], ob["top"] + 1)
                risk = round(sl - c, 2)
                if risk <= 0: continue

                atr_val  = float(atr_arr[i]) if not np.isnan(atr_arr[i]) else risk
                st_trail = float(st_up[i])  # Bug 1 Fix: use ST line

                below = sorted(
                    [b for b in bulls if b["top"] < c and not b.get("breaker")],
                    key=lambda b: b["top"], reverse=True
                )
                def _tgt_s(n, mult):
                    return round(below[n]["top"], 2) if len(below) > n \
                           else round(c - risk * mult, 2)

                t1 = _tgt_s(0, 1.0); t2 = _tgt_s(1, 2.0)
                t3 = _tgt_s(2, 3.0); t4 = _tgt_s(3, 4.5)

                signals.append({
                    "bar_time":    ts[i].isoformat(), "bar_idx": i,
                    "direction":   "SELL", "entry": float(c),
                    "sl":          float(sl), "sl_ob": float(ob["top"]),
                    "trail_init":  float(st_trail),
                    "t1": t1, "t2": t2, "t3": t3, "t4": t4,
                    "risk_pts":    risk, "atr": round(atr_val, 2),
                    "rr2": round((c - t2) / risk, 2),
                    "rr3": round((c - t3) / risk, 2),
                    "ob_top":       ob["top"],
                    "ob_bottom":    ob["bottom"],
                    "ob_vol_pct":   ob.get("vol_pct", 0),
                    "trigger":      "EMA_CROSS" if cross_dir else "ST_FLIP",
                    "sweep_confirmed": True,
                    "st_line":      float(st_up[i]),
                    "atr_ratio":    round(atr_now / atr_avg, 2) if atr_avg > 0 else 1.0,
                    "exit_bar":     None, "exit_time":   None,
                    "exit_price":   None, "exit_reason": None,
                    "pts_captured": None, "actual_rr":   None,
                })
                fired[ob_key] = i
                break

    return signals


# ════════════════════════════════════════════════════════════════════════════════
# MTF SIGNAL: 3m OB validation + 5m EMA/ST trigger
# ════════════════════════════════════════════════════════════════════════════════

def generate_signals_3m5m(df_3m: pd.DataFrame, df_5m: pd.DataFrame,
                           bulls_3m: list, bears_3m: list,
                           sweeps_3m: list) -> list:
    """
    3m OB validation + 5m EMA/ST trigger.

    Why: 3m OBs form and validate (price touches + reacts) BEFORE the 5m candle
    even closes. Using 3m for structure and 5m for trigger gives earlier entries
    with better R:R than waiting for 5m EMA to cross.

    Flow:
      1. Check 5m for EMA cross (last 6 bars) or ST flip (last 4 bars)
      2. If trigger exists, check 3m for a valid OB being touched NOW (last 10 bars)
      3. Check sweep on 3m (last 30 bars ≈ 10 x 5m bars)
      4. Signal fires when all three align
    """
    if df_3m.empty or df_5m.empty or len(df_3m) < 10 or len(df_5m) < 10:
        return []

    # ── 5m trigger ───────────────────────────────────────────────────────────
    e9_5  = calc_ema(df_5m["Close"], EMA_FAST).values
    e13_5 = calc_ema(df_5m["Close"], EMA_SLOW).values
    st_dir5, st_up5, st_dn5 = compute_supertrend(df_5m, ST_PERIOD, ST_MULT)
    n5 = len(df_5m)

    cross_dir = None; cross_bar5 = None
    for k in range(6):
        j = n5 - 1 - k
        if j < 1: break
        if e9_5[j] > e13_5[j] and e9_5[j-1] <= e13_5[j-1]:
            cross_bar5 = j; cross_dir = "BUY"; break
        if e9_5[j] < e13_5[j] and e9_5[j-1] >= e13_5[j-1]:
            cross_bar5 = j; cross_dir = "SELL"; break

    st_flip_dir = None
    if n5 >= 4:
        if st_dir5[-1] == 1  and st_dir5[-4] == -1: st_flip_dir = "BUY"
        if st_dir5[-1] == -1 and st_dir5[-4] ==  1: st_flip_dir = "SELL"

    trigger_dir = cross_dir or st_flip_dir
    if trigger_dir is None:
        return []

    # ── 3m structure ─────────────────────────────────────────────────────────
    C3 = df_3m["Close"].values; H3 = df_3m["High"].values; L3 = df_3m["Low"].values
    n3 = len(df_3m); c_now = float(C3[-1])
    atr5 = compute_atr(df_5m, 14).values

    # Sweep check on 3m (last 30 3m bars)
    sweep_by3 = {}
    for sw in sweeps_3m:
        sweep_by3.setdefault(sw["bar_idx"], []).append(sw)
    req_sweep = "sweep_low" if trigger_dir == "BUY" else "sweep_high"
    sweep_ok = any(
        sw["type"] == req_sweep
        for bi in range(max(0, n3 - 30), n3)
        for sw in sweep_by3.get(bi, [])
    )
    if not sweep_ok:
        return []

    signals = []
    atr_now = float(atr5[-1]) if not np.isnan(atr5[-1]) else 0

    if trigger_dir == "BUY":
        for ob in bulls_3m:
            if ob.get("breaker"): continue
            if (ob["top"] - ob["bottom"]) / max(c_now, 1) * 100 < 0.05: continue
            # OB touched in last 10 3m bars
            touched = any(
                L3[j] <= ob["top"] and H3[j] >= ob["bottom"]
                for j in range(max(0, n3 - 10), n3) if j < n3
            )
            if not touched: continue
            if c_now < ob["bottom"]: continue

            sl   = min(float(np.min(L3[max(0, n3-3):n3])), ob["bottom"] - 1)
            risk = round(c_now - sl, 2)
            if risk <= 0: continue

            st_trail = float(st_dn5[-1])
            above = sorted(
                [b for b in bears_3m if b["bottom"] > c_now and not b.get("breaker")],
                key=lambda b: b["bottom"]
            )
            def _tb(n, m): return round(above[n]["bottom"], 2) if len(above) > n else round(c_now + risk * m, 2)
            t1 = _tb(0, 1.0); t2 = _tb(1, 2.0); t3 = _tb(2, 3.0); t4 = _tb(3, 4.5)

            signals.append({
                "bar_time": df_3m.index[-1].isoformat(), "bar_idx": n3 - 1,
                "direction": "BUY", "entry": float(c_now),
                "sl": float(sl), "sl_ob": float(ob["bottom"]),
                "trail_init": float(st_trail),
                "t1": t1, "t2": t2, "t3": t3, "t4": t4,
                "risk_pts": risk, "atr": round(atr_now, 2),
                "rr2": round((t2 - c_now) / risk, 2),
                "rr3": round((t3 - c_now) / risk, 2),
                "ob_top": ob["top"], "ob_bottom": ob["bottom"],
                "ob_vol_pct": ob.get("vol_pct", 0),
                "trigger": "EMA_CROSS" if cross_dir else "ST_FLIP",
                "sweep_confirmed": True,
                "st_line": float(st_trail), "atr_ratio": 1.0,
                "exit_bar": None, "exit_time": None,
                "exit_price": None, "exit_reason": None,
                "pts_captured": None, "actual_rr": None,
                "timeframe": "3m5m",
            })
            break

    elif trigger_dir == "SELL":
        for ob in bears_3m:
            if ob.get("breaker"): continue
            if (ob["top"] - ob["bottom"]) / max(c_now, 1) * 100 < 0.05: continue
            touched = any(
                H3[j] >= ob["bottom"] and L3[j] <= ob["top"]
                for j in range(max(0, n3 - 10), n3) if j < n3
            )
            if not touched: continue
            if c_now > ob["top"]: continue

            sl   = max(float(np.max(H3[max(0, n3-3):n3])), ob["top"] + 1)
            risk = round(sl - c_now, 2)
            if risk <= 0: continue

            st_trail = float(st_up5[-1])
            below = sorted(
                [b for b in bulls_3m if b["top"] < c_now and not b.get("breaker")],
                key=lambda b: b["top"], reverse=True
            )
            def _ts(n, m): return round(below[n]["top"], 2) if len(below) > n else round(c_now - risk * m, 2)
            t1 = _ts(0, 1.0); t2 = _ts(1, 2.0); t3 = _ts(2, 3.0); t4 = _ts(3, 4.5)

            signals.append({
                "bar_time": df_3m.index[-1].isoformat(), "bar_idx": n3 - 1,
                "direction": "SELL", "entry": float(c_now),
                "sl": float(sl), "sl_ob": float(ob["top"]),
                "trail_init": float(st_trail),
                "t1": t1, "t2": t2, "t3": t3, "t4": t4,
                "risk_pts": risk, "atr": round(atr_now, 2),
                "rr2": round((c_now - t2) / risk, 2),
                "rr3": round((c_now - t3) / risk, 2),
                "ob_top": ob["top"], "ob_bottom": ob["bottom"],
                "ob_vol_pct": ob.get("vol_pct", 0),
                "trigger": "EMA_CROSS" if cross_dir else "ST_FLIP",
                "sweep_confirmed": True,
                "st_line": float(st_trail), "atr_ratio": 1.0,
                "exit_bar": None, "exit_time": None,
                "exit_price": None, "exit_reason": None,
                "pts_captured": None, "actual_rr": None,
                "timeframe": "3m5m",
            })
            break

    return signals


# ════════════════════════════════════════════════════════════════════════════════
# BACKTEST WALK-FORWARD
# ════════════════════════════════════════════════════════════════════════════════

def backtest_signals(df, signals):
    if not signals:
        return signals
    C = df["Close"].values; H = df["High"].values; L = df["Low"].values
    ts = df.index; n = len(df)
    rsi_arr  = compute_rsi(df["Close"], 14).values
    st_dir, st_up, st_dn = compute_supertrend(df, ST_PERIOD, ST_MULT)

    for sig in signals:
        ei = sig["bar_idx"]
        if ei is None or ei >= n - 1:
            continue
        entry  = sig["entry"]; sl = sig["sl"]
        t2 = sig["t2"]; t3 = sig["t3"]
        d  = sig["direction"]
        # Bug 1 Fix: backtest uses ST line trail, not flat % trail
        trail = sig.get("trail_init", sl)

        for j in range(ei + 1, n):
            lo, hi, cl = L[j], H[j], C[j]
            rsi_j = rsi_arr[j]

            if d == "BUY":
                # Update ST trail (ratchet up)
                new_st = float(st_dn[j])
                if new_st > trail:
                    trail = new_st

                if not np.isnan(rsi_j) and rsi_j >= RSI_OB_EXIT:
                    sig.update({"exit_bar": j, "exit_time": ts[j].isoformat(),
                        "exit_price": float(cl), "exit_reason": "RSI_OB",
                        "pts_captured": round(cl - entry, 2)}); break
                if lo <= sl:
                    sig.update({"exit_bar": j, "exit_time": ts[j].isoformat(),
                        "exit_price": float(sl), "exit_reason": "SL",
                        "pts_captured": round(sl - entry, 2)}); break
                if cl < trail and j > ei + 1:  # ST trail exit
                    sig.update({"exit_bar": j, "exit_time": ts[j].isoformat(),
                        "exit_price": float(cl), "exit_reason": "ST_TRAIL",
                        "pts_captured": round(cl - entry, 2)}); break
                if hi >= t3:
                    sig.update({"exit_bar": j, "exit_time": ts[j].isoformat(),
                        "exit_price": float(t3), "exit_reason": "T3",
                        "pts_captured": round(t3 - entry, 2)}); break
                if hi >= t2:
                    sig.update({"exit_bar": j, "exit_time": ts[j].isoformat(),
                        "exit_price": float(t2), "exit_reason": "T2",
                        "pts_captured": round(t2 - entry, 2)}); break
            else:
                # Update ST trail (ratchet down)
                new_st = float(st_up[j])
                if new_st < trail:
                    trail = new_st

                if not np.isnan(rsi_j) and rsi_j <= RSI_OS_EXIT:
                    sig.update({"exit_bar": j, "exit_time": ts[j].isoformat(),
                        "exit_price": float(cl), "exit_reason": "RSI_OS",
                        "pts_captured": round(entry - cl, 2)}); break
                if hi >= sl:
                    sig.update({"exit_bar": j, "exit_time": ts[j].isoformat(),
                        "exit_price": float(sl), "exit_reason": "SL",
                        "pts_captured": round(entry - sl, 2)}); break
                if cl > trail and j > ei + 1:  # ST trail exit
                    sig.update({"exit_bar": j, "exit_time": ts[j].isoformat(),
                        "exit_price": float(cl), "exit_reason": "ST_TRAIL",
                        "pts_captured": round(entry - cl, 2)}); break
                if lo <= t3:
                    sig.update({"exit_bar": j, "exit_time": ts[j].isoformat(),
                        "exit_price": float(t3), "exit_reason": "T3",
                        "pts_captured": round(entry - t3, 2)}); break
                if lo <= t2:
                    sig.update({"exit_bar": j, "exit_time": ts[j].isoformat(),
                        "exit_price": float(t2), "exit_reason": "T2",
                        "pts_captured": round(entry - t2, 2)}); break
        else:
            last = float(C[-1])
            sig.update({"exit_bar": n-1, "exit_time": ts[n-1].isoformat(),
                "exit_price": last, "exit_reason": "Open",
                "pts_captured": round((last - entry) if d == "BUY" else (entry - last), 2)})

        r = sig["risk_pts"]
        if r and r > 0 and sig["pts_captured"] is not None:
            sig["actual_rr"] = round(sig["pts_captured"] / r, 2)

    return signals


# ════════════════════════════════════════════════════════════════════════════════
# ORDER PLACEMENT
# ════════════════════════════════════════════════════════════════════════════════

def place_order(opt: dict, lots: int, action: str = "BUY",
                limit_price: float = 0.0) -> Optional[str]:
    try:
        if limit_price <= 0:
            try:
                ltp_data = kite.ltp([f"{opt['exchange']}:{opt['tradingsymbol']}"])
                raw_ltp  = float(list(ltp_data.values())[0]["last_price"])
            except Exception:
                raw_ltp = 0.0
            if raw_ltp > 0:
                limit_price = round(raw_ltp * (1.005 if action == "BUY" else 0.995), 1)

        order_kwargs = dict(
            tradingsymbol=opt["tradingsymbol"],
            exchange=opt["exchange"],
            transaction_type=(kite.TRANSACTION_TYPE_BUY
                              if action == "BUY" else kite.TRANSACTION_TYPE_SELL),
            quantity=opt["lot_size"] * lots,
            product=kite.PRODUCT_NRML,
            variety=kite.VARIETY_REGULAR,
        )
        if limit_price > 0:
            order_kwargs["order_type"] = kite.ORDER_TYPE_LIMIT
            order_kwargs["price"]      = limit_price
        else:
            order_kwargs["order_type"] = kite.ORDER_TYPE_MARKET
            log.warning("[ORDER] LTP unavailable for %s — using MARKET", opt["tradingsymbol"])

        oid = kite.place_order(**order_kwargs)
        log.info("[ORDER] %s %s ×%d lots NRML LIMIT@%.1f → %s",
                 action, opt["tradingsymbol"], lots, limit_price, oid)
        return str(oid)
    except Exception as e:
        log.error("[ORDER ERROR] %s", e)
        return None


def exit_trade_fn(symbol: str, exit_price: float = 0.0, reason: str = "signal"):
    with _trade_lock:
        t = _active_trades.get(symbol)
        if not t:
            return
        ep  = exit_price or t.get("ltp", t["entry_price"])
        d   = t["direction"]
        pts = (ep - t["entry_price"]) if d == "BUY" else (t["entry_price"] - ep)
        pnl_rs = round(pts * t["lot_size"] * t["lots"], 2)
        closed = {**t, "exit_price": ep, "exit_reason": reason,
                  "exit_time": datetime.now(IST).isoformat(),
                  "points": round(pts, 2), "pnl_rs": pnl_rs}
        _closed_trades.insert(0, closed)
        if len(_closed_trades) > 50:
            _closed_trades.pop()
        place_order({
            "tradingsymbol": t["option_symbol"],
            "exchange":      t["option_exchange"],
            "lot_size":      t["lot_size"],
        }, t["lots"], "SELL", limit_price=ep)
        opt_token = t.get("option_token", 0)
        del _active_trades[symbol]

    _ticker_unsubscribe(opt_token)

    with _day_lock:
        _day_pnl["realised_rs"] += pnl_rs
        _day_pnl["trade_count"] += 1

    log.info("[EXIT] %s  %s  pts=%+.1f  pnl=₹%+,.0f", symbol, reason, pts, pnl_rs)


# ════════════════════════════════════════════════════════════════════════════════
# DAY LIMITS
# ════════════════════════════════════════════════════════════════════════════════

def _reset_day():
    with _day_lock:
        today = date.today().isoformat()
        if _day_pnl["date"] != today:
            _day_pnl.update({"realised_rs": 0.0, "trade_count": 0, "date": today})
            _day_targets.update({"trading_halted": False, "halt_reason": None})


def _check_limits() -> tuple:
    _reset_day()
    with _day_lock:
        pt  = _day_targets["profit_target_rs"]
        ml  = _day_targets["max_loss_rs"]
        mt  = _day_targets["max_trades"]
        pnl = _day_pnl["realised_rs"]
        cnt = _day_pnl["trade_count"]
    if pt and pnl >= pt:  return True, f"Profit target ₹{pt:,.0f} reached"
    if ml and pnl <= ml:  return True, f"Max loss ₹{ml:,.0f} breached"
    if mt and cnt >= mt:  return True, f"Max {mt} trades reached"
    return False, None


# ════════════════════════════════════════════════════════════════════════════════
# AUTO TRADE EXECUTION  (Bug 1 fixed: ST line trail instead of % of price)
# ════════════════════════════════════════════════════════════════════════════════

def _run_auto_trade(symbol: str, interval: str, sig: dict, score: int,
                    reasons: list, lots: int):
    halted, _ = _check_limits()
    if halted:
        return
    with _trade_lock:
        if symbol in _active_trades:
            return

    cfg_key  = _index_key(symbol)
    tradeable, cal_reason = is_index_tradeable(cfg_key)
    if not tradeable:
        log.info("[SMC AUTO BLOCK] %s: %s", symbol, cal_reason)
        return

    # ── VIX gate: extreme volatility = skip / reduce ─────────────────────────
    vix   = get_vix()
    v_mul = vix_lot_multiplier(vix)
    if v_mul == 0.0:
        log.warning("[SMC AUTO SKIP] VIX=%.1f > 25 — market panic mode, skipping trade", vix)
        return
    exp_range = vix_expected_range(sig["entry"], vix)
    log.info("[VIX] %.1f → lot_mul=%.2f  expected_daily_range=%.0f pts", vix, v_mul, exp_range)

    opt = get_atm_option(symbol, sig["entry"], sig["direction"])
    if not opt:
        log.error("[SMC AUTO] Option not found for %s", symbol)
        return

    try:
        ltp_raw = kite.ltp([f"{opt['exchange']}:{opt['tradingsymbol']}"])
        opt_ltp = float(list(ltp_raw.values())[0]["last_price"])
    except Exception:
        opt_ltp = 0.0

    computed_lots = calculate_lots(cfg_key, opt["lot_size"], opt_ltp)
    # Apply VIX multiplier (reduces size when market is volatile)
    computed_lots = max(1, int(computed_lots * v_mul))
    if computed_lots <= 0:
        log.warning("[SMC AUTO] Insufficient funds for %s", symbol)
        return

    limit_px = round(opt_ltp * 1.005, 1) if opt_ltp > 0 else 0.0
    oid = place_order(opt, computed_lots, "BUY", limit_price=limit_px)
    if not oid:
        log.error("[SMC AUTO] Order failed for %s", symbol)
        return

    direction   = sig["direction"]
    entry_price = sig["entry"]
    risk_pts    = sig.get("risk_pts") or abs(entry_price - sig["sl"])

    # Bug 1 Fix: initial trail = SuperTrend line (not entry_price * 0.85)
    # For BUY: trail = st_dn value = structural support below price
    # For SELL: trail = st_up value = structural resistance above price
    initial_trail = sig.get("trail_init", sig["sl"])

    with _trade_lock:
        _active_trades[symbol] = {
            "symbol":          symbol,
            "direction":       direction,
            "entry_price":     entry_price,
            "sl":              sig["sl"],
            "sl_ob":           sig.get("sl_ob", sig["sl"]),
            "trail_stop":      initial_trail,  # Bug 1 Fix: ST line
            "t1": sig["t1"],   "t2": sig["t2"],
            "t3": sig["t3"],   "t4": sig["t4"],
            "risk_pts":        round(risk_pts, 2),
            "lots":            computed_lots,
            "lot_size":        opt["lot_size"],
            "option_symbol":   opt["tradingsymbol"],
            "option_exchange": opt["exchange"],
            "option_token":    opt["instrument_token"],
            "order_id":        oid,
            "opened":          datetime.now(IST).isoformat(),
            "ltp":             entry_price,
            "strike":          opt["strike"],
            "opt_type":        opt["opt_type"],
            "expiry":          opt["expiry"],
            "opt_ltp":         opt_ltp,
            "entry_opt_ltp":   opt_ltp,   # stable reference for IV crush calc
            "opt_peak":        opt_ltp,
            "opt_trail_sl":    round(opt_ltp * 0.75, 2) if opt_ltp > 0 else 0.0,
            "interval":        interval,
            "score":           score,
            "score_reasons":   reasons,
            "vix":             vix,
            "exp_range":       exp_range,  # expected pts of daily move at entry time
        }

    log.info(
        "[SMC AUTO] %s %s  option=%s  strike=%s  lots=%d × vix_mul=%.2f  "
        "trail=%.1f  t1=%.0f t2=%.0f  vix=%.1f  exp_range=%.0f pts  score=%d  oid=%s",
        direction, symbol, opt["tradingsymbol"], opt["strike"],
        computed_lots, v_mul, initial_trail,
        sig["t1"], sig["t2"], vix, exp_range, score, oid,
    )
    # Subscribe option token to live ticker for real-time LTP
    _ticker_subscribe(opt["instrument_token"])


# ════════════════════════════════════════════════════════════════════════════════
# BACKGROUND POLLER (one thread per index)
# ════════════════════════════════════════════════════════════════════════════════

def _seconds_to_next_candle(poll_minutes: int) -> float:
    now = datetime.now(IST)
    elapsed = (now.minute % poll_minutes) * 60 + now.second
    return (poll_minutes * 60 - elapsed) + 5


def _update_poller_state(cfg_key: str, **kwargs):
    with _poller_lock:
        if cfg_key not in _poller_state:
            _poller_state[cfg_key] = {"cfg_key": cfg_key, "status": "idle",
                                       "last_run": None, "next_run": None,
                                       "last_signal": None, "last_action": None,
                                       "last_score": None, "run_count": 0}
        _poller_state[cfg_key].update(kwargs)


_last_acted: dict  = {}
_acted_lock = threading.Lock()


def _is_duplicate_signal(cfg_key: str, sig: dict) -> bool:
    key = f"{sig.get('bar_time','?')}+{sig.get('direction','?')}"
    pm  = INDEX_POLL_CFG.get(cfg_key, {}).get("poll_minutes", 5)
    with _acted_lock:
        last = _last_acted.get(cfg_key)
        if not last or last["key"] != key:
            return False
        return (datetime.now(IST) - last["ts"]).total_seconds() < pm * 60 * 2


def _exit_paper_trade(symbol: str, exit_price: float, reason: str):
    with _paper_lock:
        if symbol not in _paper_trades:
            return
        tr = _paper_trades.pop(symbol)
    direction = tr["direction"]
    entry     = tr["entry_price"]
    pts       = (exit_price - entry) if direction == "BUY" else (entry - exit_price)
    lot_size  = tr.get("lot_size", _PAPER_LOT_SIZES.get(symbol, 75))
    opt_pts   = round(pts * _PAPER_DELTA, 2)
    rs_est    = round(opt_pts * lot_size, 0)
    with _paper_day_lock:
        today = date.today().isoformat()
        if _paper_pnl["date"] != today:
            _paper_pnl.update({"realised_pts": 0.0, "realised_rs": 0.0,
                                "trade_count": 0, "wins": 0, "date": today})
        _paper_pnl["realised_pts"] += pts
        _paper_pnl["realised_rs"]  += rs_est
        _paper_pnl["trade_count"]  += 1
        if pts > 0:
            _paper_pnl["wins"] += 1
    log.info("[PAPER EXIT] %s %s  exit=%.1f  pts=%+.1f  opt=%+.1f  rs~=%+.0f  reason=%s",
             direction, symbol, exit_price, pts, opt_pts, rs_est, reason)


def _run_paper_trade(symbol: str, sig: dict, score: int, reasons: list):
    with _paper_lock:
        if symbol in _paper_trades:
            return
    direction     = sig["direction"]
    entry_price   = sig["entry"]
    initial_trail = sig.get("trail_init", sig["sl"])
    lot_size      = _PAPER_LOT_SIZES.get(symbol, 75)
    with _paper_lock:
        _paper_trades[symbol] = {
            "symbol":        symbol,
            "direction":     direction,
            "entry_price":   entry_price,
            "sl":            sig["sl"],
            "trail_stop":    initial_trail,
            "t1": sig["t1"], "t2": sig["t2"],
            "t3": sig["t3"], "t4": sig["t4"],
            "risk_pts":      round(sig.get("risk_pts") or abs(entry_price - sig["sl"]), 2),
            "score":         score,
            "score_reasons": reasons,
            "opened":        datetime.now(IST).isoformat(),
            "lot_size":      lot_size,
            "strategy":      sig.get("strategy", ""),
            "paper_pnl_pts": 0.0,
            "paper_pnl_rs":  0.0,
        }
    log.info("[PAPER ENTRY] %s %s  entry=%.1f  sl=%.1f  t1=%.0f  t2=%.0f  score=%d",
             direction, symbol, entry_price, sig["sl"], sig["t1"], sig["t2"], score)


def _manage_paper_trail(symbol: str, lc: float,
                        st_dn: "np.ndarray", st_up: "np.ndarray"):
    """Trail SL and check exits for an open paper trade. Call every poll cycle."""
    with _paper_lock:
        if symbol not in _paper_trades:
            return
        tr = _paper_trades[symbol]

    direction = tr["direction"]
    entry     = tr["entry_price"]

    if direction == "BUY":
        new_trail = float(st_dn[-1]) if not np.isnan(st_dn[-1]) else tr["trail_stop"]
        if new_trail > tr["trail_stop"]:
            tr["trail_stop"] = new_trail
        if lc <= tr["sl"]:
            _exit_paper_trade(symbol, tr["sl"],    "SL");     return
        if lc < tr["trail_stop"]:
            _exit_paper_trade(symbol, lc,           "ST_TRAIL"); return
        if lc >= tr["t3"]:
            _exit_paper_trade(symbol, tr["t3"],    "T3");     return
        if lc >= tr["t2"]:
            _exit_paper_trade(symbol, tr["t2"],    "T2");     return
        if lc >= tr["t1"]:
            _exit_paper_trade(symbol, tr["t1"],    "T1");     return
    else:
        new_trail = float(st_up[-1]) if not np.isnan(st_up[-1]) else tr["trail_stop"]
        if new_trail < tr["trail_stop"]:
            tr["trail_stop"] = new_trail
        if lc >= tr["sl"]:
            _exit_paper_trade(symbol, tr["sl"],    "SL");     return
        if lc > tr["trail_stop"]:
            _exit_paper_trade(symbol, lc,           "ST_TRAIL"); return
        if lc <= tr["t3"]:
            _exit_paper_trade(symbol, tr["t3"],    "T3");     return
        if lc <= tr["t2"]:
            _exit_paper_trade(symbol, tr["t2"],    "T2");     return
        if lc <= tr["t1"]:
            _exit_paper_trade(symbol, tr["t1"],    "T1");     return

    # Update open P&L
    pts = (lc - entry) if direction == "BUY" else (entry - lc)
    tr["paper_pnl_pts"] = round(pts, 2)
    tr["paper_pnl_rs"]  = round(pts * _PAPER_DELTA * tr.get("lot_size", 65), 0)


def _mark_acted(cfg_key: str, sig: dict):
    key = f"{sig.get('bar_time','?')}+{sig.get('direction','?')}"
    with _acted_lock:
        _last_acted[cfg_key] = {"key": key, "ts": datetime.now(IST)}


def _poll_index(cfg_key: str):
    pcfg   = INDEX_POLL_CFG[cfg_key]
    symbol = pcfg["symbol"]
    pm     = pcfg["poll_minutes"]
    log.info("[POLLER] %s started  interval=%s  poll=%dm", cfg_key, pcfg["interval"], pm)

    while True:
        sleep_secs = _seconds_to_next_candle(pm)
        next_run   = datetime.now(IST) + timedelta(seconds=sleep_secs)
        _update_poller_state(cfg_key, status="sleeping",
                             next_run=next_run.isoformat())
        time.sleep(sleep_secs)

        if not is_market_hours():
            _update_poller_state(cfg_key, status="outside_market_hours")
            continue

        with _index_lock:
            if not _index_enabled.get(cfg_key, True):
                _update_poller_state(cfg_key, status="disabled",
                                     last_action="index disabled by user")
                continue

        tradeable, cal_reason = is_index_tradeable(cfg_key)
        if not tradeable:
            _update_poller_state(cfg_key, status="skipped",
                                 last_action=f"calendar: {cal_reason}")
            continue

        _update_poller_state(cfg_key, status="running",
                             last_run=datetime.now(IST).isoformat(),
                             run_count=_poller_state.get(cfg_key, {}).get("run_count", 0) + 1)

        # ── Fetch candles (5m primary + 15m HTF) ─────────────────────────────
        try:
            df_5m = _get_cached_candles(symbol, "5m")
        except Exception as e:
            _update_poller_state(cfg_key, status="error", last_action=str(e))
            continue

        if df_5m.empty or len(df_5m) < 20:
            _update_poller_state(cfg_key, status="error",
                                 last_action="insufficient 5m data")
            continue

        # ── HTF bias from 15m ─────────────────────────────────────────────────
        htf_bias = get_htf_bias(symbol)

        # ── Which strategies are enabled right now ────────────────────────────
        with _strategy_lock:
            ob_on  = _strategy_cfg["SMC_OB"]["enabled"]
            fvg_on = _strategy_cfg["SMC_FVG"]["enabled"]

        # ── Use only confirmed (closed) candles for signal detection ─────────
        # The last bar from Kite is the live forming candle — EMA/ST values
        # on it change every tick and produce false triggers until close.
        df_5m_conf = df_5m.iloc[:-1] if len(df_5m) > 1 else df_5m

        # ── Compute OBs on confirmed bars ─────────────────────────────────────
        try:
            bulls_5m, bears_5m = detect_order_blocks(df_5m_conf)
            sweeps_5m          = detect_liquidity_sweeps(df_5m_conf)
        except Exception as e:
            _update_poller_state(cfg_key, status="error",
                                 last_action=f"detect error: {e}")
            continue

        # ── Run enabled strategies, score each, pick best candidate ──────────
        vix_val = get_vix()
        v_mul   = vix_lot_multiplier(vix_val)

        # Also fetch 15m OBs for OB confluence scoring + 3m for MTF
        try:
            df_15m = _get_cached_candles(symbol, "15m")
            if not df_15m.empty and len(df_15m) >= 20:
                df_15m_conf  = df_15m.iloc[:-1]
                bulls_15m, bears_15m = detect_order_blocks(df_15m_conf)
            else:
                bulls_15m, bears_15m = [], []
        except Exception:
            bulls_15m, bears_15m = [], []

        try:
            df_3m = _get_cached_candles(symbol, "3m")
            df_3m_conf = df_3m.iloc[:-1] if len(df_3m) > 1 else df_3m
        except Exception:
            df_3m = pd.DataFrame(); df_3m_conf = pd.DataFrame()

        candidates = []   # (score, sig, reasons)

        # SMC_OB — 5m Order Block strategy
        if ob_on:
            try:
                signals = generate_signals(df_5m_conf, bulls_5m, bears_5m, sweeps_5m)
                signals = backtest_signals(df_5m_conf, signals)
                ob_live = [s for s in signals if s.get("exit_reason") in (None, "Open")]
                if ob_live:
                    sweep_by_bar = {}
                    for sw in sweeps_5m:
                        sweep_by_bar.setdefault(sw["bar_idx"], []).append(sw)
                    s = ob_live[-1]
                    s["strategy"] = "SMC_OB"
                    sc, rs = score_signal(s, df_5m_conf, htf_bias,
                                         bulls_15m, bears_15m, sweep_by_bar, vix=vix_val)
                    candidates.append((sc, s, rs))
            except Exception as e:
                log.warning("[POLLER] %s OB error: %s", cfg_key, e)

        # SMC_MTF — 3m OB validation + 5m EMA/ST trigger
        if ob_on and not df_3m_conf.empty and len(df_3m_conf) >= 20:
            try:
                bulls_3m, bears_3m = detect_order_blocks(df_3m_conf)
                sweeps_3m          = detect_liquidity_sweeps(df_3m_conf)
                mtf_sigs = generate_signals_3m5m(df_3m_conf, df_5m_conf,
                                                 bulls_3m, bears_3m, sweeps_3m)
                if mtf_sigs:
                    sweep_by_bar3 = {}
                    for sw in sweeps_3m:
                        sweep_by_bar3.setdefault(sw["bar_idx"], []).append(sw)
                    s = mtf_sigs[-1]
                    s["strategy"] = "SMC_MTF"
                    sc, rs = score_signal(s, df_3m_conf, htf_bias,
                                         bulls_15m, bears_15m, sweep_by_bar3, vix=vix_val)
                    candidates.append((sc, s, rs))
            except Exception as e:
                log.warning("[POLLER] %s MTF error: %s", cfg_key, e)

        # SMC_FVG — Fair Value Gap
        if fvg_on:
            try:
                fvgs     = find_fvg(df_5m_conf)
                fvg_live = generate_fvg_signals(df_5m_conf, fvgs, htf_bias)
                if fvg_live:
                    s = fvg_live[0]
                    sc, rs = score_alt_signal(s, df_5m_conf, htf_bias, vix=vix_val)
                    candidates.append((sc, s, rs))
            except Exception as e:
                log.warning("[POLLER] %s FVG error: %s", cfg_key, e)

        # Push chart refresh regardless of signal
        try:
            socketio.emit("chart_refresh", {"symbol": symbol, "interval": "5m"})
        except Exception:
            pass

        if not candidates:
            _update_poller_state(cfg_key, status="idle_no_signal",
                                 last_action=f"no signal | htf={htf_bias}")
            continue

        # Pick the highest-scoring candidate
        score, sig, reasons = max(candidates, key=lambda x: x[0])

        live_sigs = [sig]   # keep downstream code compatible

        exp_range = vix_expected_range(sig["entry"], vix_val)
        sig["vix"]       = vix_val
        sig["vix_mul"]   = v_mul
        sig["exp_range"] = exp_range
        sig["score"]     = score
        sig["reasons"]   = reasons

        sig_summary = (f"{sig['direction']} bar={sig['bar_time'][:16]} "
                       f"entry={sig['entry']:.0f} vix={vix_val:.1f} score={score}")
        _update_poller_state(cfg_key, last_signal=sig_summary, last_score=score)

        log.info("[POLLER] %s  %s  htf=%s", cfg_key, sig_summary, htf_bias)

        # ── Dedup guard ───────────────────────────────────────────────────────
        if _is_duplicate_signal(cfg_key, sig):
            _update_poller_state(cfg_key, status="idle",
                                 last_action=f"dedup_skip: {sig_summary}")
            continue

        # ── Paper trade trail (runs every poll regardless of auto state) ────────
        lc_now = float(df_5m["Close"].iloc[-1])
        with _paper_lock:
            has_paper = symbol in _paper_trades
        if has_paper:
            try:
                _, st_up_p, st_dn_p = compute_supertrend(df_5m, ST_PERIOD, ST_MULT)
                _manage_paper_trail(symbol, lc_now, st_dn_p, st_up_p)
            except Exception as pe:
                log.warning("[PAPER TRAIL] %s error: %s", symbol, pe)

        # ── Active trade guard ────────────────────────────────────────────────
        with _trade_lock:
            if symbol in _active_trades:
                _update_poller_state(cfg_key, status="holding",
                                     last_action="active trade — no new entry")
                # Trail update for existing trade
                tr = _active_trades[symbol]
                lc = lc_now
                # Bug 1 Fix: ratchet the ST trail line
                try:
                    _, st_up_5m, st_dn_5m = compute_supertrend(df_5m, ST_PERIOD, ST_MULT)
                    if tr["direction"] == "BUY":
                        new_trail = float(st_dn_5m[-1])
                        if new_trail > tr["trail_stop"]:
                            tr["trail_stop"] = new_trail
                            log.info("[TRAIL] %s BUY trail ratchet → %.1f", symbol, new_trail)
                        if lc < tr["trail_stop"]:
                            exit_trade_fn(symbol, lc, "ST_TRAIL")
                    else:
                        new_trail = float(st_up_5m[-1])
                        if new_trail < tr["trail_stop"]:
                            tr["trail_stop"] = new_trail
                            log.info("[TRAIL] %s SELL trail ratchet → %.1f", symbol, new_trail)
                        if lc > tr["trail_stop"]:
                            exit_trade_fn(symbol, lc, "ST_TRAIL")
                except Exception as te:
                    log.warning("[TRAIL] update error: %s", te)

                # IV crush is now handled by the dedicated _iv_crush_monitor thread
                # (runs every 20s using WebSocket LTP — no REST call here)
                continue

        # ── Halted check ──────────────────────────────────────────────────────
        halted, halt_reason = _check_limits()
        if halted:
            _update_poller_state(cfg_key, status="halted",
                                 last_action=f"limits: {halt_reason}")
            continue

        # ── VIX hard gate: panic = no new trades ─────────────────────────────
        if vix_val > 0 and vix_lot_multiplier(vix_val) == 0.0:
            _update_poller_state(cfg_key, status="vix_halt",
                                 last_action=f"VIX={vix_val:.1f}>25 — no new entries")
            log.warning("[POLLER] %s VIX=%.1f PANIC — skipping new entry", cfg_key, vix_val)
            continue

        # ── Minimum score gate (data intelligence replaces Hermes) ───────────
        with _auto_lock:
            cfg_enabled  = _auto_cfg.get("enabled", False)
            min_score    = _auto_cfg.get("min_score", MIN_SIGNAL_SCORE)
            max_lots_cfg = _auto_cfg.get("max_lots", 1)

        if not cfg_enabled:
            with _paper_lock:
                already_open = symbol in _paper_trades
            if not already_open and score >= min_score:
                _run_paper_trade(symbol, sig, score, reasons)
                _mark_acted(cfg_key, sig)
                _update_poller_state(cfg_key, status="paper_trade",
                                     last_action=f"paper {sig['direction']} score={score}")
            else:
                status_msg = "paper trade open" if already_open else f"signal_ready score={score}"
                _update_poller_state(cfg_key, status="paper_watching",
                                     last_action=f"auto off | {status_msg}")
            continue

        if score < min_score:
            _update_poller_state(cfg_key, status="low_score",
                                 last_action=(f"score={score}<{min_score} — "
                                              f"{'; '.join(reasons[:2])}"))
            log.info("[POLLER] %s SKIP low score=%d/%d: %s",
                     cfg_key, score, min_score, "; ".join(reasons))
            continue

        # ── Fire! ─────────────────────────────────────────────────────────────
        log.info("[POLLER] %s FIRING score=%d  reasons: %s",
                 cfg_key, score, "; ".join(reasons))
        _mark_acted(cfg_key, sig)
        _update_poller_state(cfg_key, status="trading",
                             last_action=f"placed {sig['direction']} score={score}")

        threading.Thread(
            target=_run_auto_trade,
            args=(symbol, "5m", sig, score, reasons, max_lots_cfg),
            daemon=True,
        ).start()


# ════════════════════════════════════════════════════════════════════════════════
# WEBSOCKET BROADCASTERS
# ════════════════════════════════════════════════════════════════════════════════

_LTP_KEYS = {
    "^NSEI":    "NSE:NIFTY 50",
    "^NSEBANK": "NSE:NIFTY BANK",
    "SENSEX":   "BSE:SENSEX",
}


def _start_ltp_broadcaster():
    def _run():
        _rest_fallback_counter = 0
        while True:
            time.sleep(1)
            try:
                # Try WS cache first (zero API calls)
                with _ws_ltp_lock:
                    out = {sym: _ws_ltp[tok]
                           for tok, sym in _INDEX_TOKENS.items()
                           if tok in _ws_ltp and _ws_ltp[tok] > 0}
                if not out:
                    # WS not yet connected — REST fallback every 5s
                    _rest_fallback_counter += 1
                    if _rest_fallback_counter < 5:
                        continue
                    _rest_fallback_counter = 0
                    raw = kite.ltp(list(_LTP_KEYS.values()))
                    out = {sym: float(raw[key]["last_price"])
                           for sym, key in _LTP_KEYS.items() if key in raw and raw[key]}
                if out:
                    socketio.emit("ltp", out)
            except Exception as e:
                log.debug("[LTP_BROADCAST] %s", e)
    threading.Thread(target=_run, name="ltp_broadcaster", daemon=True).start()


def _start_status_broadcaster():
    def _run():
        while True:
            time.sleep(5)
            try:
                with _trade_lock:
                    active = {k: {
                        "direction":   v["direction"],
                        "entry_price": v["entry_price"],
                        "sl":          v["sl"],
                        "trail_stop":  v["trail_stop"],
                        "t1": v["t1"], "t2": v["t2"],
                        "t3": v["t3"], "t4": v["t4"],
                        "lots":   v["lots"],
                        "option":    v.get("option_symbol", ""),
                        "score":     v.get("score", 0),
                        "opened":    v.get("opened", ""),
                        "opt_ltp":   round(v.get("opt_ltp", 0), 2),
                        "iv_health": v.get("iv_health"),
                    } for k, v in _active_trades.items()}
                with _day_lock:
                    pnl = dict(_day_pnl)
                with _paper_lock:
                    paper = {k: {
                        "direction":     v["direction"],
                        "entry_price":   v["entry_price"],
                        "sl":            v["sl"],
                        "trail_stop":    v["trail_stop"],
                        "t1": v["t1"],   "t2": v["t2"],
                        "t3": v["t3"],   "t4": v["t4"],
                        "score":         v.get("score", 0),
                        "opened":        v.get("opened", ""),
                        "strategy":      v.get("strategy", ""),
                        "paper_pnl_pts": v.get("paper_pnl_pts", 0.0),
                        "paper_pnl_rs":  v.get("paper_pnl_rs",  0.0),
                    } for k, v in _paper_trades.items()}
                with _paper_day_lock:
                    paper_pnl = dict(_paper_pnl)
                with _poller_lock:
                    pollers = {k: {
                        "status":      v.get("status"),
                        "last_run":    v.get("last_run"),
                        "next_run":    v.get("next_run"),
                        "last_action": v.get("last_action"),
                        "last_score":  v.get("last_score"),
                    } for k, v in _poller_state.items()}
                with _strategy_lock:
                    strats = dict(_strategy_cfg)
                with _index_lock:
                    idx_enabled = dict(_index_enabled)
                with _market_pulse_lock:
                    market_pulse = dict(_market_pulse_cache)
                socketio.emit("status_update", {
                    "active_trades":  active,
                    "paper_trades":   paper,
                    "paper_pnl":      paper_pnl,
                    "closed_trades":  _closed_trades[:10],
                    "day_pnl":        pnl,
                    "pollers":        pollers,
                    "auto_cfg":       _auto_cfg,
                    "strategies":     strats,
                    "index_enabled":  idx_enabled,
                    "market_pulse":   market_pulse,
                })
            except Exception as e:
                log.debug("[STATUS_BROADCAST] %s", e)
    threading.Thread(target=_run, name="status_broadcaster", daemon=True).start()


def _start_affordable_refresher():
    _LOT_SIZES    = {"NIFTY": 65, "BANKNIFTY": 30, "SENSEX": 20}
    _DISPLAY_SLOTS = 5
    _SYM_MAP = {
        "^NSEI":    ("NSE:NIFTY 50",   "NIFTY"),
        "^NSEBANK": ("NSE:NIFTY BANK", "BANKNIFTY"),
        "SENSEX":   ("BSE:SENSEX",     "SENSEX"),
    }

    def _run():
        global _user_name_cache
        # Fetch profile once on startup
        try:
            _user_name_cache = kite.profile().get("user_name", "")
        except Exception:
            pass

        while True:
            try:
                cash = float(kite.margins("equity")["available"]["live_balance"])
                split = cash >= CAPITAL_SPLIT_THRESHOLD
                per_slot = round((cash / _DISPLAY_SLOTS) * _USABLE_FUNDS_PCT if split
                                 else cash * _USABLE_FUNDS_PCT, 0)

                idx_quotes = kite.ltp(["NSE:NIFTY 50", "NSE:NIFTY BANK", "BSE:SENSEX"])
                result = {}
                for underlying, (q_key, cfg_key) in _SYM_MAP.items():
                    try:
                        idx_ltp = float(idx_quotes[q_key]["last_price"])
                        if idx_ltp <= 0:
                            continue
                        opt_ce = get_atm_option(underlying, idx_ltp, "BUY")
                        opt_pe = get_atm_option(underlying, idx_ltp, "SELL")
                        if not opt_ce:
                            continue
                        fetch_syms = [f"{opt_ce['exchange']}:{opt_ce['tradingsymbol']}"]
                        if opt_pe:
                            fetch_syms.append(f"{opt_pe['exchange']}:{opt_pe['tradingsymbol']}")
                        raw = kite.ltp(fetch_syms)
                        ce_sym = f"{opt_ce['exchange']}:{opt_ce['tradingsymbol']}"
                        opt_ltp = float(raw.get(ce_sym, {}).get("last_price", 0))
                        if opt_ltp < 5:
                            continue
                        pe_ltp = 0.0
                        if opt_pe:
                            pe_sym = f"{opt_pe['exchange']}:{opt_pe['tradingsymbol']}"
                            pe_ltp = float(raw.get(pe_sym, {}).get("last_price", 0))
                        ls   = _LOT_SIZES.get(cfg_key, 65)
                        lots = max(0, int(per_slot // (opt_ltp * ls)))
                        skew = "CE>" if opt_ltp > pe_ltp > 0 else ("PE>" if pe_ltp > opt_ltp > 0 else "=")
                        result[cfg_key] = {
                            "lots": lots, "opt_ltp": round(opt_ltp, 1), "lot_size": ls,
                            "pe_ltp": round(pe_ltp, 1), "opt_skew": skew,
                        }
                    except Exception:
                        pass
                with _affordable_lock:
                    _affordable_cache.clear()
                    _affordable_cache.update(result)
            except Exception as e:
                log.debug("[AFFORDABLE] refresh error: %s", e)
            time.sleep(60)

    threading.Thread(target=_run, name="affordable_refresher", daemon=True).start()


def _start_market_pulse_refresher():
    """Fetch OI for ±5 strikes around ATM every 5 min → CE/PE walls + PCR."""
    _Q_MAP = {
        "NIFTY":     "NSE:NIFTY 50",
        "BANKNIFTY": "NSE:NIFTY BANK",
        "SENSEX":    "BSE:SENSEX",
    }

    def _run():
        while True:
            try:
                idx_quotes = kite.ltp(list(_Q_MAP.values()))
                today = datetime.now(IST).date()

                all_syms   = []
                sym_meta   = {}   # tradingsymbol -> (cfg_key, strike, opt_type)
                atm_by_cfg = {}   # cfg_key -> atm strike (needed for directional wall split)

                for cfg_key, q_key in _Q_MAP.items():
                    try:
                        spot = float(idx_quotes[q_key]["last_price"])
                        cfg  = OPTIONS_CFG[cfg_key]
                        gap  = cfg["strike_gap"]
                        exch = cfg["exchange"]
                        atm  = round(spot / gap) * gap
                        atm_by_cfg[cfg_key] = atm
                        strikes = {atm + n * gap for n in range(-5, 6)}

                        insts = _get_instruments(exch)
                        cands = [i for i in insts
                                 if i.get("name", "").upper() == cfg_key
                                 and i.get("expiry") and i["expiry"] >= today
                                 and i.get("instrument_type") in ("CE", "PE")]
                        if not cands:
                            continue
                        near_exp = min(c["expiry"] for c in cands)

                        for i in cands:
                            if i["expiry"] == near_exp and i.get("strike") in strikes:
                                sym = f"{exch}:{i['tradingsymbol']}"
                                all_syms.append(sym)
                                sym_meta[i["tradingsymbol"]] = (
                                    cfg_key, i["strike"], i["instrument_type"]
                                )
                    except Exception:
                        pass

                if not all_syms:
                    time.sleep(300)
                    continue

                quotes = kite.quote(all_syms[:66])   # 11 strikes × 2 types × 3 indices

                ce_oi_map: dict = {}
                pe_oi_map: dict = {}

                for key, q in quotes.items():
                    ts = key.split(":", 1)[-1]
                    if ts not in sym_meta:
                        continue
                    cfg_key, strike, opt_type = sym_meta[ts]
                    oi = q.get("oi", 0) or 0
                    if opt_type == "CE":
                        ce_oi_map.setdefault(cfg_key, {})[strike] = oi
                    else:
                        pe_oi_map.setdefault(cfg_key, {})[strike] = oi

                result = {}
                for cfg_key in ("NIFTY", "BANKNIFTY", "SENSEX"):
                    ce_oi = ce_oi_map.get(cfg_key, {})
                    pe_oi = pe_oi_map.get(cfg_key, {})
                    if not ce_oi and not pe_oi:
                        continue
                    atm = atm_by_cfg.get(cfg_key, 0)
                    # CE wall = max OI at or above ATM (call sellers build resistance above)
                    ce_above = {s: v for s, v in ce_oi.items() if s >= atm}
                    ce_wall  = max(ce_above, key=ce_above.get) if ce_above else (
                               max(ce_oi,   key=ce_oi.get)   if ce_oi else None)
                    # PE wall = max OI at or below ATM (put sellers build support below)
                    pe_below = {s: v for s, v in pe_oi.items() if s <= atm}
                    pe_wall  = max(pe_below, key=pe_below.get) if pe_below else (
                               max(pe_oi,   key=pe_oi.get)   if pe_oi else None)
                    total_ce = sum(ce_oi.values())
                    total_pe = sum(pe_oi.values())
                    pcr      = round(total_pe / total_ce, 2) if total_ce > 0 else 0
                    # PCR interpretation for directional strategies:
                    # < 0.8 = call-heavy/bullish trend day
                    # 0.8–1.2 = balanced / range-bound
                    # > 1.2 = put-heavy / bearish trend or defensive
                    if pcr < 0.8:
                        regime = "TREND↑"
                    elif pcr <= 1.2:
                        regime = "RANGE"
                    else:
                        regime = "TREND↓"
                    result[cfg_key] = {
                        "ce_wall":    ce_wall,
                        "pe_wall":    pe_wall,
                        "ce_wall_oi": ce_oi.get(ce_wall, 0) if ce_wall else 0,
                        "pe_wall_oi": pe_oi.get(pe_wall, 0) if pe_wall else 0,
                        "pcr":        pcr,
                        "regime":     regime,
                    }

                with _market_pulse_lock:
                    _market_pulse_cache.clear()
                    _market_pulse_cache.update(result)
                for ck, rv in result.items():
                    log.info("[MARKET_PULSE] %s  ATM=%s  CE_wall=%s  PE_wall=%s  PCR=%.2f  regime=%s",
                             ck, atm_by_cfg.get(ck), rv["ce_wall"], rv["pe_wall"],
                             rv["pcr"], rv["regime"])

            except Exception as e:
                log.warning("[MARKET_PULSE] refresh error: %s", e)
            time.sleep(300)   # refresh every 5 minutes

    threading.Thread(target=_run, name="market_pulse_refresher", daemon=True).start()


def _start_iv_crush_monitor():
    """Dedicated thread: checks option LTP every 20s for IV crush using WS data.
    Runs independently of the 5-minute candle poll so crush is caught in near-real-time."""

    def _run():
        while True:
            time.sleep(20)
            try:
                with _trade_lock:
                    trades = list(_active_trades.items())

                for symbol, tr in trades:
                    try:
                        token    = tr.get("option_token", 0)
                        curr_opt = _ws_get_ltp(
                            token,
                            f"{tr['option_exchange']}:{tr['option_symbol']}"
                        )
                        if curr_opt <= 0:
                            continue

                        # Get current spot from WS
                        idx_tok  = next(
                            (t for t, s in _INDEX_TOKENS.items() if s == symbol), None
                        )
                        ltp_key  = _LTP_KEYS.get(symbol, "")
                        spot_now = _ws_get_ltp(idx_tok, ltp_key) if idx_tok else _ws_get_ltp(0, ltp_key)
                        if spot_now <= 0:
                            continue

                        # Update live opt_ltp and peak in the trade record
                        with _trade_lock:
                            if symbol in _active_trades:
                                _active_trades[symbol]["opt_ltp"] = curr_opt
                                if curr_opt > _active_trades[symbol].get("opt_peak", 0):
                                    _active_trades[symbol]["opt_peak"] = curr_opt

                        entry_spot = tr["entry_price"]
                        entry_opt  = tr.get("entry_opt_ltp", 0)
                        pts_moved  = (spot_now - entry_spot) if tr["direction"] == "BUY" \
                                     else (entry_spot - spot_now)

                        if pts_moved >= _IV_CRUSH_MIN_PTS and entry_opt > 0:
                            expected_gain = pts_moved * _PAPER_DELTA
                            actual_gain   = curr_opt - entry_opt
                            health = actual_gain / expected_gain if expected_gain > 0 else 1.0
                            with _trade_lock:
                                if symbol in _active_trades:
                                    _active_trades[symbol]["iv_health"] = round(health * 100)
                            if health < _IV_CRUSH_RATIO:
                                log.info(
                                    "[IV CRUSH] %s  pts=%+.1f  opt=%+.1f (exp %+.1f)"
                                    "  health=%.0f%% — exiting",
                                    symbol, pts_moved, actual_gain, expected_gain, health * 100,
                                )
                                exit_trade_fn(symbol, spot_now, "IV_CRUSH")
                    except Exception as e:
                        log.debug("[IV CRUSH MON] %s: %s", symbol, e)
            except Exception as e:
                log.debug("[IV CRUSH MON] outer: %s", e)

    threading.Thread(target=_run, name="iv_crush_monitor", daemon=True).start()


def start_pollers():
    for cfg_key in INDEX_POLL_CFG:
        t = threading.Thread(
            target=_poll_index, args=(cfg_key,),
            name=f"poller_{cfg_key}", daemon=True,
        )
        t.start()
        _poller_threads[cfg_key] = t
        _update_poller_state(cfg_key, status="launched")
        log.info("[POLLER] %s thread launched", cfg_key)


# ════════════════════════════════════════════════════════════════════════════════
# FLASK ROUTES
# ════════════════════════════════════════════════════════════════════════════════

def ser_obs(obs, df):
    n = len(df)
    return [{
        "top":        o["top"],
        "bottom":     o["bottom"],
        "start_time": o["start_time"].isoformat(),
        "end_time":   (df.index[o["break_idx"]].isoformat()
                       if o.get("break_idx") is not None and o["break_idx"] < n
                       else df.index[-1].isoformat()),
        "type":       o["type"],
        "obVolume":   int(o.get("obVolume", 0)),
        "vol_pct":    round(o.get("vol_pct", 0), 1),
        "breaker":    o.get("breaker", False),
    } for o in obs]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/data")
def data_endpoint():
    symbol   = request.args.get("symbol",   "^NSEI")
    interval = request.args.get("interval", "5m")
    try:
        df = _get_cached_candles(symbol, interval)
        if df.empty or len(df) < 20:
            return jsonify({"error": "insufficient data"})

        bulls, bears = detect_order_blocks(df)
        sweeps       = detect_liquidity_sweeps(df)
        signals      = generate_signals(df, bulls, bears, sweeps)
        signals      = backtest_signals(df, signals)

        # Score live signals
        htf_bias = get_htf_bias(symbol)
        try:
            df_15m = _get_cached_candles(symbol, "15m")
            b15, brs15 = detect_order_blocks(df_15m) if not df_15m.empty else ([], [])
        except Exception:
            b15, brs15 = [], []

        sweep_by_bar = {}
        for sw in sweeps:
            sweep_by_bar.setdefault(sw["bar_idx"], []).append(sw)

        cur_vix   = get_vix()
        cur_range = vix_expected_range(
            float(df["Close"].iloc[-1]) if not df.empty else 0.0, cur_vix
        )
        for sig in signals:
            if sig.get("exit_reason") in (None, "Open"):
                sc, rs = score_signal(sig, df, htf_bias, b15, brs15, sweep_by_bar,
                                      vix=cur_vix)
                sig["score"]   = sc
                sig["reasons"] = rs
                sig["vix"]     = cur_vix
                sig["exp_range"] = vix_expected_range(sig["entry"], cur_vix)
                # Flag: is T2 achievable within today's expected VIX range?
                t2_dist = abs(sig.get("t2", 0) - sig.get("entry", 0))
                sig["t2_achievable"] = cur_range > 0 and t2_dist <= cur_range * 1.2

        e9  = calc_ema(df["Close"], EMA_FAST).values.tolist()
        e13 = calc_ema(df["Close"], EMA_SLOW).values.tolist()
        st_dir, st_up, st_dn = compute_supertrend(df, ST_PERIOD, ST_MULT)

        # Show last N bars (default 500 ≈ 1.5 weeks of 5m).
        # Client can pass ?bars=N to see more history.
        n_bars = max(60, min(2000, int(request.args.get("bars", 500))))
        trim   = -n_bars
        with _trade_lock:
            active = dict(_active_trades)

        total = len(signals)
        wins  = sum(1 for s in signals
                    if (s.get("pts_captured") or 0) > 0
                    and s.get("exit_reason") not in (None, "Open"))

        return jsonify({
            "time":     [t.isoformat() for t in df.index[trim:]],
            "open":     df["Open"].values[trim:].tolist(),
            "high":     df["High"].values[trim:].tolist(),
            "low":      df["Low"].values[trim:].tolist(),
            "close":    df["Close"].values[trim:].tolist(),
            "volume":   df["Volume"].values[trim:].tolist(),
            "ema9":     e9[trim:],
            "ema13":    e13[trim:],
            "st_dir":   st_dir[trim:].tolist(),
            "st_up":    st_up[trim:].tolist(),
            "st_dn":    st_dn[trim:].tolist(),
            "bulls":    ser_obs(bulls, df),
            "bears":    ser_obs(bears, df),
            "sweeps":   sweeps[-10:],
            "signals":  signals[-20:],
            "htf_bias": htf_bias,
            "active_trades": active,
            "signal_stats": {
                "total":    total,
                "wins":     wins,
                "win_rate": round(wins / max(1, total) * 100, 1),
            },
            "vix":        cur_vix,
            "vix_mul":    vix_lot_multiplier(cur_vix),
            "exp_range":  cur_range,
        })
    except Exception as e:
        log.exception("data_endpoint error")
        return jsonify({"error": str(e)})


@app.route("/status")
def status_endpoint():
    with _trade_lock:
        active = {k: {
            "direction":   v["direction"],
            "entry_price": v["entry_price"],
            "sl":          v["sl"],
            "trail_stop":  v["trail_stop"],
            "t1": v["t1"], "t2": v["t2"],
            "t3": v["t3"], "t4": v["t4"],
            "lots":    v["lots"],
            "option":  v.get("option_symbol", ""),
            "score":   v.get("score", 0),
            "opened":  v.get("opened", ""),
            "opt_ltp": v.get("opt_ltp", 0),
        } for k, v in _active_trades.items()}
    with _day_lock:
        pnl = dict(_day_pnl)
    with _poller_lock:
        pollers = {k: {
            "status":     v.get("status"),
            "last_run":   v.get("last_run"),
            "next_run":   v.get("next_run"),
            "last_action":v.get("last_action"),
            "last_score": v.get("last_score"),
        } for k, v in _poller_state.items()}
    with _strategy_lock:
        strats = dict(_strategy_cfg)
    return jsonify({
        "active_trades": active,
        "closed_trades": _closed_trades[:10],
        "day_pnl":       pnl,
        "pollers":       pollers,
        "auto_cfg":      _auto_cfg,
        "strategies":    strats,
    })


@app.route("/set_auto", methods=["POST"])
def set_auto():
    data = request.get_json() or {}
    with _auto_lock:
        if "enabled"   in data: _auto_cfg["enabled"]   = bool(data["enabled"])
        if "max_lots"  in data: _auto_cfg["max_lots"]  = max(1, int(data["max_lots"]))
        if "min_score" in data: _auto_cfg["min_score"] = max(0, min(100, int(data["min_score"])))
    log.info("[AUTO CFG] %s", _auto_cfg)
    return jsonify({"ok": True, "auto_cfg": _auto_cfg})


@app.route("/set_limits", methods=["POST"])
def set_limits():
    data = request.get_json() or {}
    with _day_lock:
        if "profit_target_rs" in data:
            v = data["profit_target_rs"]
            _day_targets["profit_target_rs"] = float(v) if v not in (None, "", 0) else None
        if "max_loss_rs" in data:
            v = data["max_loss_rs"]
            _day_targets["max_loss_rs"] = float(v) if v not in (None, "", 0) else None
        if "max_trades" in data:
            v = data["max_trades"]
            _day_targets["max_trades"] = int(v) if v not in (None, "", 0) else None
    return jsonify({"ok": True, "targets": _day_targets})


@app.route("/exit_all", methods=["POST"])
def exit_all():
    with _trade_lock:
        symbols = list(_active_trades.keys())
    for sym in symbols:
        with _trade_lock:
            t = _active_trades.get(sym)
            if t:
                ltp = t.get("opt_ltp", t["entry_price"])
        exit_trade_fn(sym, ltp, "MANUAL_EXIT")
    return jsonify({"ok": True, "exited": symbols})


@app.route("/trade", methods=["POST"])
def manual_trade():
    """Manual trade entry from dashboard."""
    data      = request.get_json() or {}
    symbol    = data.get("symbol", "^NSEI")
    direction = data.get("direction", "BUY")
    lots      = int(data.get("lots", 1))

    try:
        df = _get_cached_candles(symbol, "5m")
        if df.empty or len(df) < 20:
            return jsonify({"error": "no data"})

        bulls, bears = detect_order_blocks(df)
        sweeps       = detect_liquidity_sweeps(df)
        signals      = generate_signals(df, bulls, bears, sweeps)
        live = [s for s in signals if s.get("direction") == direction
                and s.get("exit_reason") in (None, "Open")]
        if not live:
            return jsonify({"error": f"No live {direction} signal found"})

        sig = live[-1]
        threading.Thread(
            target=_run_auto_trade,
            args=(symbol, "5m", sig, 0, ["MANUAL"], lots),
            daemon=True,
        ).start()
        return jsonify({"ok": True, "signal": sig})
    except Exception as e:
        return jsonify({"error": str(e)})


@app.route("/debug_signals")
def debug_signals():
    """Runs the full signal pipeline right now for each enabled index and
    reports every gate: OBs detected, sweeps, EMA/ST trigger, score, block reason."""
    out = {}
    for cfg_key, pcfg in INDEX_POLL_CFG.items():
        symbol   = pcfg["symbol"]
        rep      = {"cfg_key": cfg_key, "symbol": symbol}
        try:
            df_5m = _get_cached_candles(symbol, "5m")
            if df_5m.empty or len(df_5m) < 20:
                rep["error"] = "insufficient data"; out[cfg_key] = rep; continue

            df_conf = df_5m.iloc[:-1]
            rep["bars_5m"]  = len(df_conf)
            rep["last_bar"] = str(df_conf.index[-1])

            htf_bias = get_htf_bias(symbol)
            rep["htf_bias"] = htf_bias

            bulls, bears = detect_order_blocks(df_conf)
            sweeps       = detect_liquidity_sweeps(df_conf)
            rep["bull_obs"]  = len(bulls)
            rep["bear_obs"]  = len(bears)
            rep["sweeps"]    = len(sweeps)

            try:
                df_15m = _get_cached_candles(symbol, "15m")
                df_15c = df_15m.iloc[:-1] if len(df_15m) > 1 else df_15m
                bulls_15m, bears_15m = detect_order_blocks(df_15c)
            except Exception:
                bulls_15m, bears_15m = [], []

            vix_val = get_vix()
            rep["vix"] = vix_val

            signals = generate_signals(df_conf, bulls, bears, sweeps)
            rep["signals_raw"] = len(signals)

            signals = backtest_signals(df_conf, signals)
            live    = [s for s in signals if s.get("exit_reason") in (None, "Open")]
            exited  = [s for s in signals if s.get("exit_reason") not in (None, "Open")]
            rep["signals_live"]   = len(live)
            rep["signals_exited"] = len(exited)

            with _strategy_lock:
                ob_on  = _strategy_cfg["SMC_OB"]["enabled"]
                fvg_on = _strategy_cfg["SMC_FVG"]["enabled"]
            rep["ob_enabled"]  = ob_on
            rep["fvg_enabled"] = fvg_on

            if not live:
                # Dig into why — check last few bars for trigger conditions
                C  = df_conf["Close"].values
                e9  = calc_ema(df_conf["Close"], EMA_FAST).values
                e13 = calc_ema(df_conf["Close"], EMA_SLOW).values
                st_dir, _, _ = compute_supertrend(df_conf, ST_PERIOD, ST_MULT)
                i = len(df_conf) - 1
                last_cross = "none"
                for k in range(5):
                    j = i - k
                    if j < 1: break
                    if e9[j] > e13[j] and e9[j-1] <= e13[j-1]: last_cross = f"BUY at bar -{k}"; break
                    if e9[j] < e13[j] and e9[j-1] >= e13[j-1]: last_cross = f"SELL at bar -{k}"; break
                sweep_recent = [sw for sw in sweeps if sw["bar_idx"] >= i - 15]
                rep["no_signal_reason"] = {
                    "last_ema_cross": last_cross,
                    "st_last3": [int(st_dir[max(0,i-k)]) for k in range(3)],
                    "sweeps_last15": len(sweep_recent),
                    "sweep_types": list({sw["type"] for sw in sweep_recent}),
                }
            else:
                sweep_by_bar = {}
                for sw in sweeps:
                    sweep_by_bar.setdefault(sw["bar_idx"], []).append(sw)
                scored = []
                for s in live:
                    sc, rs = score_signal(s, df_conf, htf_bias,
                                         bulls_15m, bears_15m, sweep_by_bar, vix=vix_val)
                    with _auto_lock:
                        min_sc = _auto_cfg.get("min_score", MIN_SIGNAL_SCORE)
                    scored.append({
                        "direction": s["direction"],
                        "bar_time":  s["bar_time"][:16],
                        "entry":     s["entry"],
                        "score":     sc,
                        "min_score": min_sc,
                        "pass":      sc >= min_sc,
                        "reasons":   rs,
                    })
                rep["scored_signals"] = scored

        except Exception as e:
            rep["error"] = str(e)
        out[cfg_key] = rep
    return jsonify(out)


@app.route("/market_pulse")
def market_pulse_endpoint():
    """Debug endpoint — shows current OI wall / PCR data in the cache."""
    with _market_pulse_lock:
        data = dict(_market_pulse_cache)
    if not data:
        return jsonify({"status": "empty — refresher hasn't run yet or all OI was zero"})
    return jsonify(data)


@app.route("/db_status")
def db_status():
    """Quick check of SQLite candle store contents."""
    out = {}
    for sym in BACKFILL_SYMBOLS:
        out[sym] = {}
        for iv in BACKFILL_INTERVALS:
            ki    = YF_TO_KITE.get(iv, iv)
            count = candle_store.row_count(sym, iv)
            last  = candle_store.latest_ts(sym, iv)
            out[sym][iv] = {
                "rows":    count,
                "latest":  str(last) if last else None,
            }
    return jsonify(out)


@app.route("/account")
def account():
    try:
        m  = kite.margins()
        eq = m.get("equity", {})
        av = eq.get("available", {})
        ut = eq.get("utilised", {})

        # Real day P&L from Kite positions
        kite_day_pnl   = 0.0
        kite_open_pnl  = 0.0
        kite_total_pnl = 0.0
        try:
            pos      = kite.positions()
            day_pos  = pos.get("day", [])
            kite_day_pnl   = sum(float(p.get("realised",   0)) for p in day_pos)
            kite_open_pnl  = sum(float(p.get("unrealised", 0)) for p in day_pos)
            kite_total_pnl = kite_day_pnl + kite_open_pnl
        except Exception:
            pass

        live_bal  = float(av.get("live_balance", 0))
        split     = live_bal >= CAPITAL_SPLIT_THRESHOLD
        per_slot  = round((live_bal / 5) * _USABLE_FUNDS_PCT if split
                          else live_bal * _USABLE_FUNDS_PCT, 0)

        with _affordable_lock:
            affordable = dict(_affordable_cache)

        return jsonify({
            "live_balance":   live_bal,
            "cash":           float(av.get("cash", 0)),
            "collateral":     float(av.get("collateral", 0)),
            "intraday_payin": float(av.get("intraday_payin", 0)),
            "used_margin":    float(ut.get("debits", 0)),
            "kite_day_pnl":   round(kite_day_pnl, 2),
            "kite_open_pnl":  round(kite_open_pnl, 2),
            "kite_total_pnl": round(kite_total_pnl, 2),
            "capital_split":  split,
            "per_slot":       per_slot,
            "lot_sizes":      {"NIFTY": 65, "BANKNIFTY": 30, "SENSEX": 20},
            "affordable":     affordable,
            "user_name":      _user_name_cache,
            "day_pnl":        _day_pnl,
        })
    except Exception as e:
        return jsonify({"error": str(e)})


@app.route("/strategies")
def strategies():
    with _strategy_lock:
        return jsonify(_strategy_cfg)


@app.route("/set_strategy", methods=["POST"])
def set_strategy():
    data = request.get_json() or {}
    key     = data.get("strategy")
    enabled = data.get("enabled")
    with _strategy_lock:
        if key in _strategy_cfg and enabled is not None:
            _strategy_cfg[key]["enabled"] = bool(enabled)
            log.info("[STRATEGY] %s → %s", key, enabled)
    with _strategy_lock:
        return jsonify({"ok": True, "strategies": _strategy_cfg})


@app.route("/set_index", methods=["POST"])
def set_index():
    data    = request.get_json() or {}
    key     = data.get("index")       # "NIFTY" / "BANKNIFTY" / "SENSEX"
    enabled = data.get("enabled")
    with _index_lock:
        if key in _index_enabled and enabled is not None:
            _index_enabled[key] = bool(enabled)
            log.info("[INDEX] %s → %s", key, "ON" if enabled else "OFF")
    with _index_lock:
        return jsonify({"ok": True, "index_enabled": dict(_index_enabled)})


# ════════════════════════════════════════════════════════════════════════════════
# STARTUP
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    log.info("=" * 60)
    log.info("SMC Order Block Engine — starting")
    log.info("Strategy: Sweep → OB Retest → EMA/ST Trigger")
    log.info("MTF: 5m signal + 15m bias | Data scoring (no AI)")
    log.info("All 5 bugs fixed | ST-based trail")
    log.info("=" * 60)

    # Init SQLite candle store
    candle_store.init_db()

    # Backfill 90 days in background (skips symbols already present)
    threading.Thread(target=backfill_history, name="backfill", daemon=True).start()

    # Pre-warm in-memory cache from SQLite (non-blocking best-effort)
    try:
        log.info("Pre-warming from SQLite …")
        _get_cached_candles("^NSEI", "5m")
        _get_cached_candles("^NSEI", "15m")
        log.info("Pre-warm done.")
    except Exception as e:
        log.warning("Pre-warm failed: %s", e)

    # Start background pollers and WS broadcasters
    start_pollers()
    _start_ltp_broadcaster()
    _start_ticker()
    _start_status_broadcaster()
    _start_affordable_refresher()
    _start_market_pulse_refresher()
    _start_iv_crush_monitor()

    socketio.run(app, host="0.0.0.0", port=5001, debug=False,
                 use_reloader=False, allow_unsafe_werkzeug=True)
