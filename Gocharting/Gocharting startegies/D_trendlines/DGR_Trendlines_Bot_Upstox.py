import os
import sys
import csv
import gzip
import json
import time
import logging
import datetime

import numpy as np
import pandas as pd
import pandas_ta as ta
import pytz

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = BASE_DIR
while not os.path.exists(os.path.join(_PROJECT_ROOT, "Dhan_auth.py")) and os.path.dirname(_PROJECT_ROOT) != _PROJECT_ROOT:
    _PROJECT_ROOT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
import requests
from urllib.parse import quote

# Upstox variant of DGR_Trendlines_Bot_YF.py: ALL market data comes from
# Upstox ONLY (2026-09-25 explicit instruction, stated repeatedly - no
# Yahoo/NSE fallback; if Upstox itself is down, a data call simply returns
# empty/None and that cycle is skipped). Order placement routes to whichever
# of Upstox/Dhan/Kite has the capital for it (funded_brokers() - also
# 2026-09-25 explicit instruction: "whichever broker has capital, that
# should trade") - and if that top choice can't resolve this exact contract
# in its own instrument master, falls through to the next funded broker
# rather than giving up (2026-09-27 fix). ORDER PLACEMENT HAS NO FALLBACK
# once a broker actually accepts the order, though - if that broker's own
# place_order call itself fails, an entry/exit attempt simply fails
# and retries next cycle, exactly
# like the Dhan bots do when Dhan itself is unavailable.
#
# REAL ORDERS REQUIRE A REGISTERED STATIC IP (confirmed live 2026-09-25:
# UDAPI1154 "static IP restriction", the account's app is already configured
# for 65.2.25.231 - the AWS trading box). Placing an order from anywhere else
# is rejected before it reaches the exchange. DRY_RUN is always safe to run
# from anywhere; only flip DGR_UPSTOX_DRY_RUN=0 on the AWS box.

IST = pytz.timezone("Asia/Kolkata")

LOG_PATH = os.path.join(BASE_DIR, "trendlines_bot_upstox.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, encoding="utf-8")],
)
log = logging.getLogger("trendlines_bot_upstox")

SCRIP_MASTER_FILE = os.path.join(_PROJECT_ROOT, "dhan_scrip_master.csv")
SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
SCRIP_MASTER_MAX_AGE_HOURS = 72

# NSE publishes the derivatives (FO) trading-holiday calendar. Dhan has no
# holiday endpoint of its own (verified 2026-09-23: /holidays, /marketHolidays
# and friends all 404), and without this the "square off the day before
# expiry" rule silently misses whenever that day is a holiday - the market is
# shut, the bot never runs, and the position carries into expiry morning.
# BSE (SENSEX) follows the same national calendar as NSE in practice.
NSE_HOLIDAY_URL = "https://www.nseindia.com/api/holiday-master?type=trading"
HOLIDAY_FILE = os.path.join(BASE_DIR, "nse_holidays.json")
HOLIDAY_MAX_AGE_HOURS = 24 * 7

# DRY_RUN (the default) places NO orders: entries/exits are simulated at the
# live option LTP and journaled to DRYRUN_TRADES_PATH. Set DGR_UPSTOX_DRY_RUN=0
# to trade real money via Upstox - only works from a machine whose IP is
# registered on the Upstox app (see module docstring).
DRY_RUN = os.environ.get("DGR_UPSTOX_DRY_RUN", "1") != "0"
DRYRUN_TRADES_PATH = os.path.join(BASE_DIR, "trendlines_bot_upstox_dryrun_trades.csv")

LOTS_PER_INDEX = {"NIFTY": 3, "BANKNIFTY": 2, "SENSEX": 5}  # matches LOTS_PER_INDEX in the Dhan-based bots
CANDLE_LOOKBACK_DAYS = 10

INDEX_CFG = {
    "NIFTY":     {"strike_gap": 50,  "fut_prefix": "NIFTY",
                  "upstox_key": "NSE_INDEX|Nifty 50",
                  "opt_segment": "NSE_FNO"},
    "BANKNIFTY": {"strike_gap": 100, "fut_prefix": "BANKNIFTY",
                  "upstox_key": "NSE_INDEX|Nifty Bank",
                  "opt_segment": "NSE_FNO",
                  "tl_length": 14, "tl_mult": 2.0, "tl_method": "Stdev"},
    # SENSEX: live on Upstox (checked 2026-09-25: candles land right at the
    # close with no lag, and /v2/option/chain returns real traded prices for
    # BSE_INDEX|SENSEX too - confirmed against a real PE with live volume).
    "SENSEX":    {"strike_gap": 100, "fut_prefix": "SENSEX",
                  "upstox_key": "BSE_INDEX|SENSEX",
                  "opt_segment": "BSE_FNO"},
}

# --- D_Trendlines indicator ---
TL_LENGTH = 14
TL_MULT = 1.6
TL_METHOD = "Atr"  # "Atr", "Stdev", or "Linreg"
EMA_LEN = 13

# --- WaveTrend (LazyBear-style) - computed for parity with the Pine
# indicator's own reference settings, not currently gating the exit
# (2026-09-15: exit simplified to plain close-vs-ema13, matching the
# Pine indicator's emaTrendColor exactly - kept here for future use). ---
WT_CH_LEN = 10
WT_AVG_LEN = 21
WT_SIGNAL_LEN = 4

# --- Directional bias (15-min RSI) ---
BIAS_RSI_LEN = 14
BIAS_TIMEFRAME_MIN = 15
SIGNAL_TIMEFRAME_MIN = 5

# --- Trade rules ---
MAX_BARS = 6
LOOKBACK = 2

SESSION_START = datetime.time(9, 15)  # market open - 2026-09-27 explicit instruction: strategy active from open, not 9:30
SESSION_END = datetime.time(15, 30)
ENTRY_CUTOFF_TIME = datetime.time(14, 45)
# Never carry a position into expiry day: square off EXPIRY_EXIT_DTE days
# before the position's OWN contract expiry, at PRE_EXPIRY_EXIT_TIME.
# Nothing here is tied to a weekday - the date comes from the contract the
# position actually holds (resolve_option_security_id -> the scrip master),
# so whatever day an index expires on, this lands the day before it.
# New entries are separately blocked on expiry day itself via EXPIRY_DATES.
EXPIRY_EXIT_DTE = 1
PRE_EXPIRY_EXIT_TIME = datetime.time(15, 0)
POLL_SECONDS = 10  # observed safe at the current call volume - 3s hit DH-904 rate limits
# Candles are only re-fetched once a new 5m bar is due (2026-09-24: polling
# 10 days of history every cycle hit DH-904 with 3 bots on one account). If
# the source hasn't published the new bar yet, retry no faster than this.
STALE_REFETCH_SEC = 15
MAX_ENTRY_ATTEMPTS = 2  # real orders placed per setup before giving up - stops a failing entry spamming the exchange
# 2 entries per index per day (2026-09-23 decision). The September 1-min
# backtest on real Dhan data: 2/day = +Rs79,477 over 33 trades (78.8% win)
# vs 1/day = +Rs48,986 over 20 (80.0%) - the extra trades were the same
# quality, not bottom-of-the-barrel, and profit scaled with trade count.
MAX_TRADES_PER_DAY = 2

ORDER_TAG = "DTL"
FILL_TIMEOUT_SEC = 10
FILL_POLL_SEC = 1
LIMIT_OFFSET = 1.0  # rupees - matches Auto_trade_dhan.py's own limit-price offset convention


def wilder_rma(series: pd.Series, length: int) -> pd.Series:
    x = series.astype(float).to_numpy()
    out = np.full(len(x), np.nan)
    if len(x) < length:
        return pd.Series(out, index=series.index)
    first = np.nanmean(x[:length])
    out[length - 1] = first
    alpha = 1.0 / length
    for i in range(length, len(x)):
        if np.isnan(x[i]):
            out[i] = out[i - 1]
        elif np.isnan(out[i - 1]):
            out[i] = x[i]
        else:
            out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return pd.Series(out, index=series.index)


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]
    return tr


def atr_tv(df: pd.DataFrame, length: int) -> pd.Series:
    return wilder_rma(true_range(df), length)


def rolling_stdev(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(length, min_periods=length).std(ddof=0)


def rolling_linreg_slope_equivalent(close: pd.Series, length: int) -> pd.Series:
    n = pd.Series(np.arange(len(close), dtype=float), index=close.index)
    sma_src_n = (close * n).rolling(length, min_periods=length).mean()
    sma_src = close.rolling(length, min_periods=length).mean()
    sma_n = n.rolling(length, min_periods=length).mean()
    var_n = n.rolling(length, min_periods=length).var(ddof=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (sma_src_n - sma_src * sma_n).abs() / var_n / 2.0
    return result


def pivot_high(high: pd.Series, length: int) -> pd.Series:
    h = high.to_numpy(dtype=float)
    out = np.full(len(h), np.nan)
    for i in range(2 * length, len(h)):
        center = i - length
        window = h[i - 2 * length: i + 1]
        if np.isfinite(h[center]) and h[center] == np.max(window):
            left = h[center - length: center]
            right = h[center + 1: center + length + 1]
            if np.all(h[center] > left) and np.all(h[center] >= right):
                out[i] = h[center]
    return pd.Series(out, index=high.index)


def pivot_low(low: pd.Series, length: int) -> pd.Series:
    l = low.to_numpy(dtype=float)
    out = np.full(len(l), np.nan)
    for i in range(2 * length, len(l)):
        center = i - length
        window = l[i - 2 * length: i + 1]
        if np.isfinite(l[center]) and l[center] == np.min(window):
            left = l[center - length: center]
            right = l[center + 1: center + length + 1]
            if np.all(l[center] < left) and np.all(l[center] <= right):
                out[i] = l[center]
    return pd.Series(out, index=low.index)

def d_trendlines(df: pd.DataFrame, length: int = 14, mult: float = 1.0, calc_method: str = "Atr", ema_length: int = 13) -> pd.DataFrame:
    if calc_method not in {"Atr", "Stdev", "Linreg"}:
        raise ValueError("calc_method must be Atr, Stdev, or Linreg")

    df = df.reset_index(drop=True)
    src = df["close"].astype(float)

    ph = pivot_high(df["high"].astype(float), length)
    pl = pivot_low(df["low"].astype(float), length)

    if calc_method == "Atr":
        slope = atr_tv(df, length) / length * mult
    elif calc_method == "Stdev":
        slope = rolling_stdev(src, length) / length * mult
    else:
        slope = rolling_linreg_slope_equivalent(src, length) * mult

    n = len(df)
    # na, not 0.0 - a real index price is always > 0, so a 0.0 sentinel
    # made "close > upper - slope_ph*length" trivially true before the
    # first-ever pivot, firing a fake bull_break/bear_break for the whole
    # 2*length-bar warmup.
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    slope_ph = np.full(n, np.nan)
    slope_pl = np.full(n, np.nan)
    upos = np.zeros(n, dtype=int)
    dnos = np.zeros(n, dtype=int)
    trend = np.zeros(n, dtype=int)
    bull_break = np.zeros(n, dtype=bool)
    bear_break = np.zeros(n, dtype=bool)

    for i in range(n):
        s = slope.iloc[i]
        s_val = float(s) if np.isfinite(s) else np.nan

        slope_ph[i] = s_val if np.isfinite(ph.iloc[i]) else (slope_ph[i - 1] if i > 0 else np.nan)
        slope_pl[i] = s_val if np.isfinite(pl.iloc[i]) else (slope_pl[i - 1] if i > 0 else np.nan)

        upper[i] = float(ph.iloc[i]) if np.isfinite(ph.iloc[i]) else (upper[i - 1] - slope_ph[i] if i > 0 else np.nan)
        lower[i] = float(pl.iloc[i]) if np.isfinite(pl.iloc[i]) else (lower[i - 1] + slope_pl[i] if i > 0 else np.nan)

        prev_upos = upos[i - 1] if i > 0 else 0
        prev_dnos = dnos[i - 1] if i > 0 else 0

        if np.isfinite(ph.iloc[i]):
            upos[i] = 0
        elif np.isnan(upper[i]):
            upos[i] = 0
        elif df["close"].iloc[i] > upper[i] - slope_ph[i] * length:
            upos[i] = 1
        else:
            upos[i] = prev_upos

        if np.isfinite(pl.iloc[i]):
            dnos[i] = 0
        elif np.isnan(lower[i]):
            dnos[i] = 0
        elif df["close"].iloc[i] < lower[i] + slope_pl[i] * length:
            dnos[i] = 1
        else:
            dnos[i] = prev_dnos

        trend[i] = trend[i - 1] if i > 0 else 0
        if upos[i] > prev_upos:
            trend[i] = 1
        if dnos[i] > prev_dnos:
            trend[i] = -1

        bull_break[i] = upos[i] > prev_upos
        bear_break[i] = dnos[i] > prev_dnos

    df["upper_raw"] = upper
    df["lower_raw"] = lower
    df["slope_ph"] = slope_ph
    df["slope_pl"] = slope_pl
    df["trend"] = trend
    df["bull_break"] = bull_break
    df["bear_break"] = bear_break
    df["ema13"] = src.ewm(span=ema_length, adjust=False).mean()
    return df


def compute_bias_rsi(df):
    df["rsi"] = ta.rsi(df["close"], length=BIAS_RSI_LEN)
    return df

def _file_age_hours(path):
    if not os.path.exists(path):
        return float("inf")
    return (time.time() - os.path.getmtime(path)) / 3600


def download_and_load_master():
    if _file_age_hours(SCRIP_MASTER_FILE) > SCRIP_MASTER_MAX_AGE_HOURS:
        import urllib.request
        log.info("Downloading Dhan scrip master from %s", SCRIP_MASTER_URL)
        req = urllib.request.Request(SCRIP_MASTER_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            content = r.read().decode("utf-8", errors="replace")
        with open(SCRIP_MASTER_FILE, "w", encoding="utf-8", newline="") as f:
            f.write(content)
    else:
        log.info("Using cached Dhan scrip master (%s)", SCRIP_MASTER_FILE)
    with open(SCRIP_MASTER_FILE, encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def get_lot_size_from_master(master_rows, cfg):
    # datetime.now(IST).date(), never date.today() - "today" must always be
    # the IST trading date, not whatever timezone the host happens to be in
    # (2026-09-27 explicit instruction: this bot must be IST-anchored
    # everywhere, not just on a server that happens to already be IST).
    today = datetime.datetime.now(IST).date()
    parsed = []
    for r in master_rows:
        if r.get("SEM_INSTRUMENT_NAME") != "FUTIDX":
            continue
        if r["SEM_TRADING_SYMBOL"].split("-", 1)[0] != cfg["fut_prefix"]:
            continue
        try:
            expiry = datetime.datetime.strptime(r["SEM_EXPIRY_DATE"].split(" ")[0], "%Y-%m-%d").date()
        except ValueError:
            continue
        if expiry >= today:
            parsed.append((expiry, r))
    if not parsed:
        return None
    parsed.sort(key=lambda t: t[0])
    return int(float(parsed[0][1]["SEM_LOT_UNITS"]))


def get_expiry_dates_from_master(master_rows, cfg):
    """Every OPTIDX expiry date on record for this index - used to decide
    "is today DTE=0", on which no NEW trades are taken. Existing open
    positions still exit normally on an expiry day."""
    dates = set()
    for r in master_rows:
        if r.get("SEM_INSTRUMENT_NAME") != "OPTIDX":
            continue
        if r["SEM_TRADING_SYMBOL"].split("-", 1)[0] != cfg["fut_prefix"]:
            continue
        try:
            dates.add(datetime.datetime.strptime(r["SEM_EXPIRY_DATE"].split(" ")[0], "%Y-%m-%d").date())
        except (ValueError, KeyError):
            continue
    return dates


# ===========================================================================
# NSE trading-holiday calendar
# ===========================================================================
TRADING_HOLIDAYS = set()  # date objects, filled by download_and_load_holidays()


def download_and_load_holidays():
    """Refresh nse_holidays.json from NSE if it's stale, then load it.

    Returns a set of holiday dates, or an EMPTY set if NSE can't be reached
    and there's no usable cache. An empty set is handled explicitly by
    is_trading_day() - it degrades to weekends-only, which is the same
    behaviour as before this function existed, never a crash and never a
    silently wrong "everything is a trading day" assumption."""
    if _file_age_hours(HOLIDAY_FILE) > HOLIDAY_MAX_AGE_HOURS:
        try:
            session = requests.Session()
            session.headers.update({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                              "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.9",
                "Referer": "https://www.nseindia.com/resources/exchange-communication-holidays",
            })
            session.get("https://www.nseindia.com/", timeout=10)  # NSE only answers with its cookies set
            resp = session.get(NSE_HOLIDAY_URL, timeout=10)
            resp.raise_for_status()
            payload = resp.json()
            # "FO" is the derivatives segment - the one these index options trade in.
            rows = payload.get("FO") or payload.get("CM") or []
            dates = sorted({
                datetime.datetime.strptime(r["tradingDate"], "%d-%b-%Y").date().isoformat()
                for r in rows if r.get("tradingDate")
            })
            if not dates:
                raise ValueError("NSE returned no FO/CM holiday rows")
            with open(HOLIDAY_FILE, "w", encoding="utf-8") as f:
                json.dump({"fetched_at": datetime.datetime.now(IST).isoformat(),
                           "source": NSE_HOLIDAY_URL, "holidays": dates}, f, indent=2)
            log.info("NSE holiday calendar refreshed: %d dates -> %s", len(dates), HOLIDAY_FILE)
        except Exception as e:
            log.error("Could not refresh the NSE holiday list (%s) - falling back to the cached copy", e)
    else:
        log.info("Using cached NSE holiday calendar (%s)", HOLIDAY_FILE)

    try:
        with open(HOLIDAY_FILE, encoding="utf-8") as f:
            data = json.load(f)
        holidays = {datetime.date.fromisoformat(d) for d in data.get("holidays", [])}
        upcoming = sorted(d for d in holidays if d >= datetime.datetime.now(IST).date())
        log.info("%d holidays loaded (%d still ahead, next: %s)", len(holidays), len(upcoming),
                 upcoming[0] if upcoming else "none")
        return holidays
    except Exception as e:
        log.error("NO HOLIDAY CALENDAR AVAILABLE (%s) - pre-expiry square-off will only "
                  "skip weekends, so a holiday the day before expiry falls back to exiting "
                  "at the open on expiry day itself", e)
        return set()


def is_trading_day(day):
    """Mon-Fri and not an NSE holiday. With no holiday list loaded this is
    just "not a weekend" - degraded but never wrong in the unsafe direction."""
    return day.weekday() < 5 and day not in TRADING_HOLIDAYS


def trading_day_before(day, n=1):
    """The nth TRADING day strictly before `day` - skipping weekends and
    holidays. This is what makes "square off the day before expiry" correct
    when that day happens to be a holiday: with a Tuesday expiry and a
    Monday holiday it returns the previous Friday, not the dead Monday."""
    found, cursor = 0, day
    for _ in range(30):  # a month of slack is far more than any real holiday run
        cursor -= datetime.timedelta(days=1)
        if is_trading_day(cursor):
            found += 1
            if found >= n:
                return cursor
    return day - datetime.timedelta(days=n)  # pathological calendar - still return something sane


LOT_SIZES = {}
EXPIRY_DATES = {}
MASTER_ROWS = []  # populated once in __main__, read by resolve_option_security_id()

# ===========================================================================
# Upstox - ALL market data (index candles + option prices), for every index -
# NO fallback to any other source (2026-09-25 explicit instruction, stated
# repeatedly: "only Data fetching is from upstox"). A prior version of this
# file fell back to Yahoo candles + NSE's option-chain-v3 when Upstox was
# unavailable - that fallback code is gone; if Upstox itself fails, the
# affected function simply returns empty/None and that cycle is skipped,
# same as every other "no data this cycle" case elsewhere in this bot.
# ===========================================================================
UPSTOX_API = "https://api.upstox.com"
UPSTOX_TOKEN_FILE = os.path.join(_PROJECT_ROOT, "upstox_token.json")  # written by upstox_auth.py
UPSTOX_CHAIN_CACHE_SEC = 5
_UPSTOX = {"token": None}
_UPSTOX_CHAIN_CACHE = {}  # (upstox_key, expiry) -> (fetched_at, rows)
_UPSTOX_HIST_CACHE = {}   # (upstox_key, interval) -> (date, DataFrame of bars BEFORE today)
PRICE_SOURCE = {}         # index -> where the last option price came from (for the status line)

# Upstox's own downloadable instrument master (segment+lot_size per contract) -
# used ONLY as a cross-check that the qty about to be ordered (LOTS_PER_INDEX
# * LOT_SIZES[index], the latter sourced from Dhan's FUTIDX row) matches what
# each broker itself reports for the EXACT option contract being traded, right
# before a real order goes out (see _broker_lot_size / enter_trade). Cached
# like the Dhan scrip master and Kite instrument master below.
UPSTOX_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/complete.json.gz"
UPSTOX_MASTER_CACHE = os.path.join(BASE_DIR, "upstox_option_master_cache.json")
UPSTOX_MASTER_MAX_AGE_HOURS = 24
UPSTOX_OPTION_ROWS = []  # populated once in __main__ by load_upstox_option_master()


def upstox_init():
    """Load today's token and check it against /user/profile. False when
    it's missing, blank, expired, or Upstox is unreachable - there is no
    fallback data source any more, so a False here means this bot simply
    cannot see the market until it's fixed."""
    # Today's token, logging in first (headless Chrome + TOTP) if it's gone stale.
    try:
        import upstox_auth  # Gocharting root, already on sys.path
        upstox_auth.ensure_token()
    except (Exception, SystemExit) as e:
        log.warning("Upstox auto-login skipped/failed: %s", e)
    try:
        with open(UPSTOX_TOKEN_FILE, encoding="utf-8") as f:
            token = json.load(f).get("access_token")
    except (OSError, ValueError):
        token = None
    if not token:
        log.error("Upstox not set up (%s missing) - no data source available", UPSTOX_TOKEN_FILE)
        return False
    try:
        r = requests.get(f"{UPSTOX_API}/v2/user/profile", timeout=10,
                         headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
    except Exception as e:
        log.error("Upstox unreachable (%s) - no data source available", e)
        return False
    if r.status_code != 200:
        log.error("Upstox token rejected (%s) - run upstox_auth.py - no data source available", r.text[:200])
        return False
    _UPSTOX["token"] = token
    log.info("Upstox connected as %s - live candles + option prices from Upstox", (r.json().get("data") or {}).get("user_name"))
    return True


def _upstox_get(path, params=None):
    """GET an Upstox endpoint -> its `data`, or None. A 401 (token expired
    mid-session) switches Upstox off for the rest of the run."""
    if not _UPSTOX["token"]:
        return None
    try:
        r = requests.get(UPSTOX_API + path, params=params, timeout=10,
                         headers={"Authorization": f"Bearer {_UPSTOX['token']}", "Accept": "application/json"})
        if r.status_code == 401:
            _UPSTOX["token"] = None
            log.error("Upstox token expired mid-session - no data source for the rest of this run")
            return None
        j = r.json()
        if r.status_code != 200 or j.get("status") != "success":
            log.warning("Upstox %s failed (%s): %s", path, r.status_code, str(j)[:200])
            return None
        return j.get("data")
    except Exception as e:
        log.warning("Upstox %s failed: %s", path, e)
        return None


def _upstox_candles_df(data):
    rows = [{"ts": pd.Timestamp(c[0]).tz_convert(IST).tz_localize(None),
             "open": c[1], "high": c[2], "low": c[3], "close": c[4]} for c in (data or {}).get("candles") or []]
    return pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"])


def load_candles_upstox(index, cfg, interval):
    """Closed candles over CANDLE_LOOKBACK_DAYS: past days from Upstox's
    historical endpoint (fetched once a day), today from its intraday one.
    Empty DataFrame when Upstox is off or a call fails."""
    empty = pd.DataFrame(columns=["ts", "open", "high", "low", "close"])
    if not _UPSTOX["token"]:
        return empty
    now = datetime.datetime.now(IST)
    key = quote(cfg["upstox_key"], safe="")
    cache_key = (cfg["upstox_key"], interval)
    hist = _UPSTOX_HIST_CACHE.get(cache_key)
    if hist is None or hist[0] != now.date():
        to_d = (now.date() - datetime.timedelta(days=1)).isoformat()
        from_d = (now - datetime.timedelta(days=CANDLE_LOOKBACK_DAYS)).date().isoformat()
        data = _upstox_get(f"/v3/historical-candle/{key}/minutes/{interval}/{to_d}/{from_d}")
        if data is None:
            return empty
        hist = (now.date(), _upstox_candles_df(data))
        _UPSTOX_HIST_CACHE[cache_key] = hist
    data = _upstox_get(f"/v3/historical-candle/intraday/{key}/minutes/{interval}")
    if data is None:
        return empty
    df = pd.concat([hist[1], _upstox_candles_df(data)], ignore_index=True)
    df = df.drop_duplicates("ts").sort_values("ts")
    df = df[df["ts"] + pd.Timedelta(minutes=interval) <= now.replace(tzinfo=None)]  # drop the still-forming bar
    return df.reset_index(drop=True)


def get_index_ltp(cfg):
    """The index's OWN current price - a single lightweight quote call, not
    a candle fetch. Used ONLY for the fast, continuous stop-loss check below
    (see check_fast_stop_loss) so a real position's SL doesn't sit unchecked
    for up to 5 minutes waiting for the next candle to close. None on
    failure - never fabricated, matching every other price function here."""
    data = _upstox_get("/v2/market-quote/ltp", params={"instrument_key": cfg["upstox_key"]})
    if not data:
        return None
    row = next(iter(data.values()), None)
    ltp = row.get("last_price") if row else None
    return float(ltp) if ltp is not None and ltp > 0 else None


def get_upstox_chain(cfg, expiry):
    """Upstox option chain rows for one index+expiry (ISO date), briefly cached."""
    key = (cfg["upstox_key"], expiry)
    hit = _UPSTOX_CHAIN_CACHE.get(key)
    if hit and time.time() - hit[0] < UPSTOX_CHAIN_CACHE_SEC:
        return hit[1]
    rows = _upstox_get("/v2/option/chain", params={"instrument_key": cfg["upstox_key"], "expiry_date": expiry})
    if rows is not None:
        _UPSTOX_CHAIN_CACHE[key] = (time.time(), rows)
    return rows


def get_option_ltp(cfg, strike, opt_type, expiry):
    """Live option LTP from Upstox - the only source, no fallback (see
    module note above). None if Upstox has no traded price for this exact
    strike/type/expiry, or isn't reachable."""
    rows = get_upstox_chain(cfg, expiry) if _UPSTOX["token"] and expiry else None
    for row in rows or []:
        if float(row.get("strike_price", -1)) == float(strike):
            leg = row.get("call_options" if opt_type == "CE" else "put_options") or {}
            ltp = (leg.get("market_data") or {}).get("ltp")
            # ltp == 0 is Upstox's way of saying "hasn't traded" (confirmed
            # live: a contract can show ltp=0.0 while its close_price/bid/ask
            # are all real) - not a genuine zero price. Explicit check
            # (rather than relying on Python's truthy-0) so this reads as an
            # intentional "no real price yet" case, matching this file's own
            # "never fabricate a price" rule everywhere else.
            if ltp is not None and ltp > 0:
                PRICE_SOURCE[cfg["fut_prefix"]] = "Upstox live, spot %s" % row.get("underlying_spot_price", "n/a")
                return float(ltp)
    return None


def resolve_upstox_option_key(cfg, strike, opt_type, expiry):
    """The exact Upstox instrument_key for one contract, straight out of the
    same chain response get_option_ltp() already fetches (cached, so this
    costs no extra call when called right after it) - what order placement
    needs instead of Dhan's numeric security_id."""
    rows = get_upstox_chain(cfg, expiry) if _UPSTOX["token"] and expiry else None
    for row in rows or []:
        if float(row.get("strike_price", -1)) == float(strike):
            leg = row.get("call_options" if opt_type == "CE" else "put_options") or {}
            key = leg.get("instrument_key")
            if key:
                return key
    return None


def load_upstox_option_master():
    """OPTION rows (CE/PE only) for every configured index's fut_prefix,
    across whichever segment each index actually trades on (NSE_FO/BSE_FO) -
    Upstox's own full-exchange instrument snapshot, filtered down and cached
    as a small file so reloading it is instant; the ~4MB compressed original
    is only re-fetched once it's stale. See the UPSTOX_MASTER_* note above -
    this exists purely to cross-check lot_size before an order goes out."""
    if _file_age_hours(UPSTOX_MASTER_CACHE) > UPSTOX_MASTER_MAX_AGE_HOURS:
        log.info("Downloading Upstox instrument master (stale/missing cache)...")
        raw = gzip.decompress(requests.get(UPSTOX_MASTER_URL, timeout=60).content)
        data = json.loads(raw)
        prefixes = tuple(c["fut_prefix"] for c in INDEX_CFG.values())
        rows = [d for d in data if d.get("instrument_type") in ("CE", "PE")
                and str(d.get("trading_symbol", "")).startswith(prefixes)]
        with open(UPSTOX_MASTER_CACHE, "w", encoding="utf-8") as f:
            json.dump(rows, f)
        log.info("Cached %d Upstox option rows -> %s", len(rows), UPSTOX_MASTER_CACHE)
        return rows
    with open(UPSTOX_MASTER_CACHE, encoding="utf-8") as f:
        return json.load(f)


def get_upstox_option_lot_size(cfg, strike, opt_type, expiry):
    """Upstox's own reported lot_size for this exact strike/type/expiry, from
    UPSTOX_OPTION_ROWS - None if the row can't be matched (missing data is
    NOT the same as a mismatch; enter_trade treats the two differently)."""
    try:
        exp_date = datetime.date.fromisoformat(expiry) if isinstance(expiry, str) else expiry
    except (TypeError, ValueError):
        return None
    for r in UPSTOX_OPTION_ROWS:
        if not str(r.get("trading_symbol", "")).startswith(cfg["fut_prefix"]):
            continue
        if r.get("instrument_type") != opt_type:
            continue
        try:
            if float(r.get("strike_price", -1)) != float(strike):
                continue
            row_expiry = datetime.datetime.fromtimestamp(r["expiry"] / 1000, tz=IST).date()
        except (KeyError, TypeError, ValueError):
            continue
        if row_expiry == exp_date:
            return float(r["lot_size"])
    return None


def get_dhan_option_lot_size(cfg, strike, opt_type, expiry):
    """Dhan's own SEM_LOT_UNITS for this exact OPTIDX row - read straight off
    the scrip master, same matching rule as resolve_option_security_id(), so
    this is always the SAME row that would actually be traded."""
    try:
        exp_date = datetime.date.fromisoformat(expiry) if isinstance(expiry, str) else expiry
    except (TypeError, ValueError):
        return None
    for r in MASTER_ROWS:
        if r.get("SEM_INSTRUMENT_NAME") != "OPTIDX":
            continue
        if r["SEM_TRADING_SYMBOL"].split("-", 1)[0] != cfg["fut_prefix"]:
            continue
        if r.get("SEM_OPTION_TYPE") != opt_type:
            continue
        try:
            if float(r["SEM_STRIKE_PRICE"]) != float(strike):
                continue
            row_expiry = datetime.datetime.strptime(r["SEM_EXPIRY_DATE"].split(" ")[0], "%Y-%m-%d").date()
        except (ValueError, KeyError):
            continue
        if row_expiry == exp_date:
            return float(r["SEM_LOT_UNITS"])
    return None


def get_kite_option_lot_size(cfg, strike, opt_type, expiry):
    """Kite's own lot_size column for this exact row in its instrument
    master - same matching rule as kite_resolve_option()."""
    try:
        exp_date = datetime.date.fromisoformat(expiry) if isinstance(expiry, str) else expiry
        master = _kite_master()
        sub = master[
            master["name"].astype(str).str.upper().eq(cfg["fut_prefix"].upper())
            & master["instrument_type"].eq(opt_type)
            & (master["expiry"] == exp_date)
            & (master["strike"] == float(strike))
        ]
        if sub.empty:
            return None
        return float(sub.iloc[0]["lot_size"])
    except Exception as e:
        log.error("get_kite_option_lot_size failed for %s %s %s: %s", strike, opt_type, expiry, e)
        return None


def _broker_lot_size(broker, cfg, strike, opt_type, expiry):
    """The broker's OWN reported lot_size for this exact contract - None if
    it can't be determined (treated as "unverifiable, proceed anyway"), a
    number if it can (treated as a hard gate against LOT_SIZES[index] in
    enter_trade - see the 2026-09-27 pre-live-trading checklist item)."""
    if broker == "upstox":
        return get_upstox_option_lot_size(cfg, strike, opt_type, expiry)
    if broker == "dhan":
        return get_dhan_option_lot_size(cfg, strike, opt_type, expiry)
    if broker == "kite":
        return get_kite_option_lot_size(cfg, strike, opt_type, expiry)
    return None


def resolve_option_security_id(cfg, strike, opt_type):
    """Nearest-unexpired OPTIDX row for this index+strike+CE/PE, from the
    already-cached scrip master - same nearest-expiry pattern as
    get_lot_size_from_master(), filtered to OPTIDX+strike+type instead of
    FUTIDX. Returns (security_id, expiry_date_str) or (None, None) if
    this exact contract isn't listed."""
    today = datetime.datetime.now(IST).date()  # IST, not the host's local date - see get_lot_size_from_master's note
    candidates = []
    for r in MASTER_ROWS:
        if r.get("SEM_INSTRUMENT_NAME") != "OPTIDX":
            continue
        if r["SEM_TRADING_SYMBOL"].split("-", 1)[0] != cfg["fut_prefix"]:
            continue
        if r.get("SEM_OPTION_TYPE") != opt_type:
            continue
        try:
            if float(r["SEM_STRIKE_PRICE"]) != float(strike):
                continue
            expiry = datetime.datetime.strptime(r["SEM_EXPIRY_DATE"].split(" ")[0], "%Y-%m-%d").date()
        except (ValueError, KeyError):
            continue
        if expiry >= today:
            candidates.append((expiry, r))
    if not candidates:
        return None, None
    candidates.sort(key=lambda t: t[0])
    expiry, row = candidates[0]
    return int(row["SEM_SMST_SECURITY_ID"]), str(expiry)


def atm_strike(price, gap):
    # int(x/gap + 0.5) instead of round(x/gap) - Python's round() is
    # round-half-to-even, so an exact tie (price landing precisely on a
    # half-strike-gap boundary) could round DOWN a full strike depending on
    # parity. This always rounds a tie up, matching the conventional
    # "nearest strike" convention every broker/exchange actually uses.
    return int(price / gap + 0.5) * gap


def get_trendline_snapshot(df5, index, cfg):
    """Compute the trendline/EMA13 on closed 5m candles. Returns the latest
    row, or None if there aren't enough candles yet."""
    tl_length = cfg.get("tl_length", TL_LENGTH)
    warmup5 = 2 * tl_length + 5
    if len(df5) < warmup5 + LOOKBACK + 2:
        log.warning("[%s] not enough 5m candles yet (%d) to compute the trendline", index, len(df5))
        return None
    df5 = d_trendlines(df5.copy(), length=tl_length, mult=cfg.get("tl_mult", TL_MULT),
                        calc_method=cfg.get("tl_method", TL_METHOD), ema_length=EMA_LEN)
    return df5.iloc[-1]


def resample_to_15m(df5, now):
    """Build closed 15m candles from closed 5m ones - saves a second history
    call per index. Bins start on the quarter hour (09:15, 09:30...), same as
    Dhan's own 15m bars; a bin is kept only once its window has fully elapsed."""
    if df5.empty:
        return df5
    df15 = (df5.set_index("ts")
               .resample(f"{BIAS_TIMEFRAME_MIN}min")
               .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
               .dropna()
               .reset_index())
    cutoff = now.replace(tzinfo=None) - datetime.timedelta(minutes=BIAS_TIMEFRAME_MIN)
    return df15[df15["ts"] <= cutoff].reset_index(drop=True)


CANDLE_CACHE = {}  # index -> {"df5": DataFrame, "fetched_at": epoch secs}


def get_closed_5m(index, cfg, now):
    """Closed 5m candles from Upstox only (no fallback - see module note),
    fetched only when a newer bar than the cached one should exist - one
    fetch per index per 5 minutes."""
    cached = CANDLE_CACHE.get(index)
    bar = datetime.timedelta(minutes=SIGNAL_TIMEFRAME_MIN)
    now_naive = now.replace(tzinfo=None)
    expected_last = datetime.datetime.combine(now_naive.date(), datetime.time()) + \
        ((now_naive - datetime.datetime.combine(now_naive.date(), datetime.time())) // bar) * bar - bar
    if cached is not None:
        have_latest = not cached["df5"].empty and cached["df5"]["ts"].iloc[-1] >= expected_last
        if have_latest or time.time() - cached["fetched_at"] < STALE_REFETCH_SEC:
            return cached["df5"]
    df5 = load_candles_upstox(index, cfg, SIGNAL_TIMEFRAME_MIN)
    if df5.empty and cached is not None:
        cached["fetched_at"] = time.time()  # back off before retrying a failed call
        return cached["df5"]  # a failed call must not blank out good candles
    CANDLE_CACHE[index] = {"df5": df5, "fetched_at": time.time()}
    return df5


def get_rsi_snapshot(df5, index, now):
    """Latest 15m RSI, from 15m candles resampled out of the 5m ones.
    Returns the value, or None if there aren't enough candles yet."""
    df15 = resample_to_15m(df5, now)
    if len(df15) < BIAS_RSI_LEN + 5:
        log.warning("[%s] not enough 15m candles yet (%d) to compute RSI", index, len(df15))
        return None
    df15 = compute_bias_rsi(df15).dropna(subset=["rsi"]).reset_index(drop=True)
    if df15.empty:
        log.warning("[%s] RSI not available yet", index)
        return None
    return float(df15.iloc[-1]["rsi"])


def get_atm_option_ids(cfg, close):
    """Resolve the CE/PE security_id for the ATM strike at this close price."""
    strike = atm_strike(close, cfg["strike_gap"])
    ce_id, ce_expiry = resolve_option_security_id(cfg, strike, "CE")
    pe_id, pe_expiry = resolve_option_security_id(cfg, strike, "PE")
    return strike, ce_id, ce_expiry, pe_id, pe_expiry


# ===========================================================================
# State - survives restarts, since a position can carry over multiple days
# (no EOD square-off).
# ===========================================================================
# Separate state in dry-run so a later switch to live never inherits a paper position.
STATE_PATH = os.path.join(BASE_DIR, "trendlines_bot_upstox_dryrun_state.json" if DRY_RUN else "trendlines_bot_upstox_state.json")


DRYRUN_CSV_HEADER = ["index", "direction", "strike", "opt_type", "qty", "entry_ts", "entry_price",
                     "exit_ts", "exit_price", "reason", "pnl",
                     "upstox_funds", "upstox_security_id", "upstox_lot_size",
                     "dhan_funds", "dhan_security_id", "dhan_lot_size",
                     "kite_funds", "kite_security_id", "kite_lot_size", "would_choose_broker"]


def journal_dryrun_trade(index, position, exit_price, reason):
    """One CSV row per completed dry-run trade. The upstox_*/dhan_*/kite_*
    columns are the broker_diagnostics() snapshot taken at ENTRY (see
    enter_trade) - what live routing would have done for this exact
    contract, captured for all 3 brokers even though nothing was placed."""
    diag = position.get("broker_diagnostics") or {}

    def col(broker, field):
        return (diag.get(broker) or {}).get(field)

    new_file = not os.path.exists(DRYRUN_TRADES_PATH)
    with open(DRYRUN_TRADES_PATH, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(DRYRUN_CSV_HEADER)
        w.writerow([index, position["direction"], position["strike"], position["opt_type"], position["qty"],
                    position["entry_ts"], position["entry_price"],
                    str(datetime.datetime.now(IST).replace(tzinfo=None)), exit_price, reason,
                    round((exit_price - position["entry_price"]) * position["qty"], 2),
                    col("upstox", "funds"), col("upstox", "security_id"), col("upstox", "lot_size"),
                    col("dhan", "funds"), col("dhan", "security_id"), col("dhan", "lot_size"),
                    col("kite", "funds"), col("kite", "security_id"), col("kite", "lot_size"),
                    diag.get("would_choose")])


def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {}
    for index in INDEX_CFG:
        data.setdefault(index, {"position": None, "pending": None, "pending_entry": None,
                                "trade_date": None, "trades_today": 0, "last_bar_ts": None})
    return data


def save_state(state):
    tmp_path = STATE_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, default=str)
    os.replace(tmp_path, STATE_PATH)


# ===========================================================================
# Order placement - Upstox. UNTESTED AGAINST A REAL FILL as of 2026-09-25:
# field names below (status/filled_quantity/average_price/instrument_token)
# come straight from Upstox's own documented response shapes (get-order-
# details, get-positions), not a live order - this account's static-IP
# restriction (UDAPI1154) blocks placing one from anywhere but the AWS box
# itself, so the FIRST real order this code ever sees will be on AWS. Every
# status string comparison below is intentionally narrow (exact match on
# documented values only) so an unrecognized status logs loudly and keeps
# polling/retrying rather than silently misreading it as filled or dead.
# ===========================================================================
UPSTOX_ORDER_API = "https://api-hft.upstox.com"  # separate low-latency host - NOT api.upstox.com


def _upstox_headers():
    return {"Authorization": f"Bearer {_UPSTOX['token']}", "Accept": "application/json"}


def upstox_get_funds():
    """Available margin (equity segment - what index F&O trades against),
    or None on failure. Never fabricated as 0, which enter_trade() would
    otherwise misread as 'no funds' rather than 'funds unknown'."""
    try:
        r = requests.get(f"{UPSTOX_API}/v2/user/get-funds-and-margin", headers=_upstox_headers(), timeout=10)
        j = r.json()
        if r.status_code != 200 or j.get("status") != "success":
            log.error("Upstox get-funds-and-margin failed: %s", str(j)[:300])
            return None
        return float((j.get("data") or {}).get("equity", {}).get("available_margin", 0) or 0)
    except Exception as e:
        log.error("Upstox get-funds-and-margin raised: %s", e)
        return None


def upstox_place_order(instrument_key, qty, price, transaction_type):
    """One LIMIT order via Upstox. Returns order_id, or None on failure -
    never fabricates an order_id, since a caller journaling a fake one would
    then wait forever on an order that was never actually placed."""
    body = {
        "quantity": qty, "product": "D", "validity": "DAY", "price": price,
        "tag": ORDER_TAG, "instrument_token": instrument_key,
        "order_type": "LIMIT", "transaction_type": transaction_type,
        "disclosed_quantity": 0, "trigger_price": 0, "is_amo": False, "market_protection": -1,
    }
    try:
        r = requests.post(f"{UPSTOX_ORDER_API}/v2/order/place", headers={**_upstox_headers(), "Content-Type": "application/json"},
                          json=body, timeout=15)
        j = r.json()
        if r.status_code != 200 or j.get("status") != "success":
            log.error("Upstox place_order (%s) failed: %s", transaction_type, str(j)[:400])
            return None
        return (j.get("data") or {}).get("order_id")
    except Exception as e:
        log.error("Upstox place_order (%s) raised: %s", transaction_type, e)
        return None


def upstox_cancel_order(order_id):
    try:
        r = requests.delete(f"{UPSTOX_ORDER_API}/v2/order/cancel", headers=_upstox_headers(),
                            params={"order_id": order_id}, timeout=10)
        if r.status_code != 200 or r.json().get("status") != "success":
            log.warning("Upstox cancel_order(%s) failed: %s", order_id, r.text[:300])
    except Exception as e:
        log.warning("Upstox cancel_order(%s) raised: %s", order_id, e)


def upstox_broker_held_qty(security_id):
    """Net qty Upstox actually shows held for this instrument_key, SUMMED
    across every row it returns (mirrors the Dhan bots' own reasoning: one
    row per product type, never trust just the first).

    Returns None when the call itself failed - an API failure must never be
    read as "flat", or the bot would drop a real position it still holds."""
    try:
        r = requests.get(f"{UPSTOX_API}/v2/portfolio/short-term-positions", headers=_upstox_headers(), timeout=10)
        j = r.json()
    except Exception as e:
        log.error("Upstox positions raised for %s: %s", security_id, e)
        return None
    if r.status_code != 200 or j.get("status") != "success":
        log.error("Upstox positions failed for %s: %s", security_id, str(j)[:300])
        return None
    return sum(int(p.get("quantity", 0) or 0)
               for p in j.get("data") or []
               if p.get("instrument_token") == security_id)


def upstox_wait_for_fill(order_id, timeout=FILL_TIMEOUT_SEC, poll=FILL_POLL_SEC):
    """Polls until complete (fully filled), rejected/cancelled, or the
    timeout. Always returns (filled_qty, price) - never just a price -
    because a real order can PARTIALLY fill: on timeout it's cancelled and
    re-checked once more, since a fill can land in the gap between the
    last poll and the cancel taking effect. filled_qty=0 means nothing
    filled; any filled_qty > 0 must be accounted for by the caller even if
    it's less than what was asked for."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{UPSTOX_API}/v2/order/details", headers=_upstox_headers(),
                             params={"order_id": order_id}, timeout=10)
            j = r.json()
            data = j.get("data") if isinstance(j, dict) else None
            if isinstance(data, dict):
                status = str(data.get("status", "")).lower()
                if status == "complete":
                    return int(data.get("filled_quantity") or 0), float(data.get("average_price", 0) or 0)
                if status in ("rejected", "cancelled"):
                    return int(data.get("filled_quantity") or 0), float(data.get("average_price", 0) or 0)
        except Exception as e:
            log.error("wait_for_fill error for order %s: %s", order_id, e)
        time.sleep(poll)

    upstox_cancel_order(order_id)
    log.error("Order %s not filled within %ds - cancelling and re-checking for a partial fill", order_id, timeout)
    time.sleep(poll)
    try:
        r = requests.get(f"{UPSTOX_API}/v2/order/details", headers=_upstox_headers(),
                         params={"order_id": order_id}, timeout=10)
        data = r.json().get("data")
        if isinstance(data, dict):
            filled = int(data.get("filled_quantity") or 0)
            price = float(data.get("average_price") or 0) if filled > 0 else 0.0
            if filled > 0:
                log.warning("Order %s filled %d before the cancel took effect - not lost", order_id, filled)
            return filled, price
    except Exception as e:
        log.error("Post-cancel re-check failed for order %s: %s - assume UNKNOWN, check manually at Upstox", order_id, e)
    return 0, 0.0


# ===========================================================================
# Order placement - Dhan. Same call shapes as DGR_Trendlines_Bot.py's own
# Dhan order path (proven live there since 2026-09-24) - not re-derived here.
# ===========================================================================
_DHAN = {"session": None}


def dhan_init():
    try:
        from Dhan_auth import initialize_dhan_session, _load_cfg
        _DHAN["session"] = initialize_dhan_session()
        log.info("Dhan connected as client_id=%s", _load_cfg()["client_id"])
        return True
    except Exception as e:
        log.warning("Dhan login failed (%s) - Dhan excluded from broker selection this run", e)
        return False


def dhan_get_funds():
    dhan = _DHAN["session"]
    if dhan is None:
        return None
    try:
        funds = dhan.get_fund_limits()
        if isinstance(funds, dict) and funds.get("status") == "success":
            return float((funds.get("data") or {}).get("availabelBalance", 0) or 0)
        log.error("Dhan get_fund_limits failed: %s", funds)
        return None
    except Exception as e:
        log.error("Dhan get_fund_limits raised: %s", e)
        return None


def dhan_place_order(security_id, opt_segment, qty, price, transaction_type):
    dhan = _DHAN["session"]
    try:
        result = dhan.place_order(
            security_id=security_id, exchange_segment=opt_segment,
            transaction_type=dhan.BUY if transaction_type == "BUY" else dhan.SELL,
            quantity=qty, order_type=dhan.LIMIT, product_type=dhan.MARGIN,
            price=price, validity="DAY", tag=ORDER_TAG,
        )
        if not isinstance(result, dict) or result.get("status") != "success":
            log.error("Dhan place_order (%s) failed: %s", transaction_type, result)
            return None
        return (result.get("data") or {}).get("orderId")
    except Exception as e:
        log.error("Dhan place_order (%s) raised: %s", transaction_type, e)
        return None


def dhan_wait_for_fill(order_id, timeout=FILL_TIMEOUT_SEC, poll=FILL_POLL_SEC):
    dhan = _DHAN["session"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            result = dhan.get_order_by_id(order_id)
            data = result.get("data") if isinstance(result, dict) else None
            if isinstance(data, list):
                data = data[0] if data else None
            if isinstance(data, dict):
                status = str(data.get("orderStatus", "")).upper()
                if status == "TRADED":
                    return int(data.get("filledQty") or 0), float(data.get("tradedPrice", 0) or 0)
                if status in ("CANCELLED", "REJECTED"):
                    return int(data.get("filledQty") or 0), float(data.get("tradedPrice", 0) or 0)
        except Exception as e:
            log.error("Dhan wait_for_fill error for order %s: %s", order_id, e)
        time.sleep(poll)
    try:
        dhan.cancel_order(order_id)
    except Exception as e:
        log.warning("Dhan cancel_order(%s) raised: %s", order_id, e)
    log.error("Dhan order %s not filled within %ds - cancelling and re-checking", order_id, timeout)
    time.sleep(poll)
    try:
        result = dhan.get_order_by_id(order_id)
        data = result.get("data") if isinstance(result, dict) else None
        if isinstance(data, list):
            data = data[0] if data else None
        if isinstance(data, dict):
            filled = int(data.get("filledQty") or 0)
            price = float(data.get("tradedPrice") or 0) if filled > 0 else 0.0
            if filled > 0:
                log.warning("Order %s filled %d before the cancel took effect - not lost", order_id, filled)
            return filled, price
    except Exception as e:
        log.error("Dhan post-cancel re-check failed for %s: %s", order_id, e)
    return 0, 0.0


def dhan_broker_held_qty(security_id):
    dhan = _DHAN["session"]
    try:
        result = dhan.get_positions()
    except Exception as e:
        log.error("Dhan get_positions raised for sec_id=%s: %s", security_id, e)
        return None
    if not isinstance(result, dict) or result.get("status") != "success":
        log.error("Dhan get_positions failed for sec_id=%s: %s", security_id, result)
        return None
    return sum(int(p.get("netQty", 0) or 0)
               for p in result.get("data") or []
               if str(p.get("securityId")) == str(security_id))


# ===========================================================================
# Order placement - Kite (Zerodha), via kite_auth.py's already-proven login.
# Kite identifies a position by (exchange, tradingsymbol), not one string
# id, so security_id for Kite positions is stored as "EXCHANGE:TRADINGSYMBOL".
# ===========================================================================
_KITE = {"client": None}
KITE_MASTER_CACHE = os.path.join(_PROJECT_ROOT, "kite_instruments_cache.csv")
KITE_MASTER_MAX_AGE_HOURS = 24
_KITE_MASTER_DF = None


def kite_init():
    try:
        import kite_auth
        _KITE["client"] = kite_auth.ensure_token()
        log.info("Kite connected as %s", _KITE["client"].profile().get("user_name"))
        return True
    except Exception as e:
        log.warning("Kite login failed (%s) - Kite excluded from broker selection this run", e)
        return False


def _kite_master():
    global _KITE_MASTER_DF
    if _KITE_MASTER_DF is not None:
        return _KITE_MASTER_DF
    if _file_age_hours(KITE_MASTER_CACHE) > KITE_MASTER_MAX_AGE_HOURS:
        log.info("Downloading Kite instrument master...")
        df = pd.DataFrame(_KITE["client"].instruments())
        df.to_csv(KITE_MASTER_CACHE, index=False)
    else:
        df = pd.read_csv(KITE_MASTER_CACHE, low_memory=False)
    df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce").dt.date
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    _KITE_MASTER_DF = df
    return df


def kite_resolve_option(cfg, strike, opt_type, expiry):
    """(tradingsymbol, exchange) for the nearest-matching CE/PE at this
    strike+expiry in Kite's own master, or (None, None)."""
    try:
        exp_date = datetime.date.fromisoformat(expiry) if isinstance(expiry, str) else expiry
        master = _kite_master()
        sub = master[
            master["name"].astype(str).str.upper().eq(cfg["fut_prefix"].upper())
            & master["instrument_type"].eq(opt_type)
            & (master["expiry"] == exp_date)
            & (master["strike"] == float(strike))
        ]
        if sub.empty:
            return None, None
        row = sub.iloc[0]
        return str(row["tradingsymbol"]), str(row["exchange"])
    except Exception as e:
        log.error("kite_resolve_option failed for %s %s %s: %s", strike, opt_type, expiry, e)
        return None, None


def kite_get_funds():
    kite = _KITE["client"]
    if kite is None:
        return None
    try:
        return float(kite.margins("equity")["available"]["live_balance"])
    except Exception as e:
        log.error("Kite margins() raised: %s", e)
        return None


def kite_place_order(tradingsymbol, exchange, qty, price, transaction_type):
    kite = _KITE["client"]
    try:
        order_id = kite.place_order(
            variety=kite.VARIETY_REGULAR, exchange=exchange, tradingsymbol=tradingsymbol,
            transaction_type=kite.TRANSACTION_TYPE_BUY if transaction_type == "BUY" else kite.TRANSACTION_TYPE_SELL,
            quantity=qty, product=kite.PRODUCT_NRML, order_type=kite.ORDER_TYPE_LIMIT,
            price=price, validity=kite.VALIDITY_DAY, tag=ORDER_TAG,
        )
        return order_id
    except Exception as e:
        log.error("Kite place_order (%s) raised: %s", transaction_type, e)
        return None


def kite_wait_for_fill(order_id, timeout=FILL_TIMEOUT_SEC, poll=FILL_POLL_SEC):
    kite = _KITE["client"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            history = kite.order_history(order_id)
            if history:
                latest = history[-1]
                status = str(latest.get("status", "")).upper()
                if status == "COMPLETE":
                    return int(latest.get("filled_quantity") or 0), float(latest.get("average_price", 0) or 0)
                if status in ("REJECTED", "CANCELLED"):
                    return int(latest.get("filled_quantity") or 0), float(latest.get("average_price", 0) or 0)
        except Exception as e:
            log.error("Kite wait_for_fill error for order %s: %s", order_id, e)
        time.sleep(poll)
    try:
        kite.cancel_order(variety=kite.VARIETY_REGULAR, order_id=order_id)
    except Exception as e:
        log.warning("Kite cancel_order(%s) raised: %s", order_id, e)
    log.error("Kite order %s not filled within %ds - cancelling and re-checking", order_id, timeout)
    time.sleep(poll)
    try:
        history = kite.order_history(order_id)
        if history:
            latest = history[-1]
            filled = int(latest.get("filled_quantity") or 0)
            price = float(latest.get("average_price") or 0) if filled > 0 else 0.0
            if filled > 0:
                log.warning("Order %s filled %d before the cancel took effect - not lost", order_id, filled)
            return filled, price
    except Exception as e:
        log.error("Kite post-cancel re-check failed for %s: %s", order_id, e)
    return 0, 0.0


def kite_broker_held_qty(security_id):
    """security_id here is "EXCHANGE:TRADINGSYMBOL" (see module note above)."""
    kite = _KITE["client"]
    try:
        exchange, symbol = security_id.split(":", 1)
        net = kite.positions()["net"]
        return sum(int(p.get("quantity", 0) or 0) for p in net
                   if p.get("exchange") == exchange and p.get("tradingsymbol") == symbol)
    except Exception as e:
        log.error("Kite positions raised for %s: %s", security_id, e)
        return None


# ===========================================================================
# Broker selection - "whichever broker has capital, that should trade"
# (2026-09-25 explicit instruction). Checked in this fixed priority order;
# the first one whose available funds cover the estimated cost wins. A
# broker whose session never connected (login failed / not configured) is
# simply skipped, not fatal - this bot only refuses to run live if NONE of
# the three connected at startup (see the startup block below).
# ===========================================================================
BROKER_PRIORITY = ["upstox", "dhan", "kite"]


def get_broker_funds():
    return {"upstox": upstox_get_funds(), "dhan": dhan_get_funds(), "kite": kite_get_funds()}


def funded_brokers(est_cost):
    """Every broker (in BROKER_PRIORITY order) whose available funds cover
    est_cost - a LIST, not just the first one, so a caller whose top choice
    fails for an unrelated reason (e.g. that broker's own instrument master
    doesn't have this exact contract right now) can fall through to the
    next funded broker instead of giving up the whole entry."""
    funds = get_broker_funds()
    log.info("Broker funds check: %s (need Rs%.0f)",
              {k: (f"Rs{v:.0f}" if v is not None else "unavailable") for k, v in funds.items()}, est_cost)
    return [b for b in BROKER_PRIORITY if funds.get(b) is not None and funds[b] >= est_cost]


def broker_diagnostics(cfg, strike, opt_type, expiry, qty, opt_ltp, lot_size):
    """Read-only snapshot of ALL 3 brokers (not just the one that would win)
    for this exact contract - funds, instrument resolution, lot_size cross-
    check - captured on every DRY_RUN entry (2026-09-27 explicit instruction:
    capture entry/exit info for all 3 brokers during the observation week)
    so the dry-run journal shows what live routing WOULD have done, without
    calling place_order/wait_for_fill anywhere. Safe to call in LIVE mode
    too (same read-only calls enter_trade already makes), but not currently
    wired in there since enter_trade's own candidate loop already logs each
    broker it actually tries."""
    funds = get_broker_funds()
    est_cost = opt_ltp * qty
    diag = {"would_choose": None}
    for broker in BROKER_PRIORITY:
        amt = funds.get(broker)
        funded = amt is not None and amt >= est_cost
        sec_id = seg = broker_lot = None
        if funded:
            sec_id, seg = _resolve_broker_instrument(broker, cfg, strike, opt_type, expiry)
            if sec_id:
                broker_lot = _broker_lot_size(broker, cfg, strike, opt_type, expiry)
        lot_ok = broker_lot is None or int(broker_lot) == lot_size
        diag[broker] = {"funds": amt, "funded": funded, "security_id": sec_id, "lot_size": broker_lot, "lot_ok": lot_ok}
        if diag["would_choose"] is None and funded and sec_id and lot_ok:
            diag["would_choose"] = broker
    return diag


def _fmt_broker_diag(d):
    if d["funds"] is None:
        return "not connected"
    if not d["funded"]:
        return f"Rs{d['funds']:.0f} (insufficient)"
    if not d["security_id"]:
        return f"Rs{d['funds']:.0f} funded, contract NOT FOUND"
    if not d["lot_ok"]:
        return f"Rs{d['funds']:.0f} funded, sec={d['security_id']} LOT MISMATCH({d['lot_size']})"
    return f"Rs{d['funds']:.0f} funded, sec={d['security_id']} lot={d['lot_size'] if d['lot_size'] is not None else 'n/a'}"


def _resolve_broker_instrument(broker, cfg, strike, opt_type, expiry, dhan_security_id=None):
    """(security_id_string, opt_segment_or_None) for the given broker - the
    identifier place_order/wait_for_fill/broker_held_qty for THAT broker
    needs. Upstox/Dhan: one id string. Kite: "EXCHANGE:TRADINGSYMBOL" (see
    kite_broker_held_qty's own note). dhan_security_id: reuse a result the
    caller already has (enter_trade always resolves it once anyway, for the
    expiry lookup) instead of re-scanning the whole scrip master a second
    time for the same strike/type/today."""
    if broker == "upstox":
        return resolve_upstox_option_key(cfg, strike, opt_type, expiry), None
    if broker == "dhan":
        if dhan_security_id is None:
            dhan_security_id, _ = resolve_option_security_id(cfg, strike, opt_type)
        return dhan_security_id, cfg["opt_segment"]
    if broker == "kite":
        symbol, exchange = kite_resolve_option(cfg, strike, opt_type, expiry)
        return (f"{exchange}:{symbol}" if symbol else None), None
    return None, None


def _broker_place_order(broker, security_id, opt_segment, qty, price, transaction_type):
    if broker == "upstox":
        return upstox_place_order(security_id, qty, price, transaction_type)
    if broker == "dhan":
        return dhan_place_order(security_id, opt_segment, qty, price, transaction_type)
    if broker == "kite":
        exchange, symbol = security_id.split(":", 1)
        return kite_place_order(symbol, exchange, qty, price, transaction_type)
    raise ValueError(f"unknown broker {broker!r}")


def _broker_wait_for_fill(broker, order_id, timeout=FILL_TIMEOUT_SEC, poll=FILL_POLL_SEC):
    if broker == "upstox":
        return upstox_wait_for_fill(order_id, timeout, poll)
    if broker == "dhan":
        return dhan_wait_for_fill(order_id, timeout, poll)
    if broker == "kite":
        return kite_wait_for_fill(order_id, timeout, poll)
    raise ValueError(f"unknown broker {broker!r}")


def _broker_held_qty(broker, security_id):
    if broker == "upstox":
        return upstox_broker_held_qty(security_id)
    if broker == "dhan":
        return dhan_broker_held_qty(security_id)
    if broker == "kite":
        return kite_broker_held_qty(security_id)
    raise ValueError(f"unknown broker {broker!r}")


def enter_trade(dhan, index, cfg, direction, close, sl_level, state):
    """BUY the ATM option in the breakout direction, via whichever broker
    has the capital for it (funded_brokers() - 2026-09-25 explicit
    instruction). Returns the new position dict, or None if nothing filled
    at all. A partial fill still returns a position - at the smaller qty,
    never fabricated. `dhan` param unused, kept for call-site compatibility."""
    # An entry order from a previous attempt is still unresolved (a crash
    # between placing it and confirming its fill). Placing another one now
    # would double the position - let resolve_pending_entry() settle it first.
    if state[index].get("pending_entry"):
        log.warning("[%s] Entry skipped - entry order %s is still unresolved",
                    index, state[index]["pending_entry"].get("order_id"))
        return None

    opt_type = "CE" if direction == "CALL" else "PE"
    strike = atm_strike(close, cfg["strike_gap"])
    _dhan_security_id, expiry = resolve_option_security_id(cfg, strike, opt_type)  # expiry lookup only here
    if not expiry:
        log.error("[%s] Entry skipped - %s %s not found in scrip master (expiry lookup)", index, strike, opt_type)
        return None

    opt_ltp = get_option_ltp(cfg, strike, opt_type, expiry)
    if opt_ltp is None:
        log.error("[%s] Entry skipped - no live quote for %s %s", index, strike, opt_type)
        return None

    lot_size = LOT_SIZES.get(index)
    if not lot_size:
        log.error("[%s] Entry skipped - lot size unresolved", index)
        return None
    qty = LOTS_PER_INDEX[index] * lot_size

    if DRY_RUN:
        diag = broker_diagnostics(cfg, strike, opt_type, expiry, qty, opt_ltp, lot_size)
        position = {
            "direction": direction, "opt_type": opt_type, "strike": strike, "security_id": _dhan_security_id,
            "qty": qty, "entry_price": opt_ltp, "entry_ts": str(datetime.datetime.now(IST).replace(tzinfo=None)),
            "sl_level": sl_level, "expiry": expiry, "broker": "dry_run",
            "broker_diagnostics": diag,  # all 3 brokers' funds/instrument/lot_size at entry - see broker_diagnostics()
        }
        log.info("[%s] [DRY_RUN] broker check - upstox: %s | dhan: %s | kite: %s -> live routing would choose: %s",
                  index, _fmt_broker_diag(diag["upstox"]), _fmt_broker_diag(diag["dhan"]), _fmt_broker_diag(diag["kite"]),
                  diag["would_choose"] or "NONE (no broker funded+resolved+lot-matched)")
        log.info("[%s] [DRY_RUN] ENTERED %s %s %s qty=%d @ %.2f (LTP)  SL=%.2f  expiry=%s  - no order placed",
                  index, direction, strike, opt_type, qty, opt_ltp, sl_level, expiry)
        return position

    candidates = funded_brokers(opt_ltp * qty)
    if not candidates:
        log.error("[%s] Entry skipped - no broker has Rs%.0f available", index, opt_ltp * qty)
        return None

    broker = security_id = opt_segment = None
    for candidate in candidates:
        sec_id, seg = _resolve_broker_instrument(candidate, cfg, strike, opt_type, expiry, dhan_security_id=_dhan_security_id)
        if not sec_id:
            log.warning("[%s] %s has funds but %s %s not found in its instrument master - trying the next funded broker",
                        index, candidate, strike, opt_type)
            continue
        # Lot-quantity cross-check (2026-09-27 pre-live-trading checklist item
        # #5) - qty above was computed from LOT_SIZES[index] (Dhan's FUTIDX
        # row, resolved once at startup and applied to all 3 brokers). Before
        # trusting that qty for a REAL order, confirm the broker actually
        # about to receive the order reports the SAME lot_size for this exact
        # OPTIDX contract. A broker that can't report it (None) is not
        # blocked - only a broker that actively DISAGREES is skipped, since a
        # silent qty mismatch would place a real order at the wrong size.
        broker_lot = _broker_lot_size(candidate, cfg, strike, opt_type, expiry)
        if broker_lot is not None and int(broker_lot) != lot_size:
            log.error("[%s] LOT SIZE MISMATCH - %s reports lot_size=%d for %s %s but qty was computed with "
                      "lot_size=%d (Dhan FUTIDX) - trying the next funded broker instead of risking a wrong-size order",
                      index, candidate, int(broker_lot), strike, opt_type, lot_size)
            continue
        broker, security_id, opt_segment = candidate, sec_id, seg
        break
    if not security_id:
        log.error("[%s] Entry skipped - %s %s not found (or lot-size-verified) in ANY funded broker's instrument master (%s)",
                  index, strike, opt_type, candidates)
        return None

    price = round(opt_ltp + LIMIT_OFFSET, 1)
    # Counts against MAX_ENTRY_ATTEMPTS only from here - a real order is
    # actually about to be attempted at a broker. Everything skipped above
    # (no quote, no funded broker, no instrument match anywhere) is a data/
    # funds gap, not a failed broker attempt, and must not burn the same
    # budget the module-level MAX_ENTRY_ATTEMPTS comment says is for real
    # orders - state[index]["pending"] is the same dict object the caller
    # already holds, so mutating it here is visible there too.
    pending = state[index].get("pending")
    if pending is not None:
        pending["attempts"] = pending.get("attempts", 0) + 1
        save_state(state)
    order_id = _broker_place_order(broker, security_id, opt_segment, qty, price, "BUY")
    if not order_id:
        log.error("[%s] place_order (BUY via %s) failed - see the error above", index, broker)
        return None

    # Journal the order the instant it's accepted, before waiting for the
    # fill - a crash mid-wait would otherwise lose track of a real order
    # completely. resolve_pending_entry() settles this on the next startup.
    state[index]["pending_entry"] = {
        "order_id": order_id, "direction": direction, "opt_type": opt_type, "strike": strike,
        "security_id": security_id, "sl_level": sl_level, "expiry": expiry, "broker": broker,
    }
    save_state(state)

    filled_qty, fill_price = _broker_wait_for_fill(broker, order_id)
    state[index]["pending_entry"] = None
    save_state(state)

    if filled_qty <= 0:
        log.error("[%s] Entry NOT filled - order_id=%s (%s)", index, order_id, broker)
        return None
    if filled_qty < qty:
        log.warning("[%s] Entry PARTIALLY filled %d/%d - position recorded at the smaller qty", index, filled_qty, qty)
    if fill_price <= 0:
        log.error("[%s] Order %s filled %d but %s reported no fill price - recording the limit price %.2f instead of 0, verify at the broker",
                  index, order_id, filled_qty, broker, price)
        fill_price = price

    position = {
        "direction": direction, "opt_type": opt_type, "strike": strike, "security_id": security_id,
        "qty": filled_qty, "entry_price": fill_price, "entry_ts": str(datetime.datetime.now(IST).replace(tzinfo=None)),
        "sl_level": sl_level, "expiry": expiry, "broker": broker,
    }
    log.info("[%s] ENTERED %s %s %s qty=%d @ %.2f  SL=%.2f  expiry=%s  broker=%s  order=%s",
              index, direction, strike, opt_type, filled_qty, fill_price, sl_level, expiry, broker, order_id)
    return position


def exit_trade(dhan, index, cfg, position, reason):
    """SELL the held option via the SAME broker it was entered on
    (position["broker"] - a position opened at broker X can only be closed
    at broker X, they don't share position books). Never sells more than
    that broker's OWN position book shows held right now, and never at all
    if it shows nothing open (closed by hand already - a blind sell there
    would open a naked short). Returns True only once fully exited; a
    partial fill trims the position's qty in place and returns False so
    the remainder is retried next cycle. `dhan` param unused."""
    if DRY_RUN:
        opt_ltp = get_option_ltp(cfg, position["strike"], position["opt_type"], position["expiry"])
        if opt_ltp is None:
            log.error("[%s] [DRY_RUN] Exit NOT completed (%s) - no live quote, retrying next cycle", index, reason)
            return False
        pnl = round((opt_ltp - position["entry_price"]) * position["qty"], 2)
        log.info("[%s] [DRY_RUN] EXITED %s %s qty=%d @ %.2f (LTP) (%s)  pnl=Rs %.2f  - no order placed",
                  index, position["strike"], position["opt_type"], position["qty"], opt_ltp, reason, pnl)
        journal_dryrun_trade(index, position, opt_ltp, reason)
        return True

    broker = position.get("broker")
    if not broker or broker == "dry_run":
        log.error("[%s] Exit NOT completed (%s) - position has no broker recorded (adopted from an older state file?), cannot route the sell safely", index, reason)
        return False

    held_qty = _broker_held_qty(broker, position["security_id"])
    if held_qty is None:
        log.error("[%s] Exit NOT completed (%s) - could not verify the position at %s, retrying next cycle", index, reason, broker)
        return False
    if held_qty <= 0:
        log.warning("[%s] %s shows NO open %s %s position (%s) - dropping the record, no sell placed", index, broker, position["strike"], position["opt_type"], reason)
        return True  # nothing left to sell - treat as closed
    sell_qty = min(position["qty"], held_qty)
    if sell_qty < position["qty"]:
        log.warning("[%s] Recorded qty %d but %s holds only %d - selling %d", index, position["qty"], broker, held_qty, sell_qty)

    opt_ltp = get_option_ltp(cfg, position["strike"], position["opt_type"], position["expiry"])
    if opt_ltp is None:
        log.error("[%s] Exit NOT completed (%s) - no live quote, retrying next cycle", index, reason)
        return False

    price = round(max(opt_ltp - LIMIT_OFFSET, 0.05), 1)
    opt_segment = cfg["opt_segment"] if broker == "dhan" else None
    order_id = _broker_place_order(broker, position["security_id"], opt_segment, sell_qty, price, "SELL")
    if not order_id:
        log.error("[%s] place_order (SELL via %s) failed (%s) - see the error above", index, broker, reason)
        return False

    filled_qty, fill_price = _broker_wait_for_fill(broker, order_id)
    if filled_qty <= 0:
        log.error("[%s] Exit NOT filled (%s) - order_id=%s, position kept open", index, reason, order_id)
        return False
    if fill_price <= 0:
        log.error("[%s] Order %s filled %d but %s reported no fill price - using the limit price %.2f for P&L, verify at the broker",
                  index, order_id, filled_qty, broker, price)
        fill_price = price

    pnl = round((fill_price - position["entry_price"]) * filled_qty, 2)
    log.info("[%s] EXITED %s %s qty=%d @ %.2f (%s)  pnl=Rs %.2f  broker=%s  order=%s",
              index, position["strike"], position["opt_type"], filled_qty, fill_price, reason, pnl, broker, order_id)

    if filled_qty < sell_qty:
        position["qty"] -= filled_qty
        log.error("[%s] PARTIAL EXIT - %d still open, will retry next cycle", index, position["qty"])
        return False
    return True


# ===========================================================================
# Broker reconciliation - a recorded position that Upstox no longer shows
# (closed by hand, or something outside the bot) is dropped, not trusted.
# ===========================================================================
def reconcile_position(dhan, index, state):
    position = state[index]["position"]
    if not position or DRY_RUN:  # a simulated position never exists at a real broker
        return
    broker = position.get("broker")
    if not broker:
        log.error("[%s] reconcile SKIPPED - position has no broker recorded, cannot verify it anywhere", index)
        return
    held_qty = _broker_held_qty(broker, position["security_id"])
    if held_qty is None:
        log.error("[%s] reconcile SKIPPED - could not read %s positions; the record is UNVERIFIED but kept", index, broker)
        return
    if held_qty <= 0:
        log.warning("[%s] reconcile: recorded %s %s not open at %s (closed outside the bot?) - dropping the record",
                    index, position["strike"], position["opt_type"], broker)
        state[index]["position"] = None
        save_state(state)
    elif held_qty != position["qty"]:
        log.warning("[%s] reconcile: %s holds qty=%d but the bot recorded qty=%d - updating the record", index, broker, held_qty, position["qty"])
        position["qty"] = held_qty
        save_state(state)
    else:
        log.info("[%s] reconcile: %s %s qty=%d matches %s", index, position["strike"], position["opt_type"], position["qty"], broker)


def resolve_pending_entry(dhan, index, state):
    """Settle a journaled entry order left over from a run that crashed
    before its fill was confirmed - cancels it if it's still resting at
    the broker, then adopts whatever actually filled (even partially) as
    the position, so a crash mid-fill can never silently lose a real order."""
    pending_entry = state[index].get("pending_entry")
    if not pending_entry:
        return
    if state[index].get("position"):
        log.warning("[%s] Journaled entry order %s ignored - a position is already recorded", index, pending_entry.get("order_id"))
        state[index]["pending_entry"] = None
        save_state(state)
        return
    broker = pending_entry.get("broker")
    if not broker:
        log.error("[%s] Journaled entry order %s has no broker recorded (from an older state file?) - cannot resolve it safely, leaving journaled", index, pending_entry.get("order_id"))
        return
    filled_qty, fill_price = _broker_wait_for_fill(broker, pending_entry["order_id"], timeout=1, poll=1)
    state[index]["pending_entry"] = None
    if filled_qty > 0:
        state[index]["position"] = {
            "direction": pending_entry["direction"], "opt_type": pending_entry["opt_type"], "strike": pending_entry["strike"],
            "security_id": pending_entry["security_id"], "qty": filled_qty, "entry_price": fill_price,
            "entry_ts": str(datetime.datetime.now(IST).replace(tzinfo=None)),
            "sl_level": pending_entry["sl_level"], "expiry": pending_entry["expiry"], "broker": broker,
        }
        log.warning("[%s] ADOPTED journaled entry order %s (%s) that filled after the bot stopped tracking it: qty=%d @ %.2f",
                    index, pending_entry["order_id"], broker, filled_qty, fill_price)
    else:
        log.info("[%s] Journaled entry order %s (%s) had no fill - cleared", index, pending_entry["order_id"], broker)
    save_state(state)


def scan_for_unexpected_positions(state, upstox_connected, dhan_connected, kite_connected):
    """Every broker's OWN open-position list, cross-checked against what
    THIS bot's state says it should hold anywhere - a stray position (a
    prior crashed run's orphan the state file lost track of, a manual
    trade, another bot sharing the same account) sits unmonitored
    otherwise: no stop-loss, no exit logic watches it. Logged loudly only -
    never auto-closed, since a real position being touched by code that
    doesn't recognize it is exactly the kind of action a human should
    decide on, not this bot."""
    expected = {(state[i]["position"]["broker"], str(state[i]["position"]["security_id"]))
               for i in state if state[i].get("position")}
    found_any = False

    if upstox_connected:
        try:
            r = requests.get(f"{UPSTOX_API}/v2/portfolio/short-term-positions", headers=_upstox_headers(), timeout=10)
            j = r.json()
            rows = j.get("data") or [] if r.status_code == 200 and j.get("status") == "success" else []
        except Exception as e:
            rows = []
            log.error("Unexpected-position scan: Upstox positions fetch failed: %s", e)
        for p in rows:
            qty = int(p.get("quantity", 0) or 0)
            if qty != 0 and ("upstox", str(p.get("instrument_token"))) not in expected:
                found_any = True
                log.warning("UNEXPECTED Upstox position: %s qty=%d avg=%s - not tracked by this bot's state, check manually",
                            p.get("tradingsymbol"), qty, p.get("average_price"))

    if dhan_connected:
        try:
            result = _DHAN["session"].get_positions()
            rows = result.get("data") or [] if isinstance(result, dict) and result.get("status") == "success" else []
        except Exception as e:
            rows = []
            log.error("Unexpected-position scan: Dhan positions fetch failed: %s", e)
        for p in rows:
            qty = int(p.get("netQty", 0) or 0)
            if qty != 0 and ("dhan", str(p.get("securityId"))) not in expected:
                found_any = True
                log.warning("UNEXPECTED Dhan position: %s qty=%d avg=%s - not tracked by this bot's state, check manually",
                            p.get("tradingSymbol"), qty, p.get("costPrice"))

    if kite_connected:
        try:
            rows = _KITE["client"].positions().get("net") or []
        except Exception as e:
            rows = []
            log.error("Unexpected-position scan: Kite positions fetch failed: %s", e)
        for p in rows:
            qty = int(p.get("quantity", 0) or 0)
            sec_id = f"{p.get('exchange')}:{p.get('tradingsymbol')}"
            if qty != 0 and ("kite", sec_id) not in expected:
                found_any = True
                log.warning("UNEXPECTED Kite position: %s qty=%d avg=%s - not tracked by this bot's state, check manually",
                            sec_id, qty, p.get("average_price"))

    if not found_any:
        log.info("Unexpected-position scan: clean - every open position at every connected broker is accounted for.")


# --- Data: Upstox only, no fallback (see module docstring). ---
upstox_connected = upstox_init()
dhan = None  # unused directly; broker_held_qty/wait_for_fill/etc. keep the param for signature compatibility

# --- Orders: LIVE mode needs AT LEAST ONE of Upstox/Dhan/Kite to actually
# place anything ("whichever broker has capital, that should trade" -
# 2026-09-25 explicit instruction). Each broker connects independently -
# one failing just removes it from funded_brokers()'s choices, not fatal by
# itself; only ALL THREE failing is, since then no order could ever go out. ---
log.info("MODE: %s", "DRY_RUN - no real orders" if DRY_RUN else "LIVE - REAL MONEY ORDERS (Upstox/Dhan/Kite, whichever has funds)")
# Dhan/Kite are connected even in DRY_RUN (2026-09-27 explicit instruction:
# capture entry/exit info for all 3 brokers during the observation week) -
# read-only (funds, positions, instrument masters), never places an order;
# the actual "no real order" guarantee is the `if DRY_RUN: return` at the
# top of enter_trade()/exit_trade(), not whether these sessions exist.
dhan_connected = dhan_init()
kite_connected = kite_init()
if not DRY_RUN and not (upstox_connected or dhan_connected or kite_connected):
    log.error("LIVE mode requires at least one broker connected - all three failed, refusing to run a live loop that can never place an order. Exiting.")
    sys.exit(1)
log.info("Brokers connected this run: %s",
          [b for b, ok in (("upstox", upstox_connected), ("dhan", dhan_connected), ("kite", kite_connected)) if ok])

# --- Download master if stale (>3 days old), else use the cached copy, then load it ---
master_rows = download_and_load_master()
MASTER_ROWS.extend(master_rows)
log.info("Scrip master loaded: %d rows", len(master_rows))

# --- Upstox's own instrument master (lot_size cross-check only, see
# _broker_lot_size) - loaded unconditionally, same as the Dhan master above,
# since it's just a static file and DRY_RUN still benefits from it being
# ready the moment live trading is enabled. ---
UPSTOX_OPTION_ROWS.extend(load_upstox_option_master())
log.info("Upstox option master loaded: %d rows", len(UPSTOX_OPTION_ROWS))

# --- NSE trading-holiday calendar (drives the pre-expiry square-off) ---
TRADING_HOLIDAYS.update(download_and_load_holidays())

# --- Lot sizes + expiry dates (DTE=0 gate) per index, and load persisted state ---
for index, cfg in INDEX_CFG.items():
    LOT_SIZES[index] = get_lot_size_from_master(master_rows, cfg)
    EXPIRY_DATES[index] = get_expiry_dates_from_master(master_rows, cfg)
    log.info("[%s] lot size=%s  known expiry dates=%d", index, LOT_SIZES[index], len(EXPIRY_DATES[index]))

state = load_state()
for index in INDEX_CFG:
    resolve_pending_entry(dhan, index, state)
    reconcile_position(dhan, index, state)

# --- Balance, all 3 brokers - this IS funded_brokers()'s own funds check,
# logged once up front (DRY_RUN too, for observability) so a startup log
# shows exactly what a live run would pick from. ---
for b, amt in get_broker_funds().items():
    log.info("[%s] Available balance: Rs %s", b, f"{amt:.0f}" if amt is not None else "unknown/not connected")

# --- Every connected broker's open positions, cross-checked against this
# bot's own state - anything unaccounted for is logged loudly. Also run in
# DRY_RUN: a real position left over from another bot (e.g. a decommissioned
# live bot) must still be seen, even though this run won't touch it. ---
scan_for_unexpected_positions(state, upstox_connected, dhan_connected, kite_connected)

while True:
    now = datetime.datetime.now(IST)

    # Exit cleanly at the close so a cron-launched run doesn't linger overnight
    # and stack a second process tomorrow. An open position simply carries over
    # - it's picked back up from the state file on the next start.
    if now.time() > SESSION_END:
        save_state(state)
        log.info("Market closed - exiting cleanly for the day (any open position carries to tomorrow).")
        sys.exit(0)

    if not (SESSION_START <= now.time() <= SESSION_END):
        # Pre-market only (post-close already exited above). A blind flat
        # sleep(300) here can oversleep PAST SESSION_START if the process
        # starts anywhere in the 5 minutes before it - e.g. cron firing at
        # 9:10 would wake at 9:15 exactly, but 9:11 would wake at 9:16,
        # missing a real minute of the session. Sleep exactly until
        # SESSION_START instead (capped at 300s so a clock jump or a
        # far-pre-market start doesn't sleep for hours in one shot).
        # IST.localize(), NOT tzinfo=IST directly - pytz timezones aren't
        # fixed-offset objects; passing one straight to combine()/the
        # datetime constructor silently attaches the wrong (pre-1945 LMT)
        # offset instead of +05:30. Caught by testing this against several
        # sample times before trusting it unattended.
        session_start_dt = IST.localize(datetime.datetime.combine(now.date(), SESSION_START))
        wait_sec = max(1, min(300, (session_start_dt - now).total_seconds()))
        log.info("Before market open (%s) - sleeping %ds until session starts.", now.strftime("%H:%M:%S"), wait_sec)
        time.sleep(wait_sec)
        continue

    for index, cfg in INDEX_CFG.items():
        # One index blowing up must never kill the loop - a live position on
        # ANOTHER index would lose its stop-loss monitoring with it.
        try:
            # --- Fast stop-loss: runs EVERY cycle (every POLL_SECONDS),
            # independent of last_bar_ts and of whether a new candle exists
            # yet - the slow path below only re-checks SL once a 5m candle
            # closes, so a fast adverse move could sit unchecked for up to
            # 5 minutes otherwise. Uses the SAME sl_level the position was
            # already given at entry (the breakout alert candle's own high/
            # low) - not a new threshold, just enforcing the existing one
            # promptly. EMA13-flip/expiry exits still need a closed candle
            # (EMA13 isn't meaningful mid-candle) and stay on the slow path.
            position = state[index]["position"]
            if position:
                live_price = get_index_ltp(cfg)
                if live_price is not None:
                    fast_sl_hit = (live_price <= position["sl_level"]) if position["direction"] == "CALL" \
                        else (live_price >= position["sl_level"])
                    if fast_sl_hit:
                        log.warning("[%s] FAST STOPLOSS: live %.2f past sl_level %.2f (%s) - exiting now, not waiting for candle close",
                                    index, live_price, position["sl_level"], position["direction"])
                        if not DRY_RUN:
                            reconcile_position(dhan, index, state)
                            position = state[index]["position"]
                        if position and exit_trade(dhan, index, cfg, position, "STOPLOSS"):
                            state[index]["position"] = None
                        save_state(state)
                        continue  # position (if it existed) is handled for this cycle either way

            df5 = get_closed_5m(index, cfg, now)
            latest5 = get_trendline_snapshot(df5, index, cfg)
            rsi = get_rsi_snapshot(df5, index, now)

            if latest5 is None or rsi is None:
                continue

            close = float(latest5["close"])
            ema13 = float(latest5["ema13"])
            ema_status = "ABOVE ema13" if close > ema13 else ("BELOW ema13" if close < ema13 else "AT ema13")
            trend_str = {1: "UP (bullish break)", -1: "DOWN (bearish break)", 0: "NEUTRAL"}[int(latest5["trend"])]
            rsi_view = "BULLISH" if rsi > 50 else ("BEARISH" if rsi < 50 else "NEUTRAL")

            log.info(
                "[%s] close=%.2f | Trendline: %s  upper=%.2f  lower=%.2f  bull_break=%s  bear_break=%s | "
                "EMA13=%.2f (%s) | 15m RSI=%.2f -> %s",
                index, close, trend_str, float(latest5["upper_raw"]), float(latest5["lower_raw"]),
                bool(latest5["bull_break"]), bool(latest5["bear_break"]), ema13, ema_status, rsi, rsi_view,
            )

            strike, ce_id, ce_expiry, pe_id, pe_expiry = get_atm_option_ids(cfg, close)
            # ATM option prices, live from Upstox, plus its own spot as a
            # cross-check against a broker screen.
            ce_ltp = get_option_ltp(cfg, strike, "CE", ce_expiry) if ce_expiry else None
            pe_ltp = get_option_ltp(cfg, strike, "PE", pe_expiry) if pe_expiry else None
            fmt = lambda v: f"{v:.2f}" if v is not None else "n/a"
            log.info("[%s] ATM %s (expiry %s)  CE=%s  PE=%s  | %s",
                      index, strike, ce_expiry, fmt(ce_ltp), fmt(pe_ltp), PRICE_SOURCE.get(cfg["fut_prefix"], "no price source"))

            # ONE decision per closed candle. The loop polls every few seconds
            # but a 5-min bar only changes every 5 minutes, so without this the
            # same candle gets acted on ~33 times: an exit condition that is
            # true at the moment of entry (e.g. a CALL entered while close is
            # still under EMA13) would fire seconds later on that same candle,
            # and a still-True bull_break would re-arm a setup already traded.
            # Everything above still logs every cycle - only the decisions below
            # are gated.
            bar_ts = str(latest5["ts"])
            if state[index].get("last_bar_ts") == bar_ts:
                continue
            # Marked BEFORE any order can be placed, so this candle can never
            # be acted on twice - not even if something below throws midway.
            # The cost is that a failed exit retries on the next bar rather
            # than in seconds, which is exactly how the deployed bot behaves.
            state[index]["last_bar_ts"] = bar_ts
            save_state(state)

            reconcile_position(dhan, index, state)
            position = state[index]["position"]

            # --- Trade management (multi-day - no EOD square-off): SL, EMA13 flip, expiry ---
            if position:
                sl_hit = (close <= position["sl_level"]) if position["direction"] == "CALL" else (close >= position["sl_level"])
                ema_flip = (close < ema13) if position["direction"] == "CALL" else (close > ema13)
                try:
                    expiry_date = datetime.date.fromisoformat(position["expiry"])
                except (ValueError, TypeError):
                    expiry_date = None
                # Square off on the last TRADING day before expiry, at
                # PRE_EXPIRY_EXIT_TIME. Trading-day (not calendar-day) maths is
                # what makes this correct when the day before expiry is a
                # holiday - e.g. Tue 2026-09-15 expiry, Mon 14th is Ganesh
                # Chaturthi, so this squares off Fri the 11th instead of
                # sleeping through a dead Monday and waking up on expiry day.
                # The `>` branch is the catch-up case: if the bot was down
                # through that window, exit on the first bar it does see.
                if expiry_date is None:
                    expiry_exit = False
                else:
                    squareoff_on = trading_day_before(expiry_date, EXPIRY_EXIT_DTE)
                    expiry_exit = (now.date() > squareoff_on
                                   or (now.date() == squareoff_on and now.time() >= PRE_EXPIRY_EXIT_TIME))

                if sl_hit or ema_flip or expiry_exit:
                    reason = "STOPLOSS" if sl_hit else ("PRE_EXPIRY_SQUAREOFF" if expiry_exit else "EMA13_FLIP")
                    if exit_trade(dhan, index, cfg, position, reason):
                        state[index]["position"] = None
                    save_state(state)  # save either way - a partial exit trims position["qty"] in place
                else:
                    log.info("[%s] Holding %s %s qty=%d entry=%.2f SL=%.2f", index, position["strike"],
                              position["opt_type"], position["qty"], position["entry_price"], position["sl_level"])
                continue  # already in a trade for this index - no new entry logic below

            # --- Entry gates: these only block NEW entries, never an exit above ---
            today_str = str(now.date())
            # The counter only means anything for TODAY - a stale count from a
            # previous day must never block, so the date is checked with it.
            trades_today = state[index].get("trades_today", 0) if state[index].get("trade_date") == today_str else 0
            block_reason = None
            if trades_today >= MAX_TRADES_PER_DAY:
                block_reason = "already took %d trade(s) today (cap %d)" % (trades_today, MAX_TRADES_PER_DAY)
            elif now.date() in EXPIRY_DATES.get(index, set()):
                block_reason = "expiry day (DTE=0)"
            elif now.time() >= ENTRY_CUTOFF_TIME:
                block_reason = "past the %s entry cutoff" % ENTRY_CUTOFF_TIME.strftime("%H:%M")
            if block_reason:
                if state[index]["pending"]:
                    state[index]["pending"] = None
                    save_state(state)
                log.info("[%s] No new entry - %s", index, block_reason)
                continue

            # --- A breakout starts a pending setup; entry needs the price to
            # break the alert candle's own level AND the 15m RSI to agree,
            # both within MAX_BARS candles. ---
            pending = state[index]["pending"]
            alert_ts = str(latest5["ts"])

            if bool(latest5["bull_break"]) and (pending is None or pending["direction"] != "CALL" or pending["alert_ts"] != alert_ts):
                state[index]["pending"] = {
                    "direction": "CALL", "alert_ts": alert_ts,
                    "alert_high": float(latest5["high"]), "alert_low": float(latest5["low"]),
                    "sl_level": float(latest5["low"]), "breakout_confirmed": False, "attempts": 0,
                }
                save_state(state)
                log.info("[%s] Breakout UP @ %s (alert high=%.2f) - watching for up to %d candles",
                          index, alert_ts, float(latest5["high"]), MAX_BARS)
            elif bool(latest5["bear_break"]) and (pending is None or pending["direction"] != "PUT" or pending["alert_ts"] != alert_ts):
                state[index]["pending"] = {
                    "direction": "PUT", "alert_ts": alert_ts,
                    "alert_high": float(latest5["high"]), "alert_low": float(latest5["low"]),
                    "sl_level": float(latest5["high"]), "breakout_confirmed": False, "attempts": 0,
                }
                save_state(state)
                log.info("[%s] Breakdown DOWN @ %s (alert low=%.2f) - watching for up to %d candles",
                          index, alert_ts, float(latest5["low"]), MAX_BARS)

            pending = state[index]["pending"]
            if not pending:
                log.info("[%s] No trade condition met", index)
                continue

            bars_since = int((latest5["ts"] - pd.Timestamp(pending["alert_ts"])) / pd.Timedelta(minutes=SIGNAL_TIMEFRAME_MIN))
            if bars_since > MAX_BARS:
                log.info("[%s] Pending %s setup ignored - not confirmed within %d candles", index, pending["direction"], MAX_BARS)
                state[index]["pending"] = None
                save_state(state)
                continue

            # Sticky: from the bar AFTER the alert, once price has closed
            # through the alert candle's own level it stays confirmed even if
            # a later candle pulls back inside.
            if bars_since >= 1 and not pending["breakout_confirmed"]:
                broke = (close > pending["alert_high"]) if pending["direction"] == "CALL" else (close < pending["alert_low"])
                if broke:
                    pending["breakout_confirmed"] = True
                    save_state(state)
                    log.info("[%s] %s breakout price-confirmed (close %.2f through %.2f)", index, pending["direction"],
                              close, pending["alert_high"] if pending["direction"] == "CALL" else pending["alert_low"])

            rsi_in_sync = (rsi > 50) if pending["direction"] == "CALL" else (rsi < 50)

            if pending["breakout_confirmed"] and rsi_in_sync:
                # attempts is now incremented INSIDE enter_trade, only once a
                # real broker order is actually about to be placed - not
                # here, so a data/funds-only skip (no quote, no funded
                # broker, no instrument match) doesn't burn the same budget
                # a real failed order does. See enter_trade's own comment.
                new_position = enter_trade(dhan, index, cfg, pending["direction"], close, pending["sl_level"], state)
                if new_position:
                    state[index]["position"] = new_position
                    state[index]["pending"] = None
                    state[index]["trade_date"] = today_str
                    state[index]["trades_today"] = trades_today + 1
                    save_state(state)
                    log.info("[%s] Trade %d/%d for today", index, trades_today + 1, MAX_TRADES_PER_DAY)
                elif pending["attempts"] >= MAX_ENTRY_ATTEMPTS:
                    log.error("[%s] Entry failed %d times - dropping the setup rather than spamming orders",
                              index, pending["attempts"])
                    state[index]["pending"] = None
                    save_state(state)
            else:
                log.info("[%s] Pending %s (bar %d/%d) - price_confirmed=%s  rsi_in_sync=%s",
                          index, pending["direction"], bars_since, MAX_BARS, pending["breakout_confirmed"], rsi_in_sync)

        except Exception as e:
            log.error("[%s] Error this cycle (continuing): %s", index, e, exc_info=True)

    time.sleep(POLL_SECONDS)
