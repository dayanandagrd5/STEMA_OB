import os
import sys
import json
import csv
import time
import math
import datetime
import logging

import numpy as np
import pandas as pd
import pytz

from kiteconnect.exceptions import PermissionException

from Auto_toptp_Engine import initialize_kite_session
from ip_update_windows import ensure_ip_whitelisted

IST = pytz.timezone("Asia/Kolkata")

PAPER_TRADING = True  # forward-test: real live index/option prices, simulated fills,
                       # NEVER calls kite.place_order. Set False only once you've
                       # reviewed pure_smc_ob_nifty_paper_trades.csv and trust it live.
_suffix = "_paper" if PAPER_TRADING else ""

# ---------------- logging ----------------
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"pure_smc_ob_nifty{_suffix}_trades.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
    ],
)
log = logging.getLogger(f"pure_smc_ob_nifty{_suffix}")

"""
pure_smc_ob_NIFTY.py — Live bot for the backtested "pure SMC Order Block" strategy.
NO EMA, NO SuperTrend, NO RSI — entry/exit driven only by 5m order-block structure:
  Entry : retest of the nearest unmitigated, non-weak order block (Buy CE on bull OB
          retest, Buy PE on bear OB retest). "Weak" = zone height < MIN_ZONE_ATR_RATIO
          x ATR at the time the zone formed — too small to be a real displacement.
  Stop  : OB invalidated (price breaches the far side of the zone) — fixed at entry,
          does not trail
  Target: nearest opposite-side order block (recomputed live every cycle)
  EOD   : square-off at 15:00
Backtest (30 days, NIFTY, 5m), ungated (every weekday) vs GATED (Mon/Thu/Fri only —
matches what this live bot actually does, via backtest_pure_smc_ob_multi.py):
  ungated, no filter            : 44 trades, 50.0% win rate, +980 pts,  ~Rs 28,676 est P&L
  ungated, MIN_ZONE_ATR_RATIO=1.5: 14 trades, 71.4% win rate, +981 pts,  ~Rs 28,683 est P&L
  GATED,   no filter            : 29 trades, 55.2% win rate, +669 pts,  ~Rs 19,561 est P&L
  GATED,   MIN_ZONE_ATR_RATIO=1.5: 10 trades, 80.0% win rate, +774 pts,  ~Rs 22,627 est P&L
  1.5 is still the best gated choice (beats gated baseline and 0.8/1.0), just on a smaller
  realistic sample than the ungated number implies — always re-check thresholds against
  the GATED numbers, not the ungated sweep (see SMC_OB_BANKNIFTY.py for a case where they
  pick different thresholds).
-> see backtest_pure_smc_ob_multi.py

This bot persists its position state to a shared JSON (SHARED_STATE_PATH, keyed by
SYMBOL_NAME so NIFTY/BANKNIFTY/SENSEX/CRUDEOIL can share one file) and reconciles against
kite.positions() on every startup, so a restart/crash mid-trade does not orphan an
open position the way 9-13Anlge_NIFTY.py did (see nifty_913angle_trades.log, 2026-06-19).
"""

# ---------------- CONFIG ----------------
STRIKE_STEP = 50
HISTORY_DAYS = 15
MASTER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kite_instrument_master.csv")
MASTER_MAX_AGE_DAYS = 3
CAPITAL_CAP_THRESHOLD = 500000
MAX_LOTS_AFTER_CAP = 20
ORDER_STATUS_RETRIES = 5
ORDER_STATUS_DELAY = 1
NIFTY_ALLOWED_WEEKDAYS = {0, 3, 4}   # Mon, Thu, Fri — same expiry-risk gate as 9-13Anlge_NIFTY.py
RISK_FREE_RATE = 0.065
TARGET_DELTA = 0.6        # on expiry day, scan strikes ITM-of-ATM until |delta| clears this
MAX_DELTA_SCAN_STEPS = 12  # x STRIKE_STEP, safety cap on how far ITM the scan will walk
LIMIT_OFFSET_PTS = 1
MIN_ZONE_ATR_RATIO = 1.5   # backtest sweep: best win-rate/profit tradeoff (--zone-size)
USE_TRAILING_STOP = True  # ratchets stop toward the SuperTrend line instead of staying
                           # fixed at the entry OB's far boundary for the whole trade.
                           # Backtested in smc_ob_dashboard.py (30d, gated): static stop
                           # PF=10.79 (10 trades, 80.0% win, 773.55pts) vs ST(10,2.0) trail
                           # PF=11.94 (13 trades, 84.6% win, 730.91pts) — better profit
                           # factor AND win rate, near-identical total points. 15-min
                           # candles were also tested and came out worse on every metric
                           # for both static and trailing stop — stay on 5-minute.
ST_PERIOD = 10
ST_MULT = 2.0
# Shared across all pure_smc_ob_*.py bots (NIFTY/BANKNIFTY/SENSEX/CRUDEOIL) — each bot
# only reads/writes its own SYMBOL_NAME key, read-merge-write so they don't clobber
# each other's state when run as separate processes.
SHARED_STATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"pure_smc_ob{_suffix}_state.json")
PAPER_TRADES_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pure_smc_ob_nifty_paper_trades.csv")

SYMBOL_NAME = "NIFTY"
TRADINGSYMBOL = "NIFTY 50"

start_time = datetime.time(9, 20)
end_time = datetime.time(15, 30)
eod_exit_time = datetime.time(15, 0)

# trade state
Buy = False
Sell = False
CE_Existing_trade = None
PE_Existing_trade = None
CE_qty = 0
PE_qty = 0
CE_stop_loss = 0
PE_stop_loss = 0
CE_entry_price = None
PE_entry_price = None
CE_entry_time = None
PE_entry_time = None

kite = initialize_kite_session()
_instrument_tokens = {}
master_df = pd.DataFrame()

# ---------------- state persistence / crash recovery ----------------
def _load_shared_state():
    if not os.path.exists(SHARED_STATE_PATH):
        return {}
    try:
        with open(SHARED_STATE_PATH) as f:
            return json.load(f)
    except Exception as e:
        log.error(f"Failed to read shared state file: {e}")
        return {}

def save_state():
    all_state = _load_shared_state()
    all_state[SYMBOL_NAME] = {
        "date": datetime.date.today().isoformat(),
        "Buy": Buy, "Sell": Sell,
        "CE_Existing_trade": CE_Existing_trade, "PE_Existing_trade": PE_Existing_trade,
        "CE_qty": CE_qty, "PE_qty": PE_qty,
        "CE_stop_loss": CE_stop_loss, "PE_stop_loss": PE_stop_loss,
        "CE_entry_price": CE_entry_price, "PE_entry_price": PE_entry_price,
        "CE_entry_time": CE_entry_time, "PE_entry_time": PE_entry_time,
    }
    try:
        with open(SHARED_STATE_PATH, "w") as f:
            json.dump(all_state, f, indent=2)
    except Exception as e:
        log.error(f"Failed to save shared state: {e}")

def log_completed_trade(side, entry_time, entry_price, exit_time, exit_price, qty, reason):
    """Appends one real (paper or live) trade to PAPER_TRADES_CSV using actual fetched
    LTPs — not the backtest's index-points x OPTION_DELTA proxy."""
    pts = (exit_price - entry_price) if side == "CE" else (entry_price - exit_price)
    pnl_rs = round(pts * qty, 2)
    row = {
        "mode": "PAPER" if PAPER_TRADING else "LIVE", "side": side,
        "entry_time": entry_time, "entry_price": entry_price,
        "exit_time": exit_time, "exit_price": exit_price, "qty": qty,
        "pts": round(pts, 2), "pnl_rs": pnl_rs, "reason": reason,
    }
    file_exists = os.path.exists(PAPER_TRADES_CSV)
    try:
        with open(PAPER_TRADES_CSV, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    except Exception as e:
        log.error(f"Failed to log completed trade to CSV: {e}")
    log.info(f"📊 TRADE CLOSED {side}: entry={entry_price} exit={exit_price} qty={qty} "
             f"pts={pts:.2f} pnl_rs={pnl_rs:.2f} reason={reason}")

def _get_broker_open_position(tradingsymbol):
    """Returns (qty, avg_price) for an open NFO position matching tradingsymbol, or None."""
    try:
        for p in kite.positions().get("net", []):
            if p.get("tradingsymbol") == tradingsymbol and p.get("exchange") == "NFO" and p.get("quantity", 0) > 0:
                return int(p["quantity"]), float(p.get("average_price") or p.get("buy_price") or 0)
    except Exception as e:
        log.error(f"Error reading broker positions: {e}")
    return None

def reconcile_state_on_startup():
    """Load saved state (if same-day) and verify against the broker's live positions.
    If the broker shows an open NIFTY option position with no matching saved state
    (bot crashed/restarted mid-trade), reconstruct minimal tracking so exits resume
    managing it instead of leaving it orphaned. In PAPER_TRADING mode there is no real
    broker position to check against, so recovery relies on the state file alone."""
    global Buy, Sell, CE_Existing_trade, PE_Existing_trade, CE_qty, PE_qty, CE_stop_loss, PE_stop_loss
    global CE_entry_price, PE_entry_price, CE_entry_time, PE_entry_time

    saved = _load_shared_state().get(SYMBOL_NAME, {})
    same_day = saved.get("date") == datetime.date.today().isoformat()

    if PAPER_TRADING:
        if same_day and saved.get("CE_Existing_trade"):
            Buy, CE_Existing_trade, CE_qty = True, saved["CE_Existing_trade"], saved.get("CE_qty", 0)
            CE_stop_loss = saved.get("CE_stop_loss", 0)
            CE_entry_price, CE_entry_time = saved.get("CE_entry_price"), saved.get("CE_entry_time")
            log.warning(f"[PAPER] Recovered CE position from state file: {CE_Existing_trade} qty={CE_qty}")
        if same_day and saved.get("PE_Existing_trade"):
            Sell, PE_Existing_trade, PE_qty = True, saved["PE_Existing_trade"], saved.get("PE_qty", 0)
            PE_stop_loss = saved.get("PE_stop_loss", 0)
            PE_entry_price, PE_entry_time = saved.get("PE_entry_price"), saved.get("PE_entry_time")
            log.warning(f"[PAPER] Recovered PE position from state file: {PE_Existing_trade} qty={PE_qty}")
        if not Buy and not Sell:
            log.info("[PAPER] No open paper position recovered at startup — starting flat.")
        save_state()
        return

    if same_day and saved.get("CE_Existing_trade"):
        bp = _get_broker_open_position(saved["CE_Existing_trade"])
        if bp:
            Buy, CE_Existing_trade, CE_qty, CE_stop_loss = True, saved["CE_Existing_trade"], bp[0], saved.get("CE_stop_loss", 0)
            CE_entry_price = saved.get("CE_entry_price") or bp[1]
            CE_entry_time = saved.get("CE_entry_time")
            log.warning(f"Recovered CE position from state file, confirmed open at broker: "
                        f"{CE_Existing_trade} qty={CE_qty}")
        else:
            log.warning(f"State file had CE_Existing_trade={saved['CE_Existing_trade']} but broker shows it closed — clearing.")

    if same_day and saved.get("PE_Existing_trade"):
        bp = _get_broker_open_position(saved["PE_Existing_trade"])
        if bp:
            Sell, PE_Existing_trade, PE_qty, PE_stop_loss = True, saved["PE_Existing_trade"], bp[0], saved.get("PE_stop_loss", 0)
            PE_entry_price = saved.get("PE_entry_price") or bp[1]
            PE_entry_time = saved.get("PE_entry_time")
            log.warning(f"Recovered PE position from state file, confirmed open at broker: "
                        f"{PE_Existing_trade} qty={PE_qty}")
        else:
            log.warning(f"State file had PE_Existing_trade={saved['PE_Existing_trade']} but broker shows it closed — clearing.")

    # Reverse direction: broker has an open NIFTY option position we have NO record of at all
    # (e.g. state file missing/corrupt, or state was from a previous day but position is today's).
    if not CE_Existing_trade and not PE_Existing_trade:
        try:
            for p in kite.positions().get("net", []):
                ts = p.get("tradingsymbol", "")
                if p.get("exchange") == "NFO" and p.get("quantity", 0) > 0 and ts.startswith("NIFTY") \
                        and (ts.endswith("CE") or ts.endswith("PE")):
                    qty, avg_price = int(p["quantity"]), float(p.get("average_price") or 0)
                    if ts.endswith("CE"):
                        Buy, CE_Existing_trade, CE_qty, CE_entry_price = True, ts, qty, avg_price
                        log.error(f"⚠️ Found UNTRACKED open broker position {ts} qty={qty} avg={avg_price} "
                                  f"with no matching state — adopting it (stop loss will be set fresh from current OB structure).")
                    else:
                        Sell, PE_Existing_trade, PE_qty, PE_entry_price = True, ts, qty, avg_price
                        log.error(f"⚠️ Found UNTRACKED open broker position {ts} qty={qty} avg={avg_price} "
                                  f"with no matching state — adopting it (stop loss will be set fresh from current OB structure).")
        except Exception as e:
            log.error(f"Error scanning broker positions for untracked trades: {e}")

    if not Buy and not CE_Existing_trade and not Sell and not PE_Existing_trade:
        log.info("No open position recovered at startup — starting flat.")
    save_state()

# ---------------- helper functions (mirrors 9-13Anlge_NIFTY.py) ----------------
def calculate_strike(last_price, option_type="ATM", step=STRIKE_STEP):
    try:
        last_price = float(last_price)
        atm_strike = int(last_price // step) * step
        if option_type.upper() == "CALL":
            return atm_strike - step
        elif option_type.upper() == "PUT":
            return atm_strike + step
        return atm_strike
    except Exception as e:
        log.warning(f"⚠️ Error: {e}, last_price={last_price}")
        return 0

def get_order_status(order_id, retries=ORDER_STATUS_RETRIES, delay=ORDER_STATUS_DELAY):
    status, status_message = "PENDING", None
    for _ in range(retries):
        try:
            history = kite.order_history(order_id)
            status = history[-1]["status"]
            status_message = history[-1].get("status_message")
            if status in ("COMPLETE", "REJECTED", "CANCELLED"):
                return status, status_message
        except Exception as e:
            log.error(f"Error fetching order status for {order_id}: {e}")
        time.sleep(delay)
    return status, status_message

def _send_order(tradingsymbol, qty, transaction_type, order_type, limit_price):
    try:
        return kite.place_order(
            tradingsymbol=tradingsymbol, exchange="NFO",
            transaction_type=transaction_type,
            quantity=qty, order_type=order_type,
            product=kite.PRODUCT_NRML, variety=kite.VARIETY_REGULAR, price=limit_price)
    except PermissionException as e:
        log.error(f"Order blocked by IP whitelist for {tradingsymbol}: {e}")
        log.info("Refreshing Kite developer-portal IP whitelist and retrying once...")
        ensure_ip_whitelisted()
        return kite.place_order(
            tradingsymbol=tradingsymbol, exchange="NFO",
            transaction_type=transaction_type,
            quantity=qty, order_type=order_type,
            product=kite.PRODUCT_NRML, variety=kite.VARIETY_REGULAR, price=limit_price)

def buy_order(tradingsymbol, qty):
    """Returns (success, fill_price). In PAPER_TRADING mode, fetches the real live LTP
    and simulates an instant fill at that price — no order is ever sent to the broker."""
    try:
        ltp = get_ltp(tradingsymbol)
        if PAPER_TRADING:
            if ltp:
                log.info(f"📝 PAPER BUY {tradingsymbol} qty={qty} @ {ltp} (live LTP, no real order placed)")
                return True, ltp
            log.error(f"PAPER BUY skipped for {tradingsymbol}: no live LTP available")
            return False, None
        if ltp:
            order_type, limit_price = kite.ORDER_TYPE_LIMIT, round(ltp + LIMIT_OFFSET_PTS, 1)
        else:
            order_type, limit_price = kite.ORDER_TYPE_MARKET, 0
        oid = _send_order(tradingsymbol, qty, kite.TRANSACTION_TYPE_BUY, order_type, limit_price)
        log.info(f"BUY {order_type} order sent for {tradingsymbol} qty={qty} @ {limit_price} -> order_id={oid}")
        status, status_message = get_order_status(oid)
        if status == "COMPLETE":
            log.info(f"✅ BUY order {oid} COMPLETE for {tradingsymbol} qty={qty}")
            return True, limit_price
        log.error(f"❌ BUY order {oid} for {tradingsymbol} not filled -> status={status} {status_message or ''}")
        return False, None
    except Exception as e:
        log.error(f"Buy order failed for {tradingsymbol}: {e}")
        return False, None

def sell_order(tradingsymbol, qty):
    """Returns (success, fill_price). In PAPER_TRADING mode, fetches the real live LTP
    and simulates an instant fill at that price — no order is ever sent to the broker."""
    try:
        ltp = get_ltp(tradingsymbol)
        if PAPER_TRADING:
            if ltp:
                log.info(f"📝 PAPER SELL {tradingsymbol} qty={qty} @ {ltp} (live LTP, no real order placed)")
                return True, ltp
            log.error(f"PAPER SELL skipped for {tradingsymbol}: no live LTP available")
            return False, None
        if ltp:
            order_type, limit_price = kite.ORDER_TYPE_LIMIT, round(ltp - LIMIT_OFFSET_PTS, 1)
        else:
            order_type, limit_price = kite.ORDER_TYPE_MARKET, 0
        oid = _send_order(tradingsymbol, qty, kite.TRANSACTION_TYPE_SELL, order_type, limit_price)
        log.info(f"SELL {order_type} order sent for {tradingsymbol} qty={qty} @ {limit_price} -> order_id={oid}")
        status, status_message = get_order_status(oid)
        if status == "COMPLETE":
            log.info(f"✅ SELL order {oid} COMPLETE for {tradingsymbol} qty={qty}")
            return True, limit_price
        log.error(f"❌ SELL order {oid} for {tradingsymbol} not filled -> status={status} {status_message or ''}")
        return False, None
    except Exception as e:
        log.error(f"Sell order failed for {tradingsymbol}: {e}")
        return False, None

def get_available_funds():
    try:
        return float(kite.margins("equity")["available"]["live_balance"])
    except Exception as e:
        log.error(f"Error fetching funds: {e}")
        return 0.0

def file_is_older_than(path, days):
    if not os.path.exists(path):
        return True
    age = datetime.datetime.now() - datetime.datetime.fromtimestamp(os.path.getmtime(path))
    return age.days > days

def download_instrument_master():
    try:
        instruments = kite.instruments()
        pd.DataFrame(instruments).to_csv(MASTER_PATH, index=False)
        log.info(f"✅ Instrument master downloaded ({len(instruments)} rows).")
    except Exception as e:
        log.error(f"❌ Instrument master download failed: {e}")

def ensure_master_fresh():
    if file_is_older_than(MASTER_PATH, MASTER_MAX_AGE_DAYS):
        download_instrument_master()

def load_master():
    try:
        return pd.read_csv(MASTER_PATH, low_memory=False)
    except Exception as e:
        log.error(f"Error loading instrument master: {e}")
        return pd.DataFrame()

def get_nearest_expiry(symbol_name):
    if master_df.empty:
        return None
    rows = master_df[(master_df['name'] == symbol_name) & (master_df['segment'] == 'NFO-OPT')].copy()
    if rows.empty:
        return None
    rows['expiry'] = pd.to_datetime(rows['expiry']).dt.date
    today = datetime.date.today()
    rows = rows[rows['expiry'] >= today]
    if rows.empty:
        return None
    return rows['expiry'].min()

def is_symbol_tradeable(symbol_name):
    """Entry gate only — exits/position management always run regardless of this."""
    today = datetime.date.today()
    expiry = get_nearest_expiry(symbol_name)
    if today.weekday() not in NIFTY_ALLOWED_WEEKDAYS:
        return False, f"NIFTY: not Mon/Thu/Fri ({today.strftime('%A')}) — skipping entries"
    if expiry is not None and today == expiry:
        return False, "NIFTY: expiry day — skipping entries"
    return True, None

def get_option_details(symbol_name, strike, option_type):
    if master_df.empty:
        return None
    rows = master_df[
        (master_df['name'] == symbol_name) &
        (master_df['instrument_type'] == option_type) &
        (master_df['strike'] == strike) &
        (master_df['segment'] == 'NFO-OPT')
    ].copy()
    if rows.empty:
        return None
    rows['expiry'] = pd.to_datetime(rows['expiry'])
    rows = rows[rows['expiry'].dt.date >= datetime.date.today()]
    if rows.empty:
        return None
    row = rows.sort_values('expiry').iloc[0]
    return {
        "tradingsymbol": row['tradingsymbol'],
        "instrument_token": int(row['instrument_token']),
        "lot_size": int(row['lot_size']),
        "expiry": row['expiry'].date(),
    }

def calculate_dynamic_qty(lot_size, price, available_funds, usable_pct=0.9):
    try:
        if not lot_size or not price or price <= 0:
            return 0
        usable_funds = available_funds * usable_pct
        cost_per_lot = lot_size * price
        if cost_per_lot <= 0:
            return 0
        max_lots = int(usable_funds // cost_per_lot)
        if max_lots < 1:
            log.warning(f"⚠ Not enough funds for lot_size={lot_size} price={price:.2f}. Need ₹{cost_per_lot:.2f}, have ₹{usable_funds:.2f}")
            return 0
        if available_funds >= CAPITAL_CAP_THRESHOLD and max_lots > MAX_LOTS_AFTER_CAP:
            log.info(f"⚠ Capital >= ₹{CAPITAL_CAP_THRESHOLD:,.0f} — capping lots from {max_lots} to {MAX_LOTS_AFTER_CAP}")
            max_lots = MAX_LOTS_AFTER_CAP
        return max_lots * lot_size
    except Exception as e:
        log.error(f"⚠ Error calculating quantity: {e}")
        return 0

def get_ltp(tradingsymbol, exchange="NFO"):
    try:
        key = f"{exchange}:{tradingsymbol}"
        data = kite.ltp([key])
        return float(data[key]["last_price"])
    except Exception as e:
        log.error(f"Error fetching LTP: {e}")
        return None

def resolve_token(tradingsymbol):
    if tradingsymbol not in _instrument_tokens:
        for inst in kite.instruments("NSE"):
            if inst["tradingsymbol"] == tradingsymbol:
                _instrument_tokens[tradingsymbol] = int(inst["instrument_token"])
                break
    return _instrument_tokens.get(tradingsymbol)

def get_market_data(tradingsymbol, days=HISTORY_DAYS):
    try:
        token = resolve_token(tradingsymbol)
        if not token:
            log.warning(f"Token not found for {tradingsymbol}")
            return pd.DataFrame()
        end_dt = datetime.datetime.now(IST)
        start_dt = end_dt - datetime.timedelta(days=days)
        raw = kite.historical_data(token, start_dt, end_dt, "5minute", False, False)
        if not raw:
            return pd.DataFrame()
        df = pd.DataFrame(raw)
        df.rename(columns={"date": "Date", "open": "Open", "high": "High",
                            "low": "Low", "close": "Close", "volume": "Volume"}, inplace=True)
        df["Date"] = pd.to_datetime(df["Date"])
        if df["Date"].dt.tz is None:
            df["Date"] = df["Date"].dt.tz_localize('UTC').dt.tz_convert('Asia/Kolkata')
        else:
            df["Date"] = df["Date"].dt.tz_convert('Asia/Kolkata')
        df.set_index("Date", inplace=True)
        df["Volume"] = df["Volume"].fillna(0).astype(int)
        return df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    except Exception as e:
        log.error(f"Error downloading market data: {e}")
        return pd.DataFrame()

# ---------------- order block detection (5m) ----------------
def compute_atr(df, period=14):
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"] - df["Close"].shift()).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1).ewm(alpha=1 / period, adjust=False).mean()

def compute_supertrend(df, period=ST_PERIOD, mult=ST_MULT):
    """Returns (direction_array, upper_band, lower_band). dir=1 -> bullish.
    Used only for the trailing stop (USE_TRAILING_STOP) — not an entry trigger."""
    atr = compute_atr(df, period)
    hl2 = (df["High"] + df["Low"]) / 2
    up = (hl2 + mult * atr).values
    dn = (hl2 - mult * atr).values
    cl = df["Close"].values
    n = len(df)
    fup = np.zeros(n); fdn = np.zeros(n); dire = np.ones(n, dtype=int)
    fup[0] = up[0]; fdn[0] = dn[0]
    for i in range(1, n):
        fup[i] = up[i] if up[i] < fup[i - 1] or cl[i - 1] > fup[i - 1] else fup[i - 1]
        fdn[i] = dn[i] if dn[i] > fdn[i - 1] or cl[i - 1] < fdn[i - 1] else fdn[i - 1]
        if dire[i - 1] == -1 and cl[i] > fup[i]: dire[i] = 1
        elif dire[i - 1] == 1 and cl[i] < fdn[i]: dire[i] = -1
        else: dire[i] = dire[i - 1]
    return dire, fup, fdn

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
        p = i - swing_length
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
            ov = sum(int(V[max(0, i-k)]) for k in range(3))
            vpct = round(ov / total_vol * 100, 1)
            av = float(atr.iloc[i]) if not np.isnan(atr.iloc[i]) else 0.0
            zone_atr_ratio = round(abs(bt - bb) / av, 3) if av > 0 else 0.0
            if av == 0.0 or abs(bt - bb) <= av * max_atr_mult:
                key = (round(bt, 1), round(bb, 1))
                bulls.insert(0, {"top": bt, "bottom": bb, "start_idx": bl,
                    "start_time": df.index[bl], "obVolume": ov, "vol_pct": vpct,
                    "zone_atr_ratio": zone_atr_ratio,
                    "type": "Bull", "breaker": False, "break_idx": None, "key": key})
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
            ov = sum(int(V[max(0, i-k)]) for k in range(3))
            vpct = round(ov / total_vol * 100, 1)
            av = float(atr.iloc[i]) if not np.isnan(atr.iloc[i]) else 0.0
            zone_atr_ratio = round(abs(bt - bb) / av, 3) if av > 0 else 0.0
            if av == 0.0 or abs(bt - bb) <= av * max_atr_mult:
                key = (round(bt, 1), round(bb, 1))
                bears.insert(0, {"top": bt, "bottom": bb, "start_idx": bl,
                    "start_time": df.index[bl], "obVolume": ov, "vol_pct": vpct,
                    "zone_atr_ratio": zone_atr_ratio,
                    "type": "Bear", "breaker": False, "break_idx": None, "key": key})
                if len(bears) > max_obs:
                    bears.pop()

    return bulls, bears

# ---------------- main loop ----------------
log.info("=" * 60)
log.info(f"MODE: {'PAPER (forward-test, NO real orders)' if PAPER_TRADING else 'LIVE (real orders will be placed)'}")
log.info("=" * 60)
log.info("Starting trading loop.")
ensure_master_fresh()
master_df = load_master()
reconcile_state_on_startup()

try:
    while True:
        now = datetime.datetime.now()
        current_time = now.time()
        log.info(f"Current time: {current_time}")

        if start_time <= current_time <= end_time:
            time.sleep(1)
            log.info("=" * 60)
            log.info(f"📌 {SYMBOL_NAME} MARKET DATA ({TRADINGSYMBOL})")
            log.info("=" * 60)
            available_funds = get_available_funds()
            log.info(f"Available Funds: {available_funds}")

            df_5m = get_market_data(TRADINGSYMBOL, days=HISTORY_DAYS)
            if df_5m.empty or len(df_5m) < 15:
                log.warning(f"Not enough market data for {SYMBOL_NAME}")
                time.sleep(2)
                continue

            bull_obs, bear_obs = detect_order_blocks(df_5m)
            active_bulls = [ob for ob in bull_obs if not ob["breaker"] and ob["zone_atr_ratio"] >= MIN_ZONE_ATR_RATIO]
            active_bears = [ob for ob in bear_obs if not ob["breaker"] and ob["zone_atr_ratio"] >= MIN_ZONE_ATR_RATIO]

            if USE_TRAILING_STOP and (Buy or Sell):
                _, st_up_arr, st_dn_arr = compute_supertrend(df_5m, ST_PERIOD, ST_MULT)
                st_dn_last = float(st_dn_arr[-1])
                st_up_last = float(st_up_arr[-1])
                if Buy and CE_Existing_trade:
                    new_stop = max(CE_stop_loss, st_dn_last)
                    if new_stop != CE_stop_loss:
                        log.info(f"📈 CE trailing stop: {CE_stop_loss:.2f} -> {new_stop:.2f}")
                        CE_stop_loss = new_stop
                        save_state()
                if Sell and PE_Existing_trade:
                    new_stop = min(PE_stop_loss, st_up_last)
                    if new_stop != PE_stop_loss:
                        log.info(f"📉 PE trailing stop: {PE_stop_loss:.2f} -> {new_stop:.2f}")
                        PE_stop_loss = new_stop
                        save_state()
            weak_bulls = sum(1 for ob in bull_obs if not ob["breaker"] and ob["zone_atr_ratio"] < MIN_ZONE_ATR_RATIO)
            weak_bears = sum(1 for ob in bear_obs if not ob["breaker"] and ob["zone_atr_ratio"] < MIN_ZONE_ATR_RATIO)
            if active_bulls:
                nb = active_bulls[0]
                log.info(f"🟩 Nearest Bull OB (5m): top={nb['top']:.2f} bottom={nb['bottom']:.2f} "
                         f"zone/ATR={nb['zone_atr_ratio']:.2f}")
            if active_bears:
                nb = active_bears[0]
                log.info(f"🟥 Nearest Bear OB (5m): top={nb['top']:.2f} bottom={nb['bottom']:.2f} "
                         f"zone/ATR={nb['zone_atr_ratio']:.2f}")
            if weak_bulls or weak_bears:
                log.info(f"⏳ Ignored as weak (zone/ATR < {MIN_ZONE_ATR_RATIO}): "
                         f"{weak_bulls} bull OB(s), {weak_bears} bear OB(s)")

            Close_price = float(df_5m['Close'].iloc[-1])
            High_price = float(df_5m['High'].iloc[-1])
            Low_price = float(df_5m['Low'].iloc[-1])
            log.info(f"Close: {Close_price}  High: {High_price}  Low: {Low_price}")

            bull_ob_below = bool(active_bulls) and active_bulls[0]['top'] < Close_price
            bear_ob_above = bool(active_bears) and active_bears[0]['bottom'] > Close_price

            tradeable, gate_reason = is_symbol_tradeable(SYMBOL_NAME)
            if not tradeable:
                log.info(f"⛔ {gate_reason}")

            atm_strike = calculate_strike(Close_price)
            put_strike = calculate_strike(Close_price, "PUT")
            call_strike = calculate_strike(Close_price, "CALL")
            log.info(f"ATM strike: {atm_strike}  PUT ITM strike: {put_strike}  CALL ITM strike: {call_strike}")

            ce_info = get_option_details(SYMBOL_NAME, call_strike, "CE")
            pe_info = get_option_details(SYMBOL_NAME, put_strike, "PE")
            ce_id = ce_info["tradingsymbol"] if ce_info else None
            pe_id = pe_info["tradingsymbol"] if pe_info else None
            log.info(f"CE_id: {ce_id} PE_id: {pe_id}")

            CE_lot_size = ce_info["lot_size"] if ce_info else 0
            PE_lot_size = pe_info["lot_size"] if pe_info else 0
            CE_ltp = get_ltp(ce_id) if ce_id else None
            PE_ltp = get_ltp(pe_id) if pe_id else None
            log.info(f"CE LTP: {CE_ltp} PE LTP: {PE_ltp}")

            CE_qty_use = calculate_dynamic_qty(CE_lot_size, CE_ltp, available_funds) if CE_ltp else 0
            PE_qty_use = calculate_dynamic_qty(PE_lot_size, PE_ltp, available_funds) if PE_ltp else 0
            log.info(f"CE qty: {CE_qty_use} PE qty: {PE_qty_use}")

            # ------------------- entries: OB retest -------------------
            if not Buy:
                ob_touched = bull_ob_below and Low_price <= active_bulls[0]['top']
                log.info(f"CE: {'🟢' if ob_touched else '⏳'} bull OB retest "
                         f"(top={active_bulls[0]['top']:.2f})" if active_bulls else "CE: ⏳ no active bull OB")
                if tradeable and ob_touched and not Sell and ce_id and CE_qty_use > 0 and current_time < eod_exit_time:
                    log.info(f"5m bull OB retest (top={active_bulls[0]['top']:.2f}) -> BUY CE")
                    ok, fill_price = buy_order(ce_id, CE_qty_use)
                    if ok:
                        Buy = True
                        CE_Existing_trade = ce_id
                        CE_qty = CE_qty_use
                        CE_stop_loss = active_bulls[0]['bottom']
                        CE_entry_price = fill_price
                        CE_entry_time = now.isoformat()
                        save_state()
                    else:
                        log.error(f"CE entry not confirmed by broker — not marking as in-trade for {ce_id}")

            if not Sell:
                ob_touched = bear_ob_above and High_price >= active_bears[0]['bottom']
                log.info(f"PE: {'🟢' if ob_touched else '⏳'} bear OB retest "
                         f"(bottom={active_bears[0]['bottom']:.2f})" if active_bears else "PE: ⏳ no active bear OB")
                if tradeable and ob_touched and not Buy and pe_id and PE_qty_use > 0 and current_time < eod_exit_time:
                    log.info(f"5m bear OB retest (bottom={active_bears[0]['bottom']:.2f}) -> BUY PE")
                    ok, fill_price = buy_order(pe_id, PE_qty_use)
                    if ok:
                        Sell = True
                        PE_Existing_trade = pe_id
                        PE_qty = PE_qty_use
                        PE_stop_loss = active_bears[0]['top']
                        PE_entry_price = fill_price
                        PE_entry_time = now.isoformat()
                        save_state()
                    else:
                        log.error(f"PE entry not confirmed by broker — not marking as in-trade for {pe_id}")

            # ------------------- exits: OB invalidation stop, opposite-OB target, EOD -------------------
            if Buy and CE_Existing_trade:
                CE_target = active_bears[0]['bottom'] if active_bears else None
                stop_label = "trailing stop (ST)" if USE_TRAILING_STOP else "stop (OB invalidation)"
                log.info(f"CE {stop_label}: {CE_stop_loss:.2f}  target: {CE_target}")
                exit_ce, reason = False, None
                if current_time >= eod_exit_time:
                    exit_ce, reason = True, f"EOD square-off ({eod_exit_time})"
                elif Low_price <= CE_stop_loss:
                    exit_ce, reason = True, f"{stop_label} {CE_stop_loss:.2f}"
                elif CE_target is not None and High_price >= CE_target:
                    exit_ce, reason = True, f"opposite OB target {CE_target:.2f}"
                if exit_ce:
                    log.info(f"{reason} -> EXIT CE")
                    ok, exit_fill_price = sell_order(CE_Existing_trade, CE_qty)
                    if ok:
                        log_completed_trade("CE", CE_entry_time, CE_entry_price,
                                             now.isoformat(), exit_fill_price, CE_qty, reason)
                        Buy = False
                        CE_Existing_trade = None
                        CE_qty = 0
                        CE_stop_loss = 0
                        CE_entry_price = None
                        CE_entry_time = None
                        save_state()
                    else:
                        log.error(f"CE exit not confirmed by broker — keeping CE_Existing_trade={CE_Existing_trade} qty={CE_qty}, will retry next cycle")

            if Sell and PE_Existing_trade:
                PE_target = active_bulls[0]['top'] if active_bulls else None
                stop_label = "trailing stop (ST)" if USE_TRAILING_STOP else "stop (OB invalidation)"
                log.info(f"PE {stop_label}: {PE_stop_loss:.2f}  target: {PE_target}")
                exit_pe, reason = False, None
                if current_time >= eod_exit_time:
                    exit_pe, reason = True, f"EOD square-off ({eod_exit_time})"
                elif High_price >= PE_stop_loss:
                    exit_pe, reason = True, f"{stop_label} {PE_stop_loss:.2f}"
                elif PE_target is not None and Low_price <= PE_target:
                    exit_pe, reason = True, f"opposite OB target {PE_target:.2f}"
                if exit_pe:
                    log.info(f"{reason} -> EXIT PE")
                    ok, exit_fill_price = sell_order(PE_Existing_trade, PE_qty)
                    if ok:
                        log_completed_trade("PE", PE_entry_time, PE_entry_price,
                                             now.isoformat(), exit_fill_price, PE_qty, reason)
                        Sell = False
                        PE_Existing_trade = None
                        PE_qty = 0
                        PE_stop_loss = 0
                        PE_entry_price = None
                        PE_entry_time = None
                        save_state()
                    else:
                        log.error(f"PE exit not confirmed by broker — keeping PE_Existing_trade={PE_Existing_trade} qty={PE_qty}, will retry next cycle")

            time.sleep(2)

        else:
            log.info("Market Closed (outside defined session). Sleeping 60s.")
            time.sleep(60)

except KeyboardInterrupt:
    log.info("Interrupted by user. Exiting loop. (open positions, if any, are saved in state file for recovery on next start)")
except Exception as e:
    log.error(f"Unexpected error in trading loop: {e}")
