import os
import sys
import time
import math
import datetime
import logging

import numpy as np
import pandas as pd
import pandas_ta as ta
import pytz

from kiteconnect.exceptions import PermissionException

from Auto_toptp_Engine import initialize_kite_session
from ip_update_windows import ensure_ip_whitelisted

IST = pytz.timezone("Asia/Kolkata")

# ---------------- logging ----------------
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nifty_banknifty_913angle_trades.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
    ],
)
log = logging.getLogger("nifty_banknifty_913angle")

# ---------------- CONFIG ----------------
STRIKE_STEPS = {"NIFTY": 50, "BANKNIFTY": 100}
KITE_INTERVALS = {"5m": "5minute", "15m": "15minute"}
HISTORY_DAYS = 15
ST_PERIOD = 10
ST_MULT = 2.0
MASTER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kite_instrument_master.csv")
MASTER_MAX_AGE_DAYS = 3
CAPITAL_CAP_THRESHOLD = 500000  # once funds >= 5L, cap position size
MAX_LOTS_AFTER_CAP = 20
ORDER_STATUS_RETRIES = 5
ORDER_STATUS_DELAY = 1
NIFTY_ALLOWED_WEEKDAYS = {0, 3, 4}   # Mon, Thu, Fri (0=Mon ... 6=Sun) — avoid Tue expiry theta/delta risk
BANKNIFTY_MAX_DTE = 5                # only trade BANKNIFTY within the last 5 days to expiry (premium too high otherwise)

# trading session times (local machine time)
start_time = datetime.time(9, 20)
end_time = datetime.time(23, 55)
exit_time_buffer_seconds = 180  # seconds before end_time to force exit
eod_exit_time = datetime.time(15, 15)  # force-exit any open position at/after this time

# symbols: (symbol_name, kite tradingsymbol on NSE)
symbols = [("NIFTY", "NIFTY 50")]

# trade state
Buy = False
Sell = False
CE_Existing_trade = None
PE_Existing_trade = None
CE_qty = 0
PE_qty = 0
CE_stop_loss = 0
PE_stop_loss = 0

kite = initialize_kite_session()
_instrument_tokens = {}
master_df = pd.DataFrame()

# ---------------- helper functions ----------------
def print_condition_status(label, conditions):
    log.info(f"{label} entry conditions:")
    pending = []
    for name, ok in conditions:
        log.info(f"   {'🟢' if ok else '⏳'} {name}")
        if not ok:
            pending.append(name)
    if not pending:
        log.info(f"   ✅ All conditions met -> {label} entry triggering now")
    else:
        log.info(f"   ⏳ Waiting for: {', '.join(pending)}")

def calculate_indicators(df):
    df = df.copy()
    df['EMA9'] = ta.ema(df['Close'], length=9)
    df['EMA13'] = ta.ema(df['Close'], length=13)
    df['RSI'] = ta.rsi(df['Close'], length=14)
    return df

def calculate_strike(symbol_name, last_price, option_type="ATM", step=None):
    try:
        if step is None:
            step = STRIKE_STEPS.get(symbol_name, 50)
        last_price = float(last_price)
        atm_strike = int(last_price // step) * step
        if option_type.upper() == "CALL":
            return atm_strike - step   # ITM Call
        elif option_type.upper() == "PUT":
            return atm_strike + step   # ITM Put
        else:
            return atm_strike
    except Exception as e:
        log.warning(f"⚠️ Error: {e}, last_price={last_price}")
        return 0

LIMIT_OFFSET_PTS = 1

def get_order_status(order_id, retries=ORDER_STATUS_RETRIES, delay=ORDER_STATUS_DELAY):
    """Poll order_history until the order reaches a terminal state, or give up after `retries`."""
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
    """place_order, with one retry after refreshing the Kite IP whitelist if blocked."""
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
    try:
        ltp = get_ltp(tradingsymbol)
        if ltp:
            order_type, limit_price = kite.ORDER_TYPE_LIMIT, round(ltp + LIMIT_OFFSET_PTS, 1)
        else:
            order_type, limit_price = kite.ORDER_TYPE_MARKET, 0
        oid = _send_order(tradingsymbol, qty, kite.TRANSACTION_TYPE_BUY, order_type, limit_price)
        log.info(f"BUY {order_type} order sent for {tradingsymbol} qty={qty} @ {limit_price} -> order_id={oid}")
        status, status_message = get_order_status(oid)
        if status == "COMPLETE":
            log.info(f"✅ BUY order {oid} COMPLETE for {tradingsymbol} qty={qty}")
            return True
        log.error(f"❌ BUY order {oid} for {tradingsymbol} not filled -> status={status} {status_message or ''}")
        return False
    except Exception as e:
        log.error(f"Buy order failed for {tradingsymbol}: {e}")
        return False

def sell_order(tradingsymbol, qty):
    try:
        ltp = get_ltp(tradingsymbol)
        if ltp:
            order_type, limit_price = kite.ORDER_TYPE_LIMIT, round(ltp - LIMIT_OFFSET_PTS, 1)
        else:
            order_type, limit_price = kite.ORDER_TYPE_MARKET, 0
        oid = _send_order(tradingsymbol, qty, kite.TRANSACTION_TYPE_SELL, order_type, limit_price)
        log.info(f"SELL {order_type} order sent for {tradingsymbol} qty={qty} @ {limit_price} -> order_id={oid}")
        status, status_message = get_order_status(oid)
        if status == "COMPLETE":
            log.info(f"✅ SELL order {oid} COMPLETE for {tradingsymbol} qty={qty}")
            return True
        log.error(f"❌ SELL order {oid} for {tradingsymbol} not filled -> status={status} {status_message or ''}")
        return False
    except Exception as e:
        log.error(f"Sell order failed for {tradingsymbol}: {e}")
        return False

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
    if symbol_name == "NIFTY":
        if today.weekday() not in NIFTY_ALLOWED_WEEKDAYS:
            return False, f"NIFTY: not Mon/Thu/Fri ({today.strftime('%A')}) — skipping entries"
        if expiry is not None and today == expiry:
            return False, "NIFTY: expiry day — skipping entries"
        return True, None
    if symbol_name == "BANKNIFTY":
        if expiry is None:
            return True, None
        dte = (expiry - today).days
        if dte > BANKNIFTY_MAX_DTE:
            return False, f"BANKNIFTY: {dte}d to expiry — only trading last {BANKNIFTY_MAX_DTE} days"
        return True, None
    return True, None

def get_instrument_info(tradingsymbol, exchange=None):
    if master_df.empty:
        return None
    rows = master_df[master_df['tradingsymbol'] == tradingsymbol]
    if exchange:
        rows = rows[rows['exchange'] == exchange]
    if rows.empty:
        return None
    row = rows.iloc[0]
    return {
        "tradingsymbol": row['tradingsymbol'],
        "instrument_token": int(row['instrument_token']),
        "lot_size": int(row['lot_size']),
    }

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

def get_market_data(tradingsymbol, interval='15m', days=HISTORY_DAYS):
    try:
        token = resolve_token(tradingsymbol)
        if not token:
            log.warning(f"Token not found for {tradingsymbol}")
            return pd.DataFrame()
        kite_interval = KITE_INTERVALS.get(interval, interval)
        end_dt = datetime.datetime.now(IST)
        start_dt = end_dt - datetime.timedelta(days=days)
        raw = kite.historical_data(token, start_dt, end_dt, kite_interval, False, False)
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

# ---------------- EMA angle function ----------------
def calculate_ema_angle(df, length=9, bars_back=3):
    """
    Returns the angle in degrees of EMA{length} over the last `bars_back` points.
    Positive angle => upward slope. Negative => downward.
    Returns None if not enough data or on error.
    """
    try:
        ema_col = f"EMA{length}"
        if ema_col not in df.columns:
            df[ema_col] = ta.ema(df['Close'], length=length)
        # need at least bars_back points (use last bars_back)
        series = df[ema_col].dropna()
        if len(series) < bars_back:
            return None
        y = series.iloc[-bars_back:].values
        if len(y) < bars_back:
            return None
        x = np.arange(len(y))
        slope, _ = np.polyfit(x, y, 1)
        angle = math.degrees(math.atan(slope))
        return angle
    except Exception as e:
        log.warning(f"⚠ Error in calculate_ema_angle: {e}")
        return None

# ---------------- supertrend ----------------
def compute_supertrend(df, period=ST_PERIOD, mult=ST_MULT):
    """Returns (direction_array, upper_band, lower_band). dir=1 -> bullish."""
    atr = compute_atr(df, period)
    hl2 = (df["High"] + df["Low"]) / 2
    up = (hl2 + mult * atr).values
    dn = (hl2 - mult * atr).values
    cl = df["Close"].values
    n = len(df)
    fup = np.zeros(n); fdn = np.zeros(n); dire = np.ones(n, dtype=int)
    fup[0] = up[0]; fdn[0] = dn[0]
    for i in range(1, n):
        fup[i] = up[i] if up[i] < fup[i-1] or cl[i-1] > fup[i-1] else fup[i-1]
        fdn[i] = dn[i] if dn[i] > fdn[i-1] or cl[i-1] < fdn[i-1] else fdn[i-1]
        if dire[i-1] == -1 and cl[i] > fup[i]: dire[i] = 1
        elif dire[i-1] == 1 and cl[i] < fdn[i]: dire[i] = -1
        else: dire[i] = dire[i-1]
    return dire, fup, fdn

# ---------------- order block detection (5m) ----------------
def compute_atr(df, period=14):
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"] - df["Close"].shift()).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1).ewm(
        alpha=1 / period, adjust=False).mean()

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
            ov = sum(int(V[max(0, i-k)]) for k in range(3))
            vpct = round(ov / total_vol * 100, 1)
            av = float(atr.iloc[i]) if not np.isnan(atr.iloc[i]) else 0.0
            if av == 0.0 or abs(bt - bb) <= av * max_atr_mult:
                key = (round(bt, 1), round(bb, 1))
                bears.insert(0, {"top": bt, "bottom": bb, "start_idx": bl,
                    "start_time": df.index[bl], "obVolume": ov, "vol_pct": vpct,
                    "fut_vol_pct": 0.0, "type": "Bear",
                    "breaker": False, "break_idx": None, "key": key})
                if len(bears) > max_obs:
                    bears.pop()

    return bulls, bears

# ---------------- main loop ----------------
log.info("Starting trading loop.")
ensure_master_fresh()
master_df = load_master()

try:
    while True:
        now = datetime.datetime.now()
        current_time = now.time()
        log.info(f"Current time: {current_time}")

        # trading window
        if start_time <= current_time <= end_time:
            log.info(f"Waiting for EMA 9 to 13 crossover on {symbols}")
            for symbol_name, ticker in symbols:
                time.sleep(1)
                log.info("=" * 60)
                log.info(f"📌 {symbol_name} MARKET DATA ({ticker})")
                log.info("=" * 60)
                available_funds = get_available_funds()
                log.info(f"Available Funds: {available_funds}")

                df = get_market_data(ticker, interval="15m", days=HISTORY_DAYS)
                if df.empty or len(df) < 15:
                    log.warning(f"Not enough market data for {symbol_name}")
                    continue

                # ------------------- order blocks (5m) -------------------
                df_5m = get_market_data(ticker, interval="5m", days=HISTORY_DAYS)
                bull_obs, bear_obs = detect_order_blocks(df_5m) if not df_5m.empty else ([], [])
                active_bulls = [ob for ob in bull_obs if not ob["breaker"]]
                active_bears = [ob for ob in bear_obs if not ob["breaker"]]
                if active_bulls:
                    nb = active_bulls[0]
                    log.info(f"🟩 Nearest Bull OB (5m): top={nb['top']:.2f} bottom={nb['bottom']:.2f}")
                if active_bears:
                    nb = active_bears[0]
                    log.info(f"🟥 Nearest Bear OB (5m): top={nb['top']:.2f} bottom={nb['bottom']:.2f}")

                close_5m = float(df_5m['Close'].iloc[-1]) if not df_5m.empty else None
                bull_ob_below = close_5m is not None and active_bulls and active_bulls[0]['top'] < close_5m
                bear_ob_above = close_5m is not None and active_bears and active_bears[0]['bottom'] > close_5m

                # ------------------- supertrend direction & stop loss -------------------
                st_dire_15m, st_up_15m, st_dn_15m = compute_supertrend(df)
                st_dir_15m = st_dire_15m[-1]
                st_dir_5m = compute_supertrend(df_5m)[0][-1] if not df_5m.empty else 0
                CE_stop_candidate = float(st_dn_15m[-1])
                PE_stop_candidate = float(st_up_15m[-1])
                log.info(f"SuperTrend 15m: {'Bullish' if st_dir_15m == 1 else 'Bearish'}")
                log.info(f"SuperTrend 5m: {'Bullish' if st_dir_5m == 1 else 'Bearish'}")
                log.info(f"Stop Loss (ST 15m) -> CE: {CE_stop_candidate:.2f}  PE: {PE_stop_candidate:.2f}")

                # ------------------- inside trading loop -------------------
                df = calculate_indicators(df)

                # compute EMA9 angle (3-bar fit)
                ema9_angle = calculate_ema_angle(df, length=9, bars_back=3)
                log.info(f" EMA 9 angle: {ema9_angle:.2f}°" if ema9_angle is not None else " EMA 9 angle: n/a")

                Close_price = float(df['Close'].dropna().iloc[-1])
                log.info(f"Close: {Close_price}")

                atm_strike = calculate_strike(symbol_name, Close_price)
                log.info(f"ATM strike: {atm_strike}")

                put_strike = calculate_strike(symbol_name, Close_price, "PUT")
                log.info(f"PUT ITM strike: {put_strike}")

                call_strike = calculate_strike(symbol_name, Close_price, "CALL")
                log.info(f"CALL ITM strike: {call_strike}")

                ce_info = get_option_details(symbol_name, call_strike, "CE")
                pe_info = get_option_details(symbol_name, put_strike, "PE")
                ce_id = ce_info["tradingsymbol"] if ce_info else None
                pe_id = pe_info["tradingsymbol"] if pe_info else None
                log.info(f"CE_id: {ce_id} PE_id: {pe_id}")

                CE_lot_size = ce_info["lot_size"] if ce_info else 0
                PE_lot_size = pe_info["lot_size"] if pe_info else 0
                log.info(f"CE lot size: {CE_lot_size} PE lot size: {PE_lot_size}")

                CE_ltp = get_ltp(ce_id) if ce_id else None
                PE_ltp = get_ltp(pe_id) if pe_id else None
                log.info(f"CE LTP: {CE_ltp} PE LTP: {PE_ltp}")

                CE_qty_use = calculate_dynamic_qty(CE_lot_size, CE_ltp, available_funds) if CE_ltp else 0
                PE_qty_use = calculate_dynamic_qty(PE_lot_size, PE_ltp, available_funds) if PE_ltp else 0
                log.info(f"CE qty: {CE_qty_use} PE qty: {PE_qty_use}")

                tradeable, gate_reason = is_symbol_tradeable(symbol_name)
                if not tradeable:
                    log.info(f"⛔ {gate_reason}")

                # ------------------- signals -------------------
                if len(df) < 3:
                    continue

                # keep same indexing you used previously
                prev_ema9 = df['EMA9'].iloc[-3]
                prev_ema13 = df['EMA13'].iloc[-3]
                curr_ema9 = df['EMA9'].iloc[-2]
                curr_ema13 = df['EMA13'].iloc[-2]

                # 🔹 BUY CE (5m OB below close + 5m ST bullish + 15m ST bullish + EMA9/13 bullish crossover)
                if pd.notna(prev_ema9) and pd.notna(prev_ema13) and pd.notna(curr_ema9) and pd.notna(curr_ema13):
                    ema_bull_cross = prev_ema9 < prev_ema13 and curr_ema9 > curr_ema13
                    ema_bear_cross = prev_ema9 > prev_ema13 and curr_ema9 < curr_ema13

                    if not Buy:
                        print_condition_status("CE", [
                            ("5m OB below price", bull_ob_below),
                            ("ST 5m Bullish", st_dir_5m == 1),
                            ("ST 15m Bullish", st_dir_15m == 1),
                            ("EMA9 crossed ABOVE EMA13", ema_bull_cross),
                        ])
                    if not Sell:
                        print_condition_status("PE", [
                            ("5m OB above price", bear_ob_above),
                            ("ST 5m Bearish", st_dir_5m == -1),
                            ("ST 15m Bearish", st_dir_15m == -1),
                            ("EMA9 crossed BELOW EMA13", ema_bear_cross),
                        ])

                    if tradeable and ema_bull_cross and bull_ob_below and st_dir_5m == 1 and st_dir_15m == 1 and not Buy and current_time < eod_exit_time:
                        if ce_id and CE_qty_use > 0:
                            log.info("5m OB below close + 5m/15m ST bullish + EMA9 crossed ABOVE EMA13 -> BUY CE")
                            if buy_order(ce_id, CE_qty_use):
                                Buy = True
                                CE_Existing_trade = ce_id
                                CE_qty = CE_qty_use
                            else:
                                log.error(f"CE entry not confirmed by broker — not marking as in-trade for {ce_id}")

                    # 🔹 BUY PE (5m OB above close + 5m ST bearish + 15m ST bearish + EMA9/13 bearish crossover)
                    if tradeable and ema_bear_cross and bear_ob_above and st_dir_5m == -1 and st_dir_15m == -1 and not Sell and current_time < eod_exit_time:
                        if pe_id and PE_qty_use > 0:
                            log.info("5m OB above close + 5m/15m ST bearish + EMA9 crossed BELOW EMA13 -> BUY PE")
                            if buy_order(pe_id, PE_qty_use):
                                Sell = True
                                PE_Existing_trade = pe_id
                                PE_qty = PE_qty_use
                            else:
                                log.error(f"PE entry not confirmed by broker — not marking as in-trade for {pe_id}")

                # ------------------- exits -------------------
                RSI_now = float(df['RSI'].dropna().iloc[-1]) if df['RSI'].notna().any() else None

                # Exit CE: EMA reverse cross, ST trailing stop hit, opposite OB target hit, or RSI >= 88
                if Buy and CE_Existing_trade:
                    CE_stop_loss = CE_stop_candidate   # trail stop to current 5m ST value
                    CE_target = active_bears[0]['bottom'] if active_bears else None
                    log.info(f"CE trailing stop: {CE_stop_loss:.2f}  target: {CE_target}")
                    exit_ce, reason = False, None
                    if current_time >= eod_exit_time:
                        exit_ce, reason = True, f"EOD square-off ({eod_exit_time})"
                    elif prev_ema9 > prev_ema13 and curr_ema9 < curr_ema13:
                        exit_ce, reason = True, "EMA9 crossed BELOW EMA13"
                    elif Close_price <= CE_stop_loss:
                        exit_ce, reason = True, f"Close hit SuperTrend stop {CE_stop_loss:.2f}"
                    elif CE_target is not None and Close_price >= CE_target:
                        exit_ce, reason = True, f"Close hit opposite OB target {CE_target:.2f}"
                    elif RSI_now is not None and RSI_now >= 88:
                        exit_ce, reason = True, f"RSI {RSI_now:.2f} >= 88"
                    if exit_ce:
                        log.info(f"{reason} -> EXIT CE")
                        if sell_order(CE_Existing_trade, CE_qty):
                            Buy = False
                            CE_Existing_trade = None
                            CE_qty = 0
                            CE_stop_loss = 0
                        else:
                            log.error(f"CE exit not confirmed by broker — keeping CE_Existing_trade={CE_Existing_trade} qty={CE_qty}, will retry next cycle")

                # Exit PE: EMA reverse cross, ST trailing stop hit, opposite OB target hit, or RSI >= 88
                if Sell and PE_Existing_trade:
                    PE_stop_loss = PE_stop_candidate   # trail stop to current 5m ST value
                    PE_target = active_bulls[0]['top'] if active_bulls else None
                    log.info(f"PE trailing stop: {PE_stop_loss:.2f}  target: {PE_target}")
                    exit_pe, reason = False, None
                    if current_time >= eod_exit_time:
                        exit_pe, reason = True, f"EOD square-off ({eod_exit_time})"
                    elif prev_ema9 < prev_ema13 and curr_ema9 > curr_ema13:
                        exit_pe, reason = True, "EMA9 crossed ABOVE EMA13"
                    elif Close_price >= PE_stop_loss:
                        exit_pe, reason = True, f"Close hit SuperTrend stop {PE_stop_loss:.2f}"
                    elif PE_target is not None and Close_price <= PE_target:
                        exit_pe, reason = True, f"Close hit opposite OB target {PE_target:.2f}"
                    elif RSI_now is not None and RSI_now >= 88:
                        exit_pe, reason = True, f"RSI {RSI_now:.2f} >= 88"
                    if exit_pe:
                        log.info(f"{reason} -> EXIT PE")
                        if sell_order(PE_Existing_trade, PE_qty):
                            Sell = False
                            PE_Existing_trade = None
                            PE_qty = 0
                            PE_stop_loss = 0
                        else:
                            log.error(f"PE exit not confirmed by broker — keeping PE_Existing_trade={PE_Existing_trade} qty={PE_qty}, will retry next cycle")

            time.sleep(2)

        else:
            # outside trading window
            log.info("Market Closed (outside defined session). Sleeping 60s.")
            time.sleep(60)

except KeyboardInterrupt:
    log.info("Interrupted by user. Exiting loop.")
except Exception as e:
    log.error(f"Unexpected error in trading loop: {e}")
