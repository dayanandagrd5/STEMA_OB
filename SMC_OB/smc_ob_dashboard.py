"""
smc_ob_dashboard.py — Read-only monitoring dashboard for the pure SMC_OB_*.py bot
family (NIFTY/BANKNIFTY/SENSEX/CRUDEOIL).

This is a SEPARATE Flask app from smc_engine.py (which serves templates/index.html
on port 5001 for the older score-based SMC_OB/SMC_FVG/SMC_BRK system). Nothing in
smc_engine.py or index.html is touched or imported here.

Does NOT place orders and does NOT import any SMC_OB_*.py bot file directly — those
files start their live polling loop at module import time (no __main__ guard), so
importing one here would launch a second copy of its trading loop. Instead, the
order-block detection algorithm and per-symbol config are duplicated read-only,
mirroring backtest_pure_smc_ob_multi.py.

Serves:
  GET /                            -> templates/smc_ob_dashboard.html
  GET /api/candles?symbol=NIFTY    -> 5m OHLCV + bull/bear order blocks for the chart
  GET /api/state                   -> live shared position-state JSON (all symbols)
  GET /api/trades?symbol=NIFTY     -> that symbol's logged PAPER trades (real option fills)
  GET /api/backtest?symbol=NIFTY   -> last N days' BACKTESTED trades (index-level entry/exit,
                                       same gating + MIN_ZONE_ATR_RATIO as the live bot) — this
                                       is what feeds the chart's entry/exit markers by default,
                                       since backtest prices are index points (same scale as the
                                       chart) while live paper trades are option premiums and
                                       can only be time-anchored, not price-anchored.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import datetime

import numpy as np
import pandas as pd
import pytz
from flask import Flask, render_template, request, jsonify

from Auto_toptp_Engine import initialize_kite_session

IST = pytz.timezone("Asia/Kolkata")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_PATH = os.path.join(BASE_DIR, "kite_instrument_master.csv")
SHARED_STATE_PATH = os.path.join(BASE_DIR, "pure_smc_ob_paper_state.json")  # PAPER_TRADING=True in all 4 bots
HISTORY_DAYS = 15
BACKTEST_DAYS = 30
SWING_LENGTH = 10
OPTION_DELTA = 0.45  # ATM option delta proxy for the estimated Rs P&L column — same as
                     # backtest_pure_smc_ob_multi.py, NOT a real option fill.

# Mirrors each live SMC_OB_*.py bot's own entry gate (see backtest_pure_smc_ob_multi.py,
# which validated these MIN_ZONE_ATR_RATIO choices against the SAME gates).
NIFTY_ALLOWED_WEEKDAYS = {0, 3, 4}   # Mon, Thu, Fri
BANKNIFTY_MAX_DTE = 5
EOD_EXIT_TIME = {"NIFTY": datetime.time(15, 0), "BANKNIFTY": datetime.time(15, 0),
                  "SENSEX": datetime.time(15, 0), "CRUDEOIL": datetime.time(23, 0)}

# Locked SuperTrend config — same ST_PERIOD/ST_MULT validated and already in use
# elsewhere in this codebase (9-13Anlge_*.py, smc_engine.py). Reused here, not
# re-tuned, for an experimental trailing-stop variant of the OB backtest.
ST_PERIOD = 7
ST_MULT = 2.0

app = Flask(__name__, template_folder="templates")
kite = initialize_kite_session()
_master_df = pd.read_csv(MASTER_PATH, low_memory=False)

# Mirrors the live SMC_OB_*.py bots' own config (see their CONFIG sections).
SYMBOL_CONFIGS = {
    "NIFTY":     {"underlying_exchange": "NSE", "underlying_symbol": "NIFTY 50",
                  "min_zone_atr_ratio": 1.5,
                  "paper_trades_csv": os.path.join(BASE_DIR, "pure_smc_ob_nifty_paper_trades.csv")},
    "BANKNIFTY": {"underlying_exchange": "NSE", "underlying_symbol": "NIFTY BANK",
                  "min_zone_atr_ratio": 0.8,
                  "paper_trades_csv": os.path.join(BASE_DIR, "pure_smc_ob_banknifty_paper_trades.csv")},
    "SENSEX":    {"underlying_exchange": "BSE", "underlying_symbol": "SENSEX",
                  "min_zone_atr_ratio": 0.8,
                  "paper_trades_csv": os.path.join(BASE_DIR, "pure_smc_ob_sensex_paper_trades.csv")},
    "CRUDEOIL":  {"underlying_exchange": "MCX", "underlying_symbol": None,  # resolved via resolve_current_future()
                  "min_zone_atr_ratio": 1.5,
                  "paper_trades_csv": os.path.join(BASE_DIR, "pure_smc_ob_crudeoil_paper_trades.csv")},
}

_token_cache = {}


def _next_weekly_expiry(d):
    """NIFTY/BANKNIFTY weekly options expire on Tuesday in this environment."""
    days_ahead = (1 - d.weekday()) % 7
    return d + datetime.timedelta(days=days_ahead)


def entry_allowed(symbol_name, bar_date):
    if symbol_name == "NIFTY":
        return bar_date.weekday() in NIFTY_ALLOWED_WEEKDAYS
    if symbol_name == "BANKNIFTY":
        dte = (_next_weekly_expiry(bar_date) - bar_date).days
        return dte <= BANKNIFTY_MAX_DTE
    return True  # SENSEX/CRUDEOIL have no weekday/DTE gate in their live bots


def get_lot_size(symbol_name):
    opt_segment = {"NIFTY": "NFO-OPT", "BANKNIFTY": "NFO-OPT",
                   "SENSEX": "BFO-OPT", "CRUDEOIL": "MCX-OPT"}[symbol_name]
    sub = _master_df[(_master_df["name"] == symbol_name) & (_master_df["segment"] == opt_segment)]
    if sub.empty:
        return 1
    return int(sub["lot_size"].mode().iloc[0])


def compute_supertrend(df, period=ST_PERIOD, mult=ST_MULT):
    """Returns (direction_array, upper_band, lower_band). dir=1 -> bullish.
    Identical to smc_engine.py's compute_supertrend — kept in sync deliberately."""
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


def run_backtest(df_5m, min_zone_atr_ratio, symbol_name, eod_exit_time, trail_with_supertrend=False,
                  st_period=ST_PERIOD, st_mult=ST_MULT):
    """Mirrors backtest_pure_smc_ob_multi.py's run_backtest exactly (same entry/stop/target
    rules as the live SMC_OB_*.py bots), gated by entry_allowed() so the trades shown here
    match what the live bot would actually have taken — not an optimistic ungated sweep.

    trail_with_supertrend=True is an EXPERIMENTAL variant, not used by any live bot: once
    in a trade, the stop ratchets toward the current SuperTrend line (only ever tightening,
    never loosening) instead of staying fixed at the entry OB's far boundary for the whole
    trade. SuperTrend is computed once on the full series up front — safe to do (no
    look-ahead) since its recursive formula at bar i only depends on bars <= i."""
    if df_5m.empty or len(df_5m) < SWING_LENGTH + 5:
        return []
    lot_size = get_lot_size(symbol_name)
    trades = []
    Buy = Sell = False
    CE_entry = PE_entry = None
    CE_stop = PE_stop = None

    st_dn = st_up = None
    if trail_with_supertrend:
        _, st_up, st_dn = compute_supertrend(df_5m, st_period, st_mult)

    for i in range(SWING_LENGTH + 1, len(df_5m)):
        bar_time = df_5m.index[i]
        bar_clock = bar_time.time()
        gate_ok = entry_allowed(symbol_name, bar_time.date())
        df_so_far = df_5m.iloc[:i + 1]

        bulls, bears = detect_order_blocks(df_so_far)
        active_bulls = [o for o in bulls if not o["breaker"] and o["zone_atr_ratio"] >= min_zone_atr_ratio]
        active_bears = [o for o in bears if not o["breaker"] and o["zone_atr_ratio"] >= min_zone_atr_ratio]

        Close_price = float(df_5m["Close"].iloc[i])
        High_price = float(df_5m["High"].iloc[i])
        Low_price = float(df_5m["Low"].iloc[i])

        if gate_ok and not Buy and not Sell and active_bulls and active_bulls[0]["top"] < Close_price \
                and bar_clock < eod_exit_time:
            ob = active_bulls[0]
            if Low_price <= ob["top"]:
                Buy = True
                CE_entry = {"time": bar_time, "price": ob["top"]}
                CE_stop = ob["bottom"]

        if gate_ok and not Buy and not Sell and active_bears and active_bears[0]["bottom"] > Close_price \
                and bar_clock < eod_exit_time:
            ob = active_bears[0]
            if High_price >= ob["bottom"]:
                Sell = True
                PE_entry = {"time": bar_time, "price": ob["bottom"]}
                PE_stop = ob["top"]

        if Buy:
            if trail_with_supertrend:
                CE_stop = max(CE_stop, float(st_dn[i]))  # only ever tightens, never loosens
            CE_target = active_bears[0]["bottom"] if active_bears else None
            exit_ce, reason, exit_price = False, None, Close_price
            if bar_clock >= eod_exit_time:
                exit_ce, reason, exit_price = True, f"EOD square-off ({eod_exit_time})", Close_price
            elif Low_price <= CE_stop:
                stop_label = "trailing stop (ST)" if trail_with_supertrend else "OB invalidated, stop"
                exit_ce, reason, exit_price = True, f"{stop_label} {CE_stop:.2f}", CE_stop
            elif CE_target is not None and High_price >= CE_target:
                exit_ce, reason, exit_price = True, f"opposite OB target {CE_target:.2f}", CE_target
            if exit_ce:
                pts = exit_price - CE_entry["price"]
                trades.append({
                    "side": "CE", "entry_time": CE_entry["time"].isoformat(), "entry_price": round(CE_entry["price"], 2),
                    "exit_time": bar_time.isoformat(), "exit_price": round(exit_price, 2), "reason": reason,
                    "pts": round(pts, 2), "pnl_est_rs": round(pts * OPTION_DELTA * lot_size, 0),
                })
                Buy = False
                CE_entry = None

        if Sell:
            if trail_with_supertrend:
                PE_stop = min(PE_stop, float(st_up[i]))  # only ever tightens, never loosens
            PE_target = active_bulls[0]["top"] if active_bulls else None
            exit_pe, reason, exit_price = False, None, Close_price
            if bar_clock >= eod_exit_time:
                exit_pe, reason, exit_price = True, f"EOD square-off ({eod_exit_time})", Close_price
            elif High_price >= PE_stop:
                stop_label = "trailing stop (ST)" if trail_with_supertrend else "OB invalidated, stop"
                exit_pe, reason, exit_price = True, f"{stop_label} {PE_stop:.2f}", PE_stop
            elif PE_target is not None and Low_price <= PE_target:
                exit_pe, reason, exit_price = True, f"opposite OB target {PE_target:.2f}", PE_target
            if exit_pe:
                pts = PE_entry["price"] - exit_price
                trades.append({
                    "side": "PE", "entry_time": PE_entry["time"].isoformat(), "entry_price": round(PE_entry["price"], 2),
                    "exit_time": bar_time.isoformat(), "exit_price": round(exit_price, 2), "reason": reason,
                    "pts": round(pts, 2), "pnl_est_rs": round(pts * OPTION_DELTA * lot_size, 0),
                })
                Sell = False
                PE_entry = None

    return trades


def resolve_token(tradingsymbol, exchange):
    key = (tradingsymbol, exchange)
    if key in _token_cache:
        return _token_cache[key]
    for inst in kite.instruments(exchange):
        if inst["tradingsymbol"] == tradingsymbol:
            _token_cache[key] = int(inst["instrument_token"])
            return _token_cache[key]
    raise ValueError(f"Token not found for {tradingsymbol} on {exchange}")


def resolve_current_future_token():
    rows = _master_df[(_master_df["name"] == "CRUDEOIL") & (_master_df["segment"] == "MCX-FUT")].copy()
    if rows.empty:
        return None
    rows["expiry"] = pd.to_datetime(rows["expiry"]).dt.date
    today = datetime.date.today()
    rows = rows[rows["expiry"] >= today]
    if rows.empty:
        return None
    row = rows.sort_values("expiry").iloc[0]
    return int(row["instrument_token"])


def fetch_candles(token, kite_interval="5minute", days=HISTORY_DAYS):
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
        df["Date"] = df["Date"].dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata")
    else:
        df["Date"] = df["Date"].dt.tz_convert("Asia/Kolkata")
    df.set_index("Date", inplace=True)
    df["Volume"] = df["Volume"].fillna(0).astype(int)
    return df[["Open", "High", "Low", "Close", "Volume"]].copy()


def compute_atr(df, period=10):
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"] - df["Close"].shift()).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1).ewm(alpha=1 / period, adjust=False).mean()


def detect_order_blocks(df, swing_length=SWING_LENGTH, atr_period=10, max_atr_mult=3.5, max_obs=30):
    """Identical algorithm to SMC_OB_NIFTY.py / backtest_pure_smc_ob_multi.py — kept in
    sync deliberately so the dashboard's zones match what the live bots actually traded."""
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
        fh = H[p + 1:i + 1]; fl = L[p + 1:i + 1]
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
                sl = L[s:e + 1]; sh = H[s:e + 1]
                rp = int(np.argmin(sl))
                bb, bt, bl = float(sl.min()), float(sh[rp]), s + rp
            else:
                fi = min(last_top["x"] + 1, n - 1)
                bb, bt, bl = float(L[fi]), float(H[fi]), fi
            body_lo = min(float(O[bl]), float(C[bl]))
            body_hi = max(float(O[bl]), float(C[bl]))
            bb = min(bb, body_lo); bt = max(bt, body_hi)
            ov = sum(int(V[max(0, i - k)]) for k in range(3))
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
                sh = H[s:e + 1]; sl = L[s:e + 1]
                rp = int(np.argmax(sh))
                bt, bb, bl = float(sh.max()), float(sl[rp]), s + rp
            else:
                fi = min(last_bot["x"] + 1, n - 1)
                bt, bb, bl = float(H[fi]), float(L[fi]), fi
            body_lo = min(float(O[bl]), float(C[bl]))
            body_hi = max(float(O[bl]), float(C[bl]))
            bb = min(bb, body_lo); bt = max(bt, body_hi)
            ov = sum(int(V[max(0, i - k)]) for k in range(3))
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


def _ob_to_json(ob, last_time_iso, min_ratio):
    return {
        "top": ob["top"], "bottom": ob["bottom"],
        "start_time": ob["start_time"].isoformat(),
        "end_time": last_time_iso,
        "breaker": bool(ob["breaker"]),
        "zone_atr_ratio": ob["zone_atr_ratio"],
        "active": (not ob["breaker"]) and ob["zone_atr_ratio"] >= min_ratio,
    }


@app.route("/")
def index():
    return render_template("smc_ob_dashboard.html")


def _fetch_symbol_df(symbol, cfg, days):
    if symbol == "CRUDEOIL":
        token = resolve_current_future_token()
        if token is None:
            raise ValueError("no live CRUDEOIL future found")
    else:
        token = resolve_token(cfg["underlying_symbol"], cfg["underlying_exchange"])
    return fetch_candles(token, days=days)


@app.route("/api/candles")
def api_candles():
    symbol = request.args.get("symbol", "NIFTY").upper()
    cfg = SYMBOL_CONFIGS.get(symbol)
    if cfg is None:
        return jsonify({"error": f"unknown symbol {symbol}"}), 400
    days = int(request.args.get("days", HISTORY_DAYS))

    try:
        df = _fetch_symbol_df(symbol, cfg, days)
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    if df.empty:
        return jsonify({"error": "no candle data returned"}), 502

    bulls, bears = detect_order_blocks(df)
    last_time_iso = df.index[-1].isoformat()
    min_ratio = cfg["min_zone_atr_ratio"]

    return jsonify({
        "symbol": symbol,
        "min_zone_atr_ratio": min_ratio,
        "time": [t.isoformat() for t in df.index],
        "open": df["Open"].round(2).tolist(),
        "high": df["High"].round(2).tolist(),
        "low": df["Low"].round(2).tolist(),
        "close": df["Close"].round(2).tolist(),
        "volume": df["Volume"].tolist(),
        "bulls": [_ob_to_json(o, last_time_iso, min_ratio) for o in bulls],
        "bears": [_ob_to_json(o, last_time_iso, min_ratio) for o in bears],
    })


@app.route("/api/backtest")
def api_backtest():
    symbol = request.args.get("symbol", "NIFTY").upper()
    cfg = SYMBOL_CONFIGS.get(symbol)
    if cfg is None:
        return jsonify({"error": f"unknown symbol {symbol}"}), 400
    days = int(request.args.get("days", BACKTEST_DAYS))

    try:
        df = _fetch_symbol_df(symbol, cfg, days)
    except Exception as e:
        return jsonify({"error": str(e)}), 502
    if df.empty:
        return jsonify({"error": "no candle data returned"}), 502

    trades = run_backtest(df, cfg["min_zone_atr_ratio"], symbol, EOD_EXIT_TIME[symbol])
    wins = sum(1 for t in trades if t["pts"] > 0)
    return jsonify({
        "symbol": symbol, "days": days,
        "trades": trades,
        "summary": {
            "count": len(trades), "wins": wins,
            "win_rate": round(wins / len(trades) * 100, 1) if trades else 0.0,
            "total_pts": round(sum(t["pts"] for t in trades), 2),
            "total_pnl_est_rs": round(sum(t["pnl_est_rs"] for t in trades), 0),
        },
    })


@app.route("/api/state")
def api_state():
    if not os.path.exists(SHARED_STATE_PATH):
        return jsonify({})
    try:
        with open(SHARED_STATE_PATH) as f:
            import json
            return jsonify(json.load(f))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/trades")
def api_trades():
    symbol = request.args.get("symbol", "NIFTY").upper()
    cfg = SYMBOL_CONFIGS.get(symbol)
    if cfg is None:
        return jsonify({"error": f"unknown symbol {symbol}"}), 400
    csv_path = cfg["paper_trades_csv"]
    if not os.path.exists(csv_path):
        return jsonify([])
    try:
        df = pd.read_csv(csv_path)
        return jsonify(df.to_dict(orient="records"))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002, debug=False, use_reloader=False)
