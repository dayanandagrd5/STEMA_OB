import os
import sys
import json
import time
import datetime
import io
import zipfile

import requests
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

APP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP)
import mailer
import upstox_auth

ARCHIVE_URL = "https://archives.nseindia.com/content/nsccl/fao_participant_oi_{}.csv"
BHAVCOPY_URL = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{}_F_0000.csv.zip"
OI_SPURT_URL = "https://www.nseindia.com/api/live-analysis-oi-spurts-underlyings"
SECBAN_URL = "https://nsearchives.nseindia.com/archives/fo/sec_ban/fo_secban_{}.csv"
EXTENDED_MOVE_PCT = 4.0  # signal-day price move beyond this = likely exhaustion/blow-off, not a fresh setup
                         # (2026-10-16 finding: BHEL +4.9% and ICICIGI +1.25% on signal day both reversed
                         # the next day; LICHSGFIN was in F&O ban that same day - see secban_list() below)
NIFTY200_URL = "https://archives.nseindia.com/content/indices/ind_nifty200list.csv"
NIFTY200_CACHE = os.path.join(APP, "nifty200_constituents.csv")
NIFTY200_MAX_AGE_DAYS = 7  # index constituents change rarely - no need to refetch every run
OUT_XLSX = os.path.join(APP, "fo_participant_oi_dashboard_auto.xlsx")
LOG_PATH = os.path.join(APP, "fo_participant_oi_daily.log")
OI_SPURT_HISTORY = os.path.join(APP, "oi_spurt_history.json")
OI_SPURT_HISTORY_MAX_DAYS = 30

RANGE_LOOKBACK_SESSIONS = 15
MIN_OPTION_VOLUME = 5000  # total contracts traded across all strikes/expiries that day -
                         # below this, the stock's options aren't realistically tradable at size
MIN_OPT_TURNOVER_RS = 10_00_00_000  # Rs 10 crore same-day option turnover floor, for the live OI Spurt list
UPSTOX_API = "https://api.upstox.com"
NIFTY_INSTRUMENT_KEY = "NSE_INDEX|Nifty 50"
# label -> (downside fraction of the average range, upside fraction)
SKEW_BY_LABEL = {
    "BEARISH": (0.6, 0.4),
    "BULLISH": (0.4, 0.6),
    "MIXED": (0.5, 0.5),
}

PARTS = ["Client", "DII", "FII", "Pro"]
PLABEL = {"Client": "Clients", "DII": "DIIs", "FII": "FIIs", "Pro": "Pros"}
# bullish_long: True means an INCREASE in the Long column is the bullish
# side (so Added Longs/Closed Shorts = green). False (Puts) means the Long
# side is bearish - buying puts or shorting calls is bearish and must show
# red even though the raw OI change is positive. 2026-10-07 fix: colours
# used to follow the raw sign of the change, which coloured "Added Put
# Longs" and "Added Call Shorts" green even though both are bearish moves.
CATS = [
    ("Index Futures", "Future Index Long", "Future Index Short", True),
    ("Index Call", "Option Index Call Long", "Option Index Call Short", True),
    ("Index Puts", "Option Index Put Long", "Option Index Put Short", False),
    ("Stock Futures", "Future Stock Long", "Future Stock Short", True),
    ("Stock Calls", "Option Stock Call Long", "Option Stock Call Short", True),
    ("Stock Puts", "Option Stock Put Long", "Option Stock Put Short", False),
]


def log(msg):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{stamp}  {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fetch_day(d):
    url = ARCHIVE_URL.format(d.strftime("%d%m%Y"))
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    if r.status_code != 200:
        return None
    df = pd.read_csv(io.StringIO(r.text), skiprows=1)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["Client Type"] != "TOTAL"].set_index("Client Type")
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def nifty200_constituents():
    """NIFTY 200 symbol set - the liquid-options universe. Stock F&O has
    ~200+ names with a listed future, but a lot of them have thin, wide-
    spread option chains that are expensive or impossible to actually trade
    at size; NIFTY 200 is a reasonable proxy for 'has an options market
    worth trading'. Cached to disk since index constituents barely change -
    no need to refetch every run."""
    fresh = (os.path.exists(NIFTY200_CACHE)
             and (time.time() - os.path.getmtime(NIFTY200_CACHE)) < NIFTY200_MAX_AGE_DAYS * 86400)
    if fresh:
        df = pd.read_csv(NIFTY200_CACHE)
    else:
        try:
            r = requests.get(NIFTY200_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            if r.status_code != 200:
                log(f"NIFTY200 list fetch failed: status {r.status_code}")
                if os.path.exists(NIFTY200_CACHE):
                    df = pd.read_csv(NIFTY200_CACHE)
                else:
                    return None
            else:
                df = pd.read_csv(io.StringIO(r.text))
                df.to_csv(NIFTY200_CACHE, index=False)
        except Exception as e:
            log(f"NIFTY200 list fetch failed: {e}")
            if os.path.exists(NIFTY200_CACHE):
                df = pd.read_csv(NIFTY200_CACHE)
            else:
                return None
    return set(df["Symbol"].str.strip())


def secban_list_one_day(d):
    """Symbols in NSE's F&O ban for trade date d specifically. Returns an
    empty set (never None) on any failure/non-trading day, including a 404
    for a weekend/holiday with no file - the caller's filtering logic
    doesn't need a None-check."""
    try:
        url = SECBAN_URL.format(d.strftime("%d%m%Y"))
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        if r.status_code != 200:
            return set()
        # Format: header line, then "<n>,<SYMBOL>" rows - no SYMBOL column
        # name, just split on comma and take the second field.
        syms = set()
        for line in r.text.splitlines()[1:]:
            parts = line.split(",")
            if len(parts) >= 2 and parts[1].strip():
                syms.add(parts[1].strip())
        return syms
    except Exception as e:
        log(f"secban fetch failed for {d}: {e}")
        return set()


SECBAN_LOOKBACK_CALENDAR_DAYS = 4  # covers a long weekend, ~2-3 trading days


def secban_list(d):
    """Union of the ban list for d and the last few calendar days before it.
    A same-day-only check misses a name that rolled OFF ban only a day or
    two ago: 2026-10-16 finding - LICHSGFIN was banned on 2026-10-13 but NOT
    on 2026-10-14, yet it was picked as a Long Buildup 'opportunity' using
    2026-10-14's data and then lost money the next day. A stock still
    working through the forced unwinding from a very recent ban is the same
    risk as one currently banned, just one day removed - recently-banned is
    its own flag worth excluding on, not only currently-banned."""
    out = set()
    for i in range(SECBAN_LOOKBACK_CALENDAR_DAYS):
        out |= secban_list_one_day(d - datetime.timedelta(days=i))
    return out


def stock_futures_buildup(d, top_n=10, universe=None):
    """Downloads NSE's daily F&O Bhavcopy for date d and classifies every
    stock's front-month future into Long Buildup / Short Buildup / Short
    Covering / Long Unwinding (price direction x OI direction) - the
    standard buildup read, same data every stock-buildup screener uses.
    universe: optional set of tickers to restrict to (e.g. NIFTY 200) before
    ranking - keeps picks to names with an actually tradable options market.
    Returns None if that day's bhavcopy isn't published yet."""
    url = BHAVCOPY_URL.format(d.strftime("%Y%m%d"))
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    if r.status_code != 200:
        return None
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
        df = pd.read_csv(z.open(z.namelist()[0]))
    except Exception as e:
        log(f"stock buildup: could not read bhavcopy for {d}: {e}")
        return None
    stf = df[df.FinInstrmTp == "STF"].copy()
    if stf.empty:
        return None
    stf["XpryDt"] = pd.to_datetime(stf["XpryDt"])
    front = stf.sort_values("XpryDt").groupby("TckrSymb").first().reset_index()
    # Full universe's price/OI direction, BEFORE the liquidity/NIFTY200 filters
    # below - returned as "all_classified" so nse_oi_spurt() can tag its own
    # picks with the same category without a second bhavcopy fetch, and so
    # callers can look up ANY symbol's same-day direction (not just the
    # top-N), e.g. to check yesterday's OI-spurt picks' performance today.
    front["pct_price_chg_full"] = (front.ClsPric - front.PrvsClsgPric) / front.PrvsClsgPric * 100

    def classify_row(row):
        if row.pct_price_chg_full >= 0 and row.ChngInOpnIntrst > 0:
            return "Long Buildup"
        if row.pct_price_chg_full < 0 and row.ChngInOpnIntrst > 0:
            return "Short Buildup"
        if row.pct_price_chg_full >= 0 and row.ChngInOpnIntrst <= 0:
            return "Short Covering"
        return "Long Unwinding"

    front["category_full"] = front.apply(classify_row, axis=1)
    all_classified = front.set_index("TckrSymb")[["ClsPric", "pct_price_chg_full", "category_full"]].to_dict("index")

    # Total stock-OPTIONS volume (all strikes/expiries combined, same
    # bhavcopy, no extra download) - NIFTY 200 membership is a liquidity
    # proxy, not a guarantee; this is the real check that the stock's
    # options actually traded today, not just its future.
    opt_vol = df[df.FinInstrmTp == "STO"].groupby("TckrSymb")["TtlTradgVol"].sum()
    front["opt_volume"] = front.TckrSymb.map(opt_vol).fillna(0).astype(int)
    front = front[front.opt_volume >= MIN_OPTION_VOLUME]
    if front.empty:
        return {"counts": {}, "long_buildup": front, "short_buildup": front, "total": 0,
                "all_classified": all_classified}
    # F&O ban (breached market-wide position limits - can only unwind, no new
    # positions allowed) is excluded before ranking, not just flagged: a stock
    # that can't take new positions isn't a genuine fresh buildup opportunity
    # no matter how its OI/price line up. 2026-10-16 finding: LICHSGFIN was in
    # ban the exact day it got picked as a Long Buildup "opportunity".
    banned = secban_list(d)
    if banned:
        front = front[~front.TckrSymb.isin(banned)]
        if front.empty:
            return {"counts": {}, "long_buildup": front, "short_buildup": front, "total": 0,
                    "all_classified": all_classified}
    if universe:
        front = front[front.TckrSymb.isin(universe)]
        if front.empty:
            return {"counts": {}, "long_buildup": front, "short_buildup": front, "total": 0,
                    "all_classified": all_classified}
    front["pct_price_chg"] = front["pct_price_chg_full"]
    front["category"] = front["category_full"]
    counts = front["category"].value_counts().to_dict()
    long_bu = front[front.category == "Long Buildup"].nlargest(top_n, "ChngInOpnIntrst")
    short_bu = front[front.category == "Short Buildup"].nlargest(top_n, "ChngInOpnIntrst")
    return {"counts": counts, "long_buildup": long_bu, "short_buildup": short_bu, "total": len(front),
            "all_classified": all_classified, "banned_today": banned or set()}


def stock_buildup_html(buildup, d):
    if buildup is None:
        return f"<p><i>Stock futures buildup unavailable for {d.isoformat()} (bhavcopy not published yet).</i></p>"
    c = buildup["counts"]
    total = buildup["total"]
    lb, sb = c.get("Long Buildup", 0), c.get("Short Buildup", 0)
    breadth = (
        f"<p><b>Stock futures buildup ({d.isoformat()}, {total} stocks):</b> "
        f"{lb} Long Buildup (price up + OI up, fresh buying) vs {sb} Short Buildup (price down + OI up, fresh selling). "
        f"{c.get('Long Unwinding', 0)} Long Unwinding, {c.get('Short Covering', 0)} Short Covering."
    )
    if lb and sb:
        ratio = lb / sb
        if ratio < 0.3:
            breadth += " Breadth is heavily bearish - very few names saw real buying today."
        elif ratio > 3:
            breadth += " Breadth is heavily bullish - very few names saw real selling today."
    breadth += "</p>"

    def table(df, label):
        if df.empty:
            return f"<p><i>No stocks in {label} today.</i></p>"
        rows = "".join(
            f"<tr><td>{r.TckrSymb}</td><td>{r.ClsPric:,.2f}</td><td>{r.pct_price_chg:+.2f}%</td>"
            f"<td>{int(r.ChngInOpnIntrst):,}</td><td>{int(r.opt_volume):,}</td></tr>"
            for r in df.itertuples()
        )
        return (
            f"<p><b>{label}</b></p>"
            f'<table border="1" cellpadding="4" cellspacing="0" style="border-collapse:collapse;font-size:13px">'
            f"<tr><th>Symbol</th><th>Close</th><th>Price chg</th><th>OI chg</th><th>Option volume</th></tr>{rows}</table>"
        )

    return (
        breadth
        + table(buildup["long_buildup"], "Top Long Buildup (fresh buying)")
        + table(buildup["short_buildup"], "Top Short Buildup (fresh selling)")
        + "<p><i>Not participant-specific - this combines all participant types, since NSE does not publish per-stock OI by participant type.</i></p>"
    )


def trade_card(d, buildup):
    """One concrete, actionable pick distilled from everything else in the
    report: symbol, ATM strike, entry premium, lot size, stop-loss. Added
    2026-10-18 after direct feedback that the report had "a lot of info" but
    no single clear buy/sell call - this is that call.

    Picks the best Long Buildup candidate: prefers one NOT already past
    EXTENDED_MOVE_PCT today (chasing an extended move is the exact pattern
    that reversed on BHEL/WIPRO in the 2026-10 backtest) - falls back to the
    top-ranked one anyway if every candidate is extended, flagged as such.
    Stop-loss is the underlying's own low today: a close back below the day
    it was picked on invalidates the fresh-buying thesis this pick is
    based on. Returns None if there's no Long Buildup candidate at all, or
    if that day's bhavcopy can't be re-fetched for option chain detail."""
    if buildup is None or buildup["long_buildup"].empty:
        return None
    candidates = buildup["long_buildup"]
    non_extended = candidates[candidates.pct_price_chg.abs() <= EXTENDED_MOVE_PCT]
    pick = non_extended.iloc[0] if not non_extended.empty else candidates.iloc[0]
    extended_pick = pick.pct_price_chg > EXTENDED_MOVE_PCT

    url = BHAVCOPY_URL.format(d.strftime("%Y%m%d"))
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    if r.status_code != 200:
        return None
    z = zipfile.ZipFile(io.BytesIO(r.content))
    df = pd.read_csv(z.open(z.namelist()[0]))
    df["XpryDt"] = pd.to_datetime(df["XpryDt"])

    stf = df[(df.FinInstrmTp == "STF") & (df.TckrSymb == pick.TckrSymb)].sort_values("XpryDt")
    if stf.empty:
        return None
    fut = stf.iloc[0]

    sto = df[(df.FinInstrmTp == "STO") & (df.TckrSymb == pick.TckrSymb) & (df.XpryDt == fut.XpryDt)]
    ce = sto[sto.OptnTp == "CE"].copy()
    if ce.empty:
        return None
    ce["dist"] = (ce.StrkPric - fut.ClsPric).abs()
    atm = ce.sort_values("dist").iloc[0]

    return {
        "symbol": pick.TckrSymb, "spot": fut.ClsPric, "spot_low_today": fut.LwPric,
        "strike": atm.StrkPric, "expiry": fut.XpryDt.date().isoformat(),
        "entry_premium": atm.ClsPric, "lot_size": int(atm.NewBrdLotQty),
        "extended": extended_pick, "pct_price_chg": pick.pct_price_chg,
    }


def trade_card_html(card):
    if card is None:
        return "<p><i>No clean Long Buildup candidate today for a trade card.</i></p>"
    warn = ("<p style='color:#c62828'><b>⚠ This name already moved "
            f"{card['pct_price_chg']:+.1f}% today - every candidate was extended, this is the least-bad "
            "option, not a clean entry. Consider waiting for a pullback.</b></p>") if card["extended"] else ""
    return (
        '<div style="border:2px solid #2e7d32;padding:10px;margin:10px 0">'
        f"<h3 style='margin-top:0'>Today's trade card: BUY {card['symbol']} {card['strike']:.0f} CE</h3>"
        f"{warn}"
        f"<ul>"
        f"<li><b>Expiry:</b> {card['expiry']}</li>"
        f"<li><b>Entry (last close):</b> Rs {card['entry_premium']} - confirm against the next session's "
        f"live price before entering, this is the pick day's closing premium, not a live quote</li>"
        f"<li><b>Lot size:</b> {card['lot_size']}</li>"
        f"<li><b>Stop-loss:</b> close of {card['symbol']} futures below Rs {card['spot_low_today']} "
        f"(today's low) - that invalidates the fresh-buying thesis this pick is based on</li>"
        f"</ul>"
        "<p><i>One pick, not investment advice - this is the single cleanest Long Buildup signal from "
        "today's data, picked by the same rules backtested at a 63% next-day hit rate over Oct 1-16. "
        "Still size it like a bet you could lose completely, options decay fast regardless of direction.</i></p>"
        "</div>"
    )


def nse_oi_spurt(top_n=3, universe=None, all_classified=None, banned=None):
    """NSE's own 'OI Spurt' list - live, official, ranked by OI change vs
    each stock's recent AVERAGE OI (avgInOI%), not vs yesterday's absolute
    contract count. This is a genuinely different and better signal than the
    bhavcopy-derived buildup tables above: on 2026-10-13, HCLTECH (the prior
    day's actual biggest mover) ranked #10 here on avgInOI%, while the
    bhavcopy 'conviction' metric (price% x OI%) ranked it #25 - missed it.
    Needs a homepage visit first to pick up NSE's session cookies; the
    homepage request itself commonly returns 403 but still sets usable
    cookies, confirmed working 2026-10-13. Returns None on any failure -
    this is supplementary, a broken NSE endpoint should not break the email.

    2026-10-16 fix: this list used to be pure OI-change magnitude with no
    idea whether that spurt was bullish or bearish, and no idea whether the
    stock had already made its move - of the 3 completed daily batches
    checked, 2 were clean sweeps of losses (BHEL -6.4%/ICICIGI -1.3% both
    reversed hard the day after a signal-day spike; NESTLEIND/ENRIN/
    LICHSGFIN all continued down after a signal-day crash - a bearish
    buildup presented with no bearish label). all_classified (from
    stock_futures_buildup's same-day bhavcopy pass - no extra fetch) tags
    each pick's real category and same-day price move; banned excludes
    anything in the F&O ban list outright (LICHSGFIN was banned the exact
    day it got picked). Extended moves (|pct_price_chg| > EXTENDED_MOVE_PCT)
    are kept but flagged, not silently dropped - still worth showing, just
    not as a fresh setup."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        "Accept": "application/json",
        "Referer": "https://www.nseindia.com/market-data/oi-spurts",
    }
    try:
        s = requests.Session()
        s.get("https://www.nseindia.com", headers=headers, timeout=15)
        r = s.get(OI_SPURT_URL, headers=headers, timeout=15)
        if r.status_code != 200:
            log(f"OI spurt: unexpected status {r.status_code}")
            return None
        data = r.json().get("data", [])
        if not data:
            return None
        # optValue is this symbol's own option turnover (Rs), already in the
        # response - a direct liquidity check, no extra fetch needed.
        data = [d for d in data if d.get("optValue", 0) >= MIN_OPT_TURNOVER_RS]
        if banned:
            data = [d for d in data if d.get("symbol") not in banned]
        if universe:
            data = [d for d in data if d.get("symbol") in universe]
        if all_classified:
            for d in data:
                info = all_classified.get(d["symbol"])
                if info:
                    d["category"] = info["category_full"]
                    d["pct_price_chg"] = round(info["pct_price_chg_full"], 2)
                    d["extended_move"] = abs(info["pct_price_chg_full"]) > EXTENDED_MOVE_PCT
                else:
                    d["category"] = d["pct_price_chg"] = d["extended_move"] = None
        return sorted(data, key=lambda x: x.get("avgInOI", 0), reverse=True)[:top_n]
    except Exception as e:
        log(f"OI spurt fetch failed: {e}")
        return None


def oi_spurt_html(spurts):
    if not spurts:
        return ""
    cat_color = {"Long Buildup": "#2e7d32", "Short Buildup": "#c62828",
                 "Short Covering": "#558b2f", "Long Unwinding": "#8d6e63"}

    def cat_cell(d):
        cat = d.get("category")
        if cat is None:
            return "unknown"
        color = cat_color.get(cat, "#000")
        warn = " ⚠ extended move" if d.get("extended_move") else ""
        return (f'<span style="color:{color};font-weight:bold">{cat}</span> '
                f'({d["pct_price_chg"]:+.1f}% today){warn}')

    rows = "".join(
        f"<tr><td>{d['symbol']}</td><td>{d['latestOI']:,}</td><td>{d['prevOI']:,}</td>"
        f"<td>{d['changeInOI']:+,}</td><td>{d['avgInOI']:+.1f}%</td><td>{d['volume']:,}</td>"
        f"<td>{cat_cell(d)}</td></tr>"
        for d in spurts
    )
    return (
        "<p><b>NSE OI Spurt (live, vs each stock's recent average OI - NSE's own "
        "'unusual activity' ranking, not derived from bhavcopy):</b></p>"
        '<table border="1" cellpadding="4" cellspacing="0" style="border-collapse:collapse;font-size:13px">'
        "<tr><th>Symbol</th><th>Latest OI</th><th>Prev OI</th><th>OI chg</th>"
        "<th>vs avg OI</th><th>Volume</th><th>Direction</th></tr>" + rows + "</table>"
        "<p><i>This is magnitude-of-OI-change only, direction added from the same day's bhavcopy - "
        "'Long Buildup' is the bullish read, 'Short Buildup' is bearish (fresh selling, not a dip to buy). "
        "An extended-move warning means the stock already moved >"
        f"{EXTENDED_MOVE_PCT:.0f}% today - the spurt may just be confirming a move that's already played "
        "out, not a fresh setup. This is a live snapshot at send time, not a fixed EOD figure - the "
        "evening (20:00 IST) run captures it closer to the next session than the pre-market run does.</i></p>"
    )


def load_oi_spurt_history():
    if os.path.exists(OI_SPURT_HISTORY):
        with open(OI_SPURT_HISTORY, encoding="utf-8") as f:
            return json.load(f)
    return []


def save_oi_spurt_run(history, d, spurts):
    """Persists today's OI-spurt picks (symbol, price at pick time, category)
    so the NEXT run can grade them - unlike buildup_performance(), NSE's OI
    Spurt endpoint is a live snapshot with no historical archive, so this is
    the only way to know what it showed on a past day. Trimmed to the most
    recent OI_SPURT_HISTORY_MAX_DAYS entries."""
    if spurts:
        history.append({
            "date": d.isoformat(),
            "picks": [{"symbol": s["symbol"], "price": s.get("underlyingValue"),
                       "category": s.get("category")} for s in spurts],
        })
    history = history[-OI_SPURT_HISTORY_MAX_DAYS:]
    with open(OI_SPURT_HISTORY, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return history


def grade_oi_spurt_history(history, all_classified, d_curr):
    """Checks the most recent PRIOR OI-spurt run's picks against today's
    bhavcopy close - the self-grading the OI Spurt table never had, unlike
    the bhavcopy buildup table's performance_table_html(). Looks up each
    picked symbol in all_classified (today's full, unfiltered bhavcopy pass)
    rather than issuing a new fetch. 'correct' means the stock moved the
    direction its OWN category implied (Long Buildup -> expect up, Short
    Buildup -> expect down) - Short Covering/Long Unwinding picks (the
    direction-neutral categories) are shown but not graded right/wrong."""
    prior = [h for h in history if h["date"] < d_curr.isoformat()]
    if not prior or not all_classified:
        return None
    last = prior[-1]
    rows = []
    for p in last["picks"]:
        info = all_classified.get(p["symbol"])
        if info is None or p.get("price") is None:
            continue
        now_price = info["ClsPric"]
        pct_move = (now_price - p["price"]) / p["price"] * 100
        correct = None
        if p["category"] == "Long Buildup":
            correct = pct_move >= 0
        elif p["category"] == "Short Buildup":
            correct = pct_move < 0
        rows.append({"symbol": p["symbol"], "category": p["category"],
                     "pick_price": p["price"], "now_price": now_price,
                     "pct_move": round(pct_move, 2), "correct": correct})
    if not rows:
        return None
    return {"date": last["date"], "rows": rows}


def oi_spurt_performance_html(graded):
    if graded is None:
        return ""
    gradeable = [r for r in graded["rows"] if r["correct"] is not None]
    hit_rate = f"{sum(r['correct'] for r in gradeable)}/{len(gradeable)}" if gradeable else "n/a"
    rows = "".join(
        f"<tr><td>{r['symbol']}</td><td>{r['category']}</td><td>{r['pick_price']}</td>"
        f"<td>{r['now_price']}</td><td>{r['pct_move']:+.2f}%</td>"
        f"<td>{'✓' if r['correct'] else ('✗' if r['correct'] is False else '-')}</td></tr>"
        for r in graded["rows"]
    )
    return (
        f"<p><b>OI Spurt picks from {graded['date']} - how they actually moved "
        f"(hit rate: {hit_rate}):</b></p>"
        '<table border="1" cellpadding="4" cellspacing="0" style="border-collapse:collapse;font-size:13px">'
        "<tr><th>Symbol</th><th>Category</th><th>Pick price</th><th>Now</th><th>Move</th><th>Correct</th></tr>"
        + rows + "</table>"
    )


def buildup_performance(prev_buildup, d_prev, d_curr):
    """How yesterday's Long/Short Buildup picks (prev_buildup, from d_prev's
    bhavcopy) actually moved by d_curr's close - the 'next trading day'
    bhavcopy is always already published by the time the next day's 08:02
    run happens, so this needs no persistence between runs: both days'
    bhavcopy are re-fetched fresh each time. Returns None if d_curr's
    bhavcopy isn't published yet."""
    if prev_buildup is None:
        return None
    url = BHAVCOPY_URL.format(d_curr.strftime("%Y%m%d"))
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    if r.status_code != 200:
        return None
    z = zipfile.ZipFile(io.BytesIO(r.content))
    df = pd.read_csv(z.open(z.namelist()[0]))
    stf = df[df.FinInstrmTp == "STF"].copy()
    if stf.empty:
        return None
    stf["XpryDt"] = pd.to_datetime(stf["XpryDt"])
    front = stf.sort_values("XpryDt").groupby("TckrSymb").first().reset_index()

    picks = pd.concat([
        prev_buildup["long_buildup"][["TckrSymb", "ClsPric"]].rename(columns={"ClsPric": "pick_close"})
            .assign(signal="Long Buildup (bullish)"),
        prev_buildup["short_buildup"][["TckrSymb", "ClsPric"]].rename(columns={"ClsPric": "pick_close"})
            .assign(signal="Short Buildup (bearish)"),
    ])
    if picks.empty:
        return None
    merged = picks.merge(front[["TckrSymb", "ClsPric"]], on="TckrSymb", how="left").rename(
        columns={"ClsPric": "now_close"})
    merged = merged.dropna(subset=["now_close"])
    if merged.empty:
        return None
    merged["pct_move"] = (merged.now_close - merged.pick_close) / merged.pick_close * 100
    # correct = moved the direction the signal implied (bullish -> up, bearish -> down)
    merged["correct"] = ((merged.signal.str.startswith("Long") & (merged.pct_move >= 0))
                         | (merged.signal.str.startswith("Short") & (merged.pct_move < 0)))
    return merged


def performance_table_html(perf, d_prev, d_curr):
    if perf is None or perf.empty:
        return ""
    hit_rate = round(100 * perf.correct.mean(), 1)
    rows = "".join(
        f'<tr><td>{r.TckrSymb}</td><td>{r.signal}</td><td>{r.pick_close:,.2f}</td>'
        f'<td>{r.now_close:,.2f}</td><td style="color:{"green" if r.pct_move>=0 else "red"}">{r.pct_move:+.2f}%</td>'
        f'<td>{"YES" if r.correct else "no"}</td></tr>'
        for r in perf.itertuples()
    )
    return (
        f"<p><b>Yesterday's buildup picks, how they did ({d_prev.isoformat()} pick -> {d_curr.isoformat()} close):</b> "
        f"{hit_rate}% moved the direction the signal implied.</p>"
        f'<table border="1" cellpadding="4" cellspacing="0" style="border-collapse:collapse;font-size:13px">'
        f"<tr><th>Symbol</th><th>Signal</th><th>{d_prev.isoformat()} close</th>"
        f"<th>{d_curr.isoformat()} close</th><th>Move</th><th>Correct?</th></tr>{rows}</table>"
    )


def latest_three_days(max_lookback=15):
    """Walk back from today, collecting the most recent 3 trading days that
    have a published file - skips weekends/holidays automatically."""
    found = []
    d = datetime.date.today()
    tries = 0
    while len(found) < 3 and tries < max_lookback:
        df = fetch_day(d)
        if df is not None:
            found.append((d, df))
        d -= datetime.timedelta(days=1)
        tries += 1
    if len(found) < 3:
        raise RuntimeError(f"only found {len(found)} published days in the last {max_lookback} days")
    return found  # [(today_or_latest, df), (prev, df), (prev2, df)]


def net_chg(today, d1, p, lcol, scol):
    l_chg = int(today.loc[p, lcol] - d1.loc[p, lcol])
    s_chg = int(today.loc[p, scol] - d1.loc[p, scol])
    return l_chg, s_chg, l_chg - s_chg


def build_dashboard(days):
    (dt0, today), (dt1, d1), (dt2, d2) = days

    wb = Workbook()
    ws = wb.active
    ws.title = "FO Dashboard"

    bold = Font(bold=True)
    hdr_fill = PatternFill("solid", fgColor="D9D9D9")
    green = Font(color="006100", bold=True)
    red = Font(color="9C0006", bold=True)
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center")

    def put(r, c, val, font=None, fill=None, align=None):
        cell = ws.cell(row=r, column=c, value=val)
        if font:
            cell.font = font
        if fill:
            cell.fill = fill
        if align:
            cell.alignment = align
        cell.border = border
        return cell

    def bull_font(value, bullish_long):
        """value is a raw OI change (long-side or long-minus-short). It's
        bullish when bullish_long is True (Futures/Calls) and the value is
        >=0, or when bullish_long is False (Puts) and the value is <0 -
        buying puts / shorting calls is bearish even though the raw number
        is positive."""
        is_bullish = (value >= 0) if bullish_long else (value < 0)
        return green if is_bullish else red

    put(1, 1, f"Futures & Options (as on {dt0.isoformat()})", bold)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=7)
    r = 2
    for cat, lcol, scol, bullish_long in CATS:
        put(r, 2, f"{cat} Longs", bold, hdr_fill, center); ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=3)
        put(r, 4, f"{cat} Shorts", bold, hdr_fill, center); ws.merge_cells(start_row=r, start_column=4, end_row=r, end_column=5)
        put(r, 6, "Net Buy / Sell for Today", bold, hdr_fill, center); ws.merge_cells(start_row=r, start_column=6, end_row=r, end_column=7)
        r += 1
        for p in PARTS:
            l_chg, s_chg, net = net_chg(today, d1, p, lcol, scol)
            # the short side is always the mirror image of the long side
            put(r, 1, PLABEL[p])
            put(r, 2, "Added Longs" if l_chg >= 0 else "Closed Longs", bull_font(l_chg, bullish_long))
            put(r, 3, l_chg)
            put(r, 4, "Added Shorts" if s_chg >= 0 else "Closed Shorts", bull_font(-s_chg, bullish_long))
            put(r, 5, s_chg)
            put(r, 6, "Bought Net" if net >= 0 else "Sold Net", bull_font(net, bullish_long))
            put(r, 7, net)
            r += 1
        put(r, 1, "Total")
        for c in (3, 5, 7):
            put(r, c, "-", align=center)
        r += 2

    rc = 9
    put(1, rc, "Total Positions Carried", bold)
    ws.merge_cells(start_row=1, start_column=rc, end_row=1, end_column=rc + 3)
    r = 2
    for cat, lcol, scol, bullish_long in CATS:
        put(r, rc, "", bold, hdr_fill)
        put(r, rc + 1, "TODAY", bold, hdr_fill, center)
        put(r, rc + 2, "1 DAY AGO", bold, hdr_fill, center)
        put(r, rc + 3, "2 DAYS AGO", bold, hdr_fill, center)
        r += 1
        for p in PARTS:
            nt = int(today.loc[p, lcol] - today.loc[p, scol])
            n1 = int(d1.loc[p, lcol] - d1.loc[p, scol])
            n2 = int(d2.loc[p, lcol] - d2.loc[p, scol])
            put(r, rc, PLABEL[p])
            put(r, rc + 1, nt, bull_font(nt, bullish_long))
            put(r, rc + 2, n1, bull_font(n1, bullish_long))
            put(r, rc + 3, n2, bull_font(n2, bullish_long))
            r += 1
        put(r, rc, "Total")
        for c in (rc + 1, rc + 2, rc + 3):
            put(r, c, "-", align=center)
        r += 2

    rc2 = 14
    put(1, rc2, "Positions Bought / Sold Today", bold)
    ws.merge_cells(start_row=1, start_column=rc2, end_row=1, end_column=rc2 + 2)
    r = 2
    for p in PARTS:
        put(r, rc2, PLABEL[p], bold, hdr_fill)
        ws.merge_cells(start_row=r, start_column=rc2, end_row=r, end_column=rc2 + 2)
        r += 1
        for cat, lcol, scol, bullish_long in CATS:
            _, _, net = net_chg(today, d1, p, lcol, scol)
            put(r, rc2, "Bought Net" if net >= 0 else "Sold Net", bull_font(net, bullish_long))
            put(r, rc2 + 1, cat)
            put(r, rc2 + 2, net, bull_font(net, bullish_long))
            r += 1
        r += 1

    put(r + 1, rc2, f"Built from NSE F&O Participant-wise Open Interest, {dt0.isoformat()} vs {dt1.isoformat()} vs {dt2.isoformat()}. Not investment advice.")
    ws.merge_cells(start_row=r + 1, start_column=rc2, end_row=r + 1, end_column=rc2 + 2)

    widths = {1: 10, 2: 14, 3: 9, 4: 14, 5: 9, 6: 14, 7: 9, 9: 10, 10: 11, 11: 11, 12: 11, 14: 12, 15: 14, 16: 11}
    for col, w in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = w

    for label, d, df in [("TODAY", dt0, today), ("1 DAY AGO", dt1, d1), ("2 DAYS AGO", dt2, d2)]:
        ws2 = wb.create_sheet(f"Raw {d.isoformat()}")
        dd = df.reset_index()
        ws2.append(list(dd.columns))
        for _, row in dd.iterrows():
            ws2.append(list(row))

    wb.save(OUT_XLSX)
    return dt0, dt1, dt2, today, d1


def participant_lean(today, d1, participant):
    """Checks index futures, index calls and index puts for one participant
    and returns (label, legs) where label is BULLISH/BEARISH/MIXED.
    bullish_long follows the same convention as the dashboard colours:
    futures/calls long-side-up = bullish, puts long-side-up = bearish."""
    legs = [
        ("Index Futures", net_chg(today, d1, participant, "Future Index Long", "Future Index Short")[2], True),
        ("Index Calls", net_chg(today, d1, participant, "Option Index Call Long", "Option Index Call Short")[2], True),
        ("Index Puts", net_chg(today, d1, participant, "Option Index Put Long", "Option Index Put Short")[2], False),
    ]
    bullish_count = sum(1 for _, net, bullish_long in legs if (net >= 0) == bullish_long)
    if bullish_count == 3:
        label = "BULLISH"
    elif bullish_count == 0:
        label = "BEARISH"
    else:
        label = "MIXED"
    return label, legs


def market_view_html(dt0, dt1, today, d1):
    """Positioning read, not a prediction - Pro is the next-day signal,
    FII is the 3-day-to-a-week signal (user's own heuristic). Each gets a
    BULLISH/BEARISH/MIXED label: all of futures+calls+puts leaning the same
    way gives a clean label, anything else is MIXED."""
    fii_label, fii_legs = participant_lean(today, d1, "FII")
    pro_label, pro_legs = participant_lean(today, d1, "Pro")

    color = {"BULLISH": "#006100", "BEARISH": "#9C0006", "MIXED": "#806000"}

    def side(v):
        return "net bought" if v >= 0 else "net sold"

    def leg_line(legs):
        return ", ".join(f"{name} {side(net)} {abs(net):,}" for name, net, _ in legs)

    if fii_label == pro_label and fii_label != "MIXED":
        combined = (
            f'<p style="font-size:16px"><b>Combined view: '
            f'<span style="color:{color[fii_label]}">{fii_label}</span></b> - '
            f"both Pro (next-day) and FII (3-day-to-a-week) leaned the same way today, "
            f"which is the stronger version of this read.</p>"
        )
    else:
        combined = (
            f'<p style="font-size:16px"><b>Combined view: MIXED</b> - '
            f"Pro and FII point different ways or are not clean on all three legs, "
            f"so there is no single combined call today.</p>"
        )

    lines = [
        f"<p><b>Market view ({dt0.isoformat()} vs {dt1.isoformat()})</b> - a read of participant positioning, not a price prediction.</p>",
        combined,
        "<ul>",
        f'<li><b>FIIs</b> (3-day-to-a-week view): <b><span style="color:{color[fii_label]}">{fii_label}</span></b> - {leg_line(fii_legs)}</li>',
        f'<li><b>Pros</b> (next-day view): <b><span style="color:{color[pro_label]}">{pro_label}</span></b> - {leg_line(pro_legs)}</li>',
        "</ul>",
        "<p>Pro and FII are different-horizon signals, not one combined call: Pro for the next session, FII for the next 3 days to a week. "
        "NIFTY weekly expiry (Tuesday) is a noisy day for both, and this label never accounts for overnight news or global cues.</p>",
    ]
    return "\n".join(lines)


def project_nifty_range(combined_label):
    """Fetches NIFTY's own daily candles directly from Upstox and projects a
    high/low band for the next session: average daily range over the last
    RANGE_LOOKBACK_SESSIONS trading days, applied to the last close, skewed
    toward whichever side combined_label leans. This is a volatility-based
    range, not a price forecast.

    2026-10-13: rewritten to call Upstox directly instead of reading a local
    market_data.db populated by a SEPARATE long-running feed script. That
    indirection was fragile by construction - this report broke the day that
    other script's cron entry got removed for an unrelated reason, even
    though nothing about THIS report's own logic had changed. Upstox (not
    Kite) because Upstox's login doesn't need Selenium/a browser - Kite's
    headless login reliably fails on GCP (can't locate the TOTP field) even
    though it works locally and on AWS; Upstox already works unattended here
    (see upstox_paper_feed.py). Returns None on any failure rather than
    guessing - this projection is supplementary, not worth crashing the
    whole email over."""
    try:
        if not upstox_auth.ensure_token():
            log("NIFTY range projection skipped - Upstox login failed")
            return None
        with open(os.path.join(APP, "upstox_token.json"), encoding="utf-8") as f:
            access_token = json.load(f)["access_token"]
        headers = {"Authorization": f"Bearer {access_token}", "Accept": "application/json"}
        key = NIFTY_INSTRUMENT_KEY.replace("|", "%7C").replace(" ", "%20")
        to_date = datetime.date.today().isoformat()
        from_date = (datetime.date.today() - datetime.timedelta(days=45)).isoformat()
        r = requests.get(f"{UPSTOX_API}/v2/historical-candle/{key}/day/{to_date}/{from_date}",
                         headers=headers, timeout=30)
        if r.status_code != 200:
            log(f"NIFTY range projection skipped - Upstox historical-candle returned {r.status_code}: {r.text[:200]}")
            return None
        candles = r.json().get("data", {}).get("candles", [])
    except Exception as e:
        log(f"NIFTY range projection skipped - Upstox fetch failed: {e}")
        return None
    if not candles:
        return None
    # Upstox candle rows: [timestamp, open, high, low, close, volume, oi]
    # Upstox returns candles newest-first; sort ascending before anything
    # else so iloc[-1]/tail() below mean "most recent", not "oldest".
    daily = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume", "oi"])
    daily["ts"] = pd.to_datetime(daily["ts"])
    daily = daily.sort_values("ts").reset_index(drop=True)
    daily["day"] = daily["ts"].dt.date
    daily = daily.set_index("day")
    if len(daily) < RANGE_LOOKBACK_SESSIONS:
        return None
    daily["range"] = daily["high"] - daily["low"]
    avg_range = daily["range"].tail(RANGE_LOOKBACK_SESSIONS).mean()
    last_close = float(daily["close"].iloc[-1])
    last_date = daily.index[-1]
    down_frac, up_frac = SKEW_BY_LABEL.get(combined_label, (0.5, 0.5))
    low = last_close - avg_range * down_frac
    high = last_close + avg_range * up_frac
    return {
        "last_date": last_date, "last_close": last_close, "avg_range": avg_range,
        "low": low, "high": high, "down_frac": down_frac, "up_frac": up_frac,
    }


def range_projection_html(proj, combined_label):
    if proj is None:
        return "<p><i>NIFTY range projection unavailable today (could not fetch Upstox data).</i></p>"
    return (
        f"<p><b>NIFTY projected range for the next session</b> (volatility-based, skewed {combined_label.lower()} - not a forecast):</p>"
        f"<ul>"
        f"<li>Last close ({proj['last_date']}): {proj['last_close']:,.0f}</li>"
        f"<li>Average daily range, last {RANGE_LOOKBACK_SESSIONS} sessions: {proj['avg_range']:,.0f} points</li>"
        f"<li><b>Projected low: {proj['low']:,.0f}</b> &nbsp; <b>Projected high: {proj['high']:,.0f}</b> "
        f"(split {int(proj['down_frac']*100)}% down / {int(proj['up_frac']*100)}% up on today's positioning lean)</li>"
        f"</ul>"
        f"<p>This is today's typical daily range applied to the last close and skewed by the positioning label above - "
        f"not a prediction of where price will actually go. News, gaps and global cues can break this range entirely.</p>"
    )


def main():
    try:
        days = latest_three_days()
    except Exception as e:
        log(f"could not fetch 3 days of data: {e}")
        return
    dt0, dt1, dt2, today, d1 = build_dashboard(days)
    log(f"dashboard built for {dt0} vs {dt1} vs {dt2}")
    fii_label, _ = participant_lean(today, d1, "FII")
    pro_label, _ = participant_lean(today, d1, "Pro")
    combined = fii_label if fii_label == pro_label and fii_label != "MIXED" else "MIXED"
    proj = project_nifty_range(combined)
    # Restricted to NIFTY 200 (universe) - options-tradable liquidity only,
    # per explicit instruction. top_n=3 (not the function's default 10):
    # keeps the email to the 3 highest-conviction names per side.
    # 2026-10-18 backtest (Oct 1-16, 33 picks): this Long Buildup table hit
    # 63% next-day and a net +Rs 83.5k across 1-lot ATM-call positions held
    # to today (TCS +444%, INFY +353%/+216% carried several -60/-90% losers)
    # - it's the validated primary signal. The raw OI Spurt table below is
    # supplementary color (no directional filter of its own, see its
    # docstring) - do not treat it as the primary pick list.
    universe = nifty200_constituents()
    log(f"NIFTY 200 universe: {len(universe) if universe else 'unavailable - using full F&O list'}")
    buildup = stock_futures_buildup(dt0, top_n=3, universe=universe)
    prev_buildup = stock_futures_buildup(dt1, top_n=3, universe=universe)
    perf = buildup_performance(prev_buildup, dt1, dt0)
    all_classified = buildup.get("all_classified") if buildup else None
    banned_today = buildup.get("banned_today") if buildup else None
    spurts = nse_oi_spurt(top_n=3, universe=universe, all_classified=all_classified, banned=banned_today)
    spurt_history = load_oi_spurt_history()
    spurt_graded = grade_oi_spurt_history(spurt_history, all_classified, dt0)
    spurt_history = save_oi_spurt_run(spurt_history, dt0, spurts)
    log(f"stock buildup for {dt0}: {buildup['counts'] if buildup else 'unavailable'}")
    log(f"OI spurt: {[d['symbol'] for d in spurts] if spurts else 'unavailable'}"
        f"{' (banned today: ' + str(sorted(banned_today)) + ')' if banned_today else ''}")
    card = trade_card(dt0, buildup)
    log(f"trade card: {card['symbol'] + ' ' + str(card['strike']) + 'CE' if card else 'none'}")
    body = (
        trade_card_html(card)
        + f"<p>F&O Participant-wise Open Interest dashboard, built from NSE's data as on {dt0.isoformat()}, "
        f"compared with {dt1.isoformat()} and {dt2.isoformat()}.</p>"
        + market_view_html(dt0, dt1, today, d1)
        + range_projection_html(proj, combined)
        + "<h3>Primary signal: Long/Short Buildup (bhavcopy-derived, directional)</h3>"
        + stock_buildup_html(buildup, dt0)
        + performance_table_html(perf, dt1, dt0)
        + "<h3>Supplementary: NSE OI Spurt (magnitude-ranked, see caveats below)</h3>"
        + oi_spurt_performance_html(spurt_graded)
        + oi_spurt_html(spurts)
    )
    try:
        mailer.send_email(
            f"F&O Participant OI Dashboard - {dt0.isoformat()} - {combined} (FII {fii_label} / Pro {pro_label})",
            body,
            html=True,
            attachments=[OUT_XLSX],
        )
        log(f"email sent, combined={combined} fii={fii_label} pro={pro_label}")
    except Exception as e:
        log(f"email send failed: {e}")


if __name__ == "__main__":
    main()
