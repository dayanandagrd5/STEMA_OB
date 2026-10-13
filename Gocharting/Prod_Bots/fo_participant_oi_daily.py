import os
import sys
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
import sqlite3

ARCHIVE_URL = "https://archives.nseindia.com/content/nsccl/fao_participant_oi_{}.csv"
BHAVCOPY_URL = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{}_F_0000.csv.zip"
OI_SPURT_URL = "https://www.nseindia.com/api/live-analysis-oi-spurts-underlyings"
OUT_XLSX = os.path.join(APP, "fo_participant_oi_dashboard_auto.xlsx")
LOG_PATH = os.path.join(APP, "fo_participant_oi_daily.log")

MARKET_DB = os.path.join(APP, "market_data.db")
RANGE_LOOKBACK_SESSIONS = 15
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


def stock_futures_buildup(d, top_n=10):
    """Downloads NSE's daily F&O Bhavcopy for date d and classifies every
    stock's front-month future into Long Buildup / Short Buildup / Short
    Covering / Long Unwinding (price direction x OI direction) - the
    standard buildup read, same data every stock-buildup screener uses.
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
    front["pct_price_chg"] = (front.ClsPric - front.PrvsClsgPric) / front.PrvsClsgPric * 100

    def classify(row):
        if row.pct_price_chg >= 0 and row.ChngInOpnIntrst > 0:
            return "Long Buildup"
        if row.pct_price_chg < 0 and row.ChngInOpnIntrst > 0:
            return "Short Buildup"
        if row.pct_price_chg >= 0 and row.ChngInOpnIntrst <= 0:
            return "Short Covering"
        return "Long Unwinding"

    front["category"] = front.apply(classify, axis=1)
    counts = front["category"].value_counts().to_dict()
    long_bu = front[front.category == "Long Buildup"].nlargest(top_n, "ChngInOpnIntrst")
    short_bu = front[front.category == "Short Buildup"].nlargest(top_n, "ChngInOpnIntrst")
    return {"counts": counts, "long_buildup": long_bu, "short_buildup": short_bu, "total": len(front)}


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
            f"<tr><td>{r.TckrSymb}</td><td>{r.ClsPric:,.2f}</td><td>{r.pct_price_chg:+.2f}%</td><td>{int(r.ChngInOpnIntrst):,}</td></tr>"
            for r in df.itertuples()
        )
        return (
            f"<p><b>{label}</b></p>"
            f'<table border="1" cellpadding="4" cellspacing="0" style="border-collapse:collapse;font-size:13px">'
            f"<tr><th>Symbol</th><th>Close</th><th>Price chg</th><th>OI chg</th></tr>{rows}</table>"
        )

    return (
        breadth
        + table(buildup["long_buildup"], "Top Long Buildup (fresh buying)")
        + table(buildup["short_buildup"], "Top Short Buildup (fresh selling)")
        + "<p><i>Not participant-specific - this combines all participant types, since NSE does not publish per-stock OI by participant type.</i></p>"
    )


def nse_oi_spurt(top_n=3):
    """NSE's own 'OI Spurt' list - live, official, ranked by OI change vs
    each stock's recent AVERAGE OI (avgInOI%), not vs yesterday's absolute
    contract count. This is a genuinely different and better signal than the
    bhavcopy-derived buildup tables above: on 2026-10-13, HCLTECH (the prior
    day's actual biggest mover) ranked #10 here on avgInOI%, while the
    bhavcopy 'conviction' metric (price% x OI%) ranked it #25 - missed it.
    Needs a homepage visit first to pick up NSE's session cookies; the
    homepage request itself commonly returns 403 but still sets usable
    cookies, confirmed working 2026-10-13. Returns None on any failure -
    this is supplementary, a broken NSE endpoint should not break the email."""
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
        return sorted(data, key=lambda x: x.get("avgInOI", 0), reverse=True)[:top_n]
    except Exception as e:
        log(f"OI spurt fetch failed: {e}")
        return None


def oi_spurt_html(spurts):
    if not spurts:
        return ""
    rows = "".join(
        f"<tr><td>{d['symbol']}</td><td>{d['latestOI']:,}</td><td>{d['prevOI']:,}</td>"
        f"<td>{d['changeInOI']:+,}</td><td>{d['avgInOI']:+.1f}%</td><td>{d['volume']:,}</td></tr>"
        for d in spurts
    )
    return (
        "<p><b>NSE OI Spurt (live, vs each stock's recent average OI - NSE's own "
        "'unusual activity' ranking, not derived from bhavcopy):</b></p>"
        '<table border="1" cellpadding="4" cellspacing="0" style="border-collapse:collapse;font-size:13px">'
        "<tr><th>Symbol</th><th>Latest OI</th><th>Prev OI</th><th>OI chg</th>"
        "<th>vs avg OI</th><th>Volume</th></tr>" + rows + "</table>"
        "<p><i>This is a live snapshot at send time, not a fixed EOD figure - the evening (20:00 IST) "
        "run captures it closer to the next session than the pre-market run does.</i></p>"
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
    """Reads NIFTY's own 5-minute candles out of the local market_data.db
    (filled by the Upstox feed already running on this box) and projects a
    high/low band for the next session: average daily range over the last
    RANGE_LOOKBACK_SESSIONS trading days, applied to the last close, skewed
    toward whichever side combined_label leans. This is a volatility-based
    range, not a price forecast. No broker login needed - returns None if
    the local DB isn't available rather than guessing.
    2026-10-08: switched off Kite historical_data() for this, since Kite's
    headless login reliably fails on GCP (can't locate the TOTP field) even
    though it works locally and on AWS - not worth depending on for an
    unattended early-morning run."""
    if not os.path.exists(MARKET_DB):
        log(f"NIFTY range projection skipped - no local market_data.db at {MARKET_DB}")
        return None
    try:
        conn = sqlite3.connect(MARKET_DB)
        df = pd.read_sql(
            "SELECT ts, open, high, low, close FROM native_candles_5m WHERE underlying='NIFTY' ORDER BY ts",
            conn, parse_dates=["ts"])
        conn.close()
    except Exception as e:
        log(f"NIFTY range projection skipped - local DB read failed: {e}")
        return None
    if df.empty:
        return None
    df["ts"] = df["ts"].dt.tz_localize(None)
    df["day"] = df["ts"].dt.date
    daily = df.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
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
        return "<p><i>NIFTY range projection unavailable today (could not fetch Kite data).</i></p>"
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
    # top_n=3 (not the function's default 10): keeps the email to the 3
    # highest-conviction names per side - honest caveat, nothing in this data
    # singles out an outsized mover ahead of time (2026-10-12's actual top
    # mover, HCLTECH, ranked LAST by OI change among that day's 10 picks,
    # not first) - this is "most OI conviction", not "most likely to spike".
    buildup = stock_futures_buildup(dt0, top_n=3)
    prev_buildup = stock_futures_buildup(dt1, top_n=3)
    perf = buildup_performance(prev_buildup, dt1, dt0)
    spurts = nse_oi_spurt(top_n=3)
    log(f"stock buildup for {dt0}: {buildup['counts'] if buildup else 'unavailable'}")
    log(f"OI spurt: {[d['symbol'] for d in spurts] if spurts else 'unavailable'}")
    body = (
        f"<p>F&O Participant-wise Open Interest dashboard, built from NSE's data as on {dt0.isoformat()}, "
        f"compared with {dt1.isoformat()} and {dt2.isoformat()}.</p>"
        + market_view_html(dt0, dt1, today, d1)
        + range_projection_html(proj, combined)
        + stock_buildup_html(buildup, dt0)
        + performance_table_html(perf, dt1, dt0)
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
