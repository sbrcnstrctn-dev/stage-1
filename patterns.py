"""Qullamaggie flag / pennant / wedge scanner (NSE, daily). Run after scan.py."""
import json, time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import yfinance as yf
from scan import symbols, PAGE, MIN_TURNOVER

MIN_POLE = 0.30    # prior move before the pattern
MAX_DEPTH = 0.25   # deepest pullback allowed
MIN_ADR = 3.5      # average daily range %
MIN_RS = 80        # RS rating 1-99

def strength(c):
    return sum(w * (c.iloc[-1] / c.iloc[-1 - n] - 1)
               for n, w in ((63, .4), (126, .2), (189, .2), (251, .2)))

def analyse(sym, d, rating):
    c, h, l, v = d.Close, d.High, d.Low, d.Volume
    if rating < MIN_RS or (c * v).tail(50).mean() < MIN_TURNOVER:
        return None
    adr = ((h / l - 1).tail(20).mean()) * 100
    e10, e20, e50 = (c.ewm(span=n, adjust=False).mean() for n in (10, 20, 50))
    price = c.iloc[-1]
    if adr < MIN_ADR or price < e50.iloc[-1]:
        return None
    top = len(d) - 41 + int(np.argmax(h.iloc[-41:-1].values))   # pole top
    n = len(d) - 1 - top                                        # pattern days, excluding today
    if n < 5:
        return None
    pole = h.iloc[top] / l.iloc[top - 60:top + 1].min() - 1
    depth = 1 - l.iloc[top:-1].min() / h.iloc[top]
    if pole < MIN_POLE or depth > MAX_DEPTH:
        return None

    x = np.arange(n)
    hi, lo = h.iloc[top + 1:-1], l.iloc[top + 1:-1]
    x = x[:len(hi)]
    if len(x) < 4:
        return None
    hs, hb = np.polyfit(x, hi.values, 1)
    ls, lb = np.polyfit(x, lo.values, 1)
    hb += max(0, (hi.values - (hs * x + hb)).max())   # line above all highs
    lb += min(0, (lo.values - (ls * x + lb)).min())   # line below all lows
    ref = h.iloc[top]
    hp, lp = hs / ref * 100, ls / ref * 100           # slope, % per day
    narrow = ((hs * x[-1] + hb) - (ls * x[-1] + lb)) / max(hb - lb, 1e-9)
    if hp > 0.05:
        return None
    if narrow < 0.7 and lp > 0.05:
        kind_p = "Pennant"
    elif narrow < 0.7 and hp < -0.05:
        kind_p = "Wedge"
    elif narrow <= 1.2:
        kind_p = "Flag"
    else:
        return None

    k = len(x)                                        # today's position
    pivot, prev_line = hs * k + hb, hs * (k - 1) + hb
    vol_x = v.iloc[-1] / v.iloc[-21:-1].mean()
    if price > pivot and c.iloc[-2] <= prev_line and vol_x >= 1.5:
        kind = "Breakout"
    elif pivot * 0.95 <= price <= pivot:
        kind = "Watchlist"
    else:
        return None

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    score = sum([
        rating >= 90,
        e10.iloc[-1] > e20.iloc[-1] > e50.iloc[-1],
        tr.iloc[-6:-1].mean() < 0.8 * tr.iloc[-21:-1].mean(),      # ATR squeeze
        v.iloc[-6:-1].mean() < 0.7 * v.iloc[-51:-1].mean(),        # volume dry-up
        price / c.iloc[-64] - 1 >= 0.30,                           # 3 month move
        kind == "Breakout",
    ])
    tail = d.tail(150)
    bars = [[str(i.date()), round(r.Open, 2), round(r.High, 2), round(r.Low, 2),
             round(r.Close, 2), int(r.Volume), round(e20[i], 2)] for i, r in tail.iterrows()]
    days = d.index[top + 1:]
    keep = np.linspace(0, k, k + 1)
    lines = [[{"time": str(t.date()), "value": round(float(s * i + b), 2)}
              for t, i in zip(days, keep)] for s, b in ((hs, hb), (ls, lb))]
    return dict(sym=sym, kind=kind, pattern=f"{kind_p}, {n} days", price=round(float(price), 2),
                level=round(float(pivot), 2), dist=round(float(price / pivot - 1) * 100, 1),
                vol=round(float(vol_x), 1), rs=int(rating), stop=round(float(l.iloc[-1]), 2),
                score=int(score), bars=bars, lines=lines)

def page(payload):
    html = PAGE
    for old, new in (
        ("<title>Stage 1 breakouts</title>", "<title>Qullamaggie patterns</title>"),
        ("<h1>Stage 1 breakouts</h1>",
         '<h1>Qullamaggie patterns</h1><a href="index.html">Stage 1 scan</a>'),
        ("title:'Resistance'", "title:'Pivot'"),
        ("₹${s.price}</h2>", "₹${s.price} · ${s.pattern}</h2>"),
        ("ch.timeScale().fitContent();",
         "s.lines.forEach(p=>ch.addLineSeries({color:css('--acc'),lineWidth:2,"
         "priceLineVisible:false,lastValueVisible:false}).setData(p));ch.timeScale().fitContent();"),
    ):
        assert old in html, old
        html = html.replace(old, new)
    return html.replace("__DATA__", json.dumps(payload))

def main():
    syms, data_by_sym = symbols(), {}
    for n in range(0, len(syms), 75):
        batch = syms[n:n + 75]
        data = yf.download([s + ".NS" for s in batch], period="2y", auto_adjust=True,
                           group_by="ticker", progress=False, threads=True)
        for s in batch:
            try:
                d = data[s + ".NS"].dropna()
                if len(d) >= 260:
                    data_by_sym[s] = d
            except KeyError:
                pass
        time.sleep(2)
    if len(data_by_sym) < len(syms) * 0.6:
        raise SystemExit("Too few stocks downloaded; stopping")
    ratings = (pd.Series({s: strength(d.Close) for s, d in data_by_sym.items()})
               .rank(pct=True) * 98 + 1).round()
    stocks = []
    for s, d in data_by_sym.items():
        try:
            r = analyse(s, d, ratings[s])
            if r:
                stocks.append(r)
        except Exception as e:
            print(s, e)
    nd = yf.download("^NSEI", period="1y", auto_adjust=True, progress=False,
                     multi_level_index=False).dropna()
    fast, slow = (nd.Close.ewm(span=k, adjust=False).mean().iloc[-1] for k in (10, 20))
    ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    stocks.sort(key=lambda x: (-x["score"], -x["rs"]))
    payload = dict(date=str(nd.index[-1].date()), run=ist.strftime("%d %b %Y %H:%M IST"),
                   market="a short-term uptrend" if fast > slow else "a short-term downtrend (be careful)",
                   stocks=stocks)
    with open("site/patterns.html", "w", encoding="utf-8") as f:
        f.write(page(payload))
    print(f"{len(data_by_sym)} stocks scanned, {len(stocks)} matched")

if __name__ == "__main__":
    main()
