"""Stan Weinstein Stage 1 -> Stage 2 weekly scanner (NSE). Builds site/index.html"""
import io, json, os, time
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import yfinance as yf

# ---- settings ----
BASE = 30            # base length (weeks) used for resistance
VOL_X = 2.0          # breakout volume vs previous 10-week average
MAX_EXT = 1.15       # skip if price is >15% above breakout level
MIN_TURNOVER = 5e7   # average daily turnover, Rs 5 crore
LISTS = [
    "https://nsearchives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv",
    "https://niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
]

def symbols():
    for url in LISTS:
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            r.raise_for_status()
            s = pd.read_csv(io.StringIO(r.text))["Symbol"].dropna().tolist()
            if len(s) > 400:
                return s
        except Exception as e:
            print("list failed:", url, e)
    raise SystemExit("Could not download the NSE stock list")

def weekly(d):
    return d.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()

def analyse(sym, d, nifty):
    d = d.dropna()
    if len(d) < 450:
        return None
    w = weekly(d)
    c, h, l, v = w.Close, w.High, w.Low, w.Volume.copy()
    if (c * v).tail(10).mean() / 5 < MIN_TURNOVER:
        return None
    # running week: project volume to 5 sessions
    last = d.index[-1]
    if last.weekday() < 4:
        v.iloc[-1] *= 5 / max(1, (d.index > w.index[-1] - timedelta(days=7)).sum())
    ma = c.rolling(30).mean()
    rp = c / nifty.reindex(w.index).ffill()
    rs = (rp / rp.rolling(52).mean() - 1) * 100     # Mansfield RS
    res = h.shift(1).rolling(BASE).max()
    price = c.iloc[-1]

    # first close above resistance in the last 3 weeks
    bo = next((i for i in (-3, -2, -1) if c.iloc[i] > res.iloc[i]), None)
    i = bo if bo is not None else -1
    level = res.iloc[i]
    base_low = l.iloc[i - BASE:i].min()
    prior_high = h.iloc[max(0, len(h) + i - 104):len(h) + i - BASE].max()
    slope = (ma.iloc[i] / ma.iloc[i - 10] - 1) * 100   # 30W MA change, 10 weeks
    vol_x = v.iloc[i] / v.iloc[i - 10:i].mean()

    stage1 = (
        (level - base_low) / level <= 0.40      # base not too deep
        and -5 <= slope <= 8                    # 30W MA flat or just turning up
        and prior_high >= level * 1.20          # came from a Stage 4 fall
    )
    if not stage1 or price < ma.iloc[-1]:
        return None
    rs_up = rs.iloc[-1] > rs.iloc[-5]
    if (bo is not None and vol_x >= VOL_X and level < price <= level * MAX_EXT
            and ma.iloc[-1] >= ma.iloc[-5] * 0.995 and (rs.iloc[-1] > 0 or rs_up)):
        kind = "Breakout"
    elif bo is None and price >= level * 0.93 and rs_up:
        kind = "Watchlist"
    else:
        return None

    score = sum([vol_x >= 3, rs.iloc[-1] > 0, rs_up, slope >= 0,
                 (level - base_low) / level <= 0.25, prior_high >= level * 1.5])
    t = w.tail(104)
    bars = [[str(x.date()), round(r.Open, 2), round(r.High, 2), round(r.Low, 2),
             round(r.Close, 2), int(r.Volume), None if pd.isna(ma[x]) else round(ma[x], 2)]
            for x, r in t.iterrows()]
    return dict(sym=sym, kind=kind, price=round(price, 2), level=round(level, 2),
                dist=round((price / level - 1) * 100, 1), vol=round(vol_x, 1),
                rs=round(rs.iloc[-1], 1), stop=round(min(ma.iloc[-1], l.tail(4).min()), 2),
                score=int(score), bars=bars)

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stage 1 breakouts</title>
<script src="https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;600;800&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light;--bg:#eaf0ee;--card:#fff;--ink:#14241f;--mute:#566a63;--line:#c5d3ce;--acc:#0f6b5c}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#0f1b18;--card:#162622;--ink:#e4eeea;--mute:#93a8a1;--line:#2b433c;--acc:#4cc2a8}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 Archivo,sans-serif}
main{max-width:1200px;margin:auto;padding:16px}h1{font-size:2rem;font-weight:800;margin:0}
p{margin:4px 0;color:var(--mute)}a{color:var(--acc)}
button,input{font:inherit;padding:6px 14px;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:6px}
button[aria-pressed=true]{background:var(--acc);color:var(--bg)}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,520px),1fr));gap:14px}
article{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;min-width:0}
h2{margin:0;font-size:1.15rem}.c{height:320px}
</style></head><body><main>
<h1>Stage 1 breakouts</h1><p id="info"></p>
<nav><button data-k="Breakout">Breakout</button><button data-k="Watchlist">Watchlist</button><input id="q" placeholder="Search symbol"></nav>
<div id="grid"></div></main>
<script>
const D=__DATA__,grid=document.getElementById('grid'),q=document.getElementById('q');
let kind='Breakout';
document.getElementById('info').textContent=`Data till ${D.date}. Updated ${D.run}. Nifty is in ${D.market}.`;
const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){io.unobserve(e.target);draw(e.target)}}),{rootMargin:'300px'});
function draw(el){
 const s=el.stock,css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
 const ch=LightweightCharts.createChart(el,{autoSize:true,layout:{background:{color:css('--card')},textColor:css('--mute')},grid:{vertLines:{visible:false},horzLines:{color:css('--line')}}});
 const k=ch.addCandlestickSeries();
 k.setData(s.bars.map(b=>({time:b[0],open:b[1],high:b[2],low:b[3],close:b[4]})));
 k.createPriceLine({price:s.level,color:css('--acc'),title:'Resistance'});
 ch.addLineSeries({color:'#d18a12',lineWidth:2,priceLineVisible:false}).setData(s.bars.filter(b=>b[6]).map(b=>({time:b[0],value:b[6]})));
 const v=ch.addHistogramSeries({priceScaleId:'v',color:'#7f968e88',priceFormat:{type:'volume'}});
 v.setData(s.bars.map(b=>({time:b[0],value:b[5]})));
 ch.priceScale('v').applyOptions({scaleMargins:{top:.8,bottom:0}});
 ch.timeScale().fitContent();
}
function show(){
 io.disconnect();grid.textContent='';
 document.querySelectorAll('button').forEach(b=>{b.ariaPressed=b.dataset.k===kind;b.textContent=`${b.dataset.k} (${D.stocks.filter(s=>s.kind===b.dataset.k).length})`});
 const list=D.stocks.filter(s=>s.kind===kind&&s.sym.includes(q.value.toUpperCase()));
 if(!list.length)grid.textContent='No stocks match today. Try the other tab.';
 list.forEach(s=>{const a=document.createElement('article');
  a.innerHTML=`<h2><a target="_blank" href="https://www.tradingview.com/chart/?symbol=NSE:${encodeURIComponent(s.sym.replace(/[&-]/g,'_'))}">${s.sym}</a> ₹${s.price}</h2>
  <p>Score ${s.score}/6, volume ${s.vol}x, RS ${s.rs}, ${s.dist}% from resistance, stop ref ₹${s.stop}</p><div class="c"></div>`;
  grid.append(a);const el=a.querySelector('.c');el.stock=s;io.observe(el)});
}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{kind=b.dataset.k;show()});
q.oninput=show;show();
</script></body></html>"""

def main():
    syms = symbols()
    nd = yf.download("^NSEI", period="5y", auto_adjust=True, progress=False,
                     multi_level_index=False).dropna()
    nifty = weekly(nd).Close
    stocks, got = [], 0
    for n in range(0, len(syms), 75):
        batch = syms[n:n + 75]
        data = yf.download([s + ".NS" for s in batch], period="5y", auto_adjust=True,
                           group_by="ticker", progress=False, threads=True)
        for s in batch:
            try:
                d = data[s + ".NS"].dropna()
                if d.empty:
                    continue
                got += 1
                r = analyse(s, d, nifty)
                if r:
                    stocks.append(r)
            except Exception as e:
                print(s, e)
        time.sleep(2)
    if got < len(syms) * 0.6:
        raise SystemExit(f"Only {got}/{len(syms)} downloaded; keeping the old page")
    ma = nifty.rolling(30).mean()
    above, rising = nifty.iloc[-1] > ma.iloc[-1], ma.iloc[-1] > ma.iloc[-5]
    market = ("Stage 2 (good for breakouts)" if above and rising else
              "Stage 4 (avoid new buys)" if not above and not rising else
              "a transition stage (be careful)")
    ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    stocks.sort(key=lambda x: (-x["score"], -x["vol"]))
    payload = dict(date=str(nd.index[-1].date()), run=ist.strftime("%d %b %Y %H:%M IST"),
                   market=market, stocks=stocks)
    os.makedirs("site", exist_ok=True)
    with open("site/index.html", "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", json.dumps(payload)))
    print(f"{got} stocks scanned, {len(stocks)} matched")

if __name__ == "__main__":
    main()
