"""Zone evidence: framing (extra strikes per 100 takes vs the catcher's own season normal) and bat speed by strain zone entering the game."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np, json
G = str(BUILD)
s = pd.read_parquet(f"{WORK}/strain_daily.parquet")
a = pd.read_parquet(f"{WORK}/analysis_sched.parquet").merge(s[["catcher","date","idx_in"]], on=["catcher","date"])
Z = ["Fresh","Normal","Elevated","High"]; cut = lambda v: pd.cut(v, [-1, 50, 130, 160, 999], labels=Z)
def dm(x, w, g): return x - (x*w).groupby(g).transform("sum") / w.groupby(g).transform("sum")
a["yw"] = dm(a.y, a.takes, a.grp); a["zone"] = cut(a.idx_in)
log = pd.concat([pd.read_csv(f"{G}/gamelog_{y}.csv") for y in range(2024, 2027)]); log["date"] = pd.to_datetime(log.game_date)
b = log[log.started.astype(bool) & (log.own_swings >= 2) & log.bat_speed.notna()].groupby(["catcher","date"]).agg(bs=("bat_speed","mean"), sw=("own_swings","sum")).reset_index()
b = b.merge(s[["catcher","date","season","idx_in"]], on=["catcher","date"]); b["grp"] = b.catcher.astype(str) + b.season.astype(str)
b["bw"] = dm(b.bs, b.sw, b.grp); b["zone"] = cut(b.idx_in)
rows = []
for z, lo, hi in zip(Z, [0, 50, 130, 160], [50, 130, 160, None]):
    tr, te, al, bb = a[(a.zone == z) & (a.season <= 2024)], a[(a.zone == z) & (a.season >= 2025)], a[a.zone == z], b[b.zone == z]
    rows.append({"zone": z, "index_from": lo, "index_to": hi, "share_of_games": round(len(al)/len(a), 3), "games": int(len(al)),
                 "framing_2021_24": round(float(np.average(tr.yw, weights=tr.takes)), 3),
                 "framing_2025_26": round(float(np.average(te.yw, weights=te.takes)), 3),
                 "bat_speed_mph_2024_26": round(float(np.average(bb.bw, weights=bb.sw)), 2)})
print(pd.DataFrame(rows))
meta = [{"label": "zones_evidence.py", "value": open(__file__).read(), "type": "code", "lang": "python"},
        {"label": "Framing", "value": "Extra strikes per 100 takes vs the catcher's own season normal (our FanGraphs-style framing model), starts with 30+ takes after the season's first 3 weeks"},
        {"label": "Bat speed", "value": "Average bat speed vs his own season normal, starts with 2+ swings, 2024-2026"}]
json.dump({"rows": rows, "meta": meta}, open(REPORTS / "zones_evidence.json", "w"))
