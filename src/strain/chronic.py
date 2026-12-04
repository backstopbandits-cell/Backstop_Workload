"""Chronic load + tests: does chronic add beyond acute?"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np, statsmodels.formula.api as smf, warnings; warnings.filterwarnings("ignore")
s = pd.read_parquet(f"{WORK}/strain_daily.parquet").sort_values(["catcher","season","date"])
g = s.groupby(["catcher","season"])
s["chronic28"] = g.li_load.transform(lambda x: x.shift(1).rolling(28, min_periods=14).mean())        # avg daily points, prior 28 days
s["chronic28_ew"] = g.li_load.transform(lambda x: x.shift(1).ewm(halflife=14).mean())
s["season_avg"] = g.li_load.transform(lambda x: x.shift(1).expanding().mean())
s["season_cum"] = g.li_load.transform(lambda x: x.shift(1).cumsum())
# acute expressed in the same units: carried strain ~ points; ratio vs chronic steady-state equivalent
# steady state of carried strain for daily load c with ~0.6 decay = c/(1-0.6) -> compare acute to that
s["acwr"] = (s.strain_in / (s.chronic28 / (1 - 0.6)).replace(0, np.nan)).clip(upper=4)
s.to_parquet(f"{WORK}/strain_daily_ac.parquet")
a = pd.read_parquet(f"{WORK}/analysis_sched.parquet").merge(s[["catcher","date","idx_in","chronic28","chronic28_ew","season_avg","season_cum","acwr"]], on=["catcher","date"])
a = a[a.day_of_season >= 28].dropna(subset=["chronic28"])
def dm(x, d): return x - (x*d.takes).groupby(d.grp).transform("sum")/d.takes.groupby(d.grp).transform("sum")
def run(d, terms):
    d = d.dropna(subset=terms).copy(); d = d[np.isfinite(d[terms]).all(axis=1)]; d["yw"] = dm(d.y, d); d["dos"] = dm(d.day_of_season.astype(float), d)
    for t in terms: d[t+"_z"] = dm(d[t], d); d[t+"_z"] /= d[t+"_z"].std()
    f = "yw ~ " + " + ".join(t+"_z" for t in terms) + " + dos"
    r = smf.wls(f, data=d, weights=d.takes).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.grp)[0]})
    return " | ".join(f"{t} {r.params[t+'_z']:+.3f} (t {r.tvalues[t+'_z']:+.1f})" for t in terms)
print("== same-game framing ==")
for nm, d in [("train", a[a.season<=2024]), ("holdout", a[a.season>=2025]), ("all", a)]:
    print(nm, "acute+chronic:", run(d, ["idx_in", "chronic28"]))
    print(nm, "acute+acwr:   ", run(d, ["idx_in", "acwr"]))
print("all season_cum:", run(a, ["idx_in", "season_cum"]))
# next-14-day framing: average over the catcher's games in next 14 days
a = a.sort_values(["catcher","date"])
fw = []
for k, gg in a.groupby("grp"):
    t = gg.date.values; y = gg.y.values; w = gg.takes.values; out = np.full(len(gg), np.nan); ww = np.zeros(len(gg))
    for i in range(len(gg)):
        m = (t > t[i]) & (t <= t[i] + np.timedelta64(14, "D"))
        if w[m].sum() >= 150: out[i] = np.average(y[m], weights=w[m]); ww[i] = w[m].sum()
    fw.append(pd.DataFrame({"idx": gg.index, "y14": out, "w14": ww}))
fw = pd.concat(fw).set_index("idx"); a = a.join(fw)
b = a.dropna(subset=["y14"]).copy(); b["y"] = b.y14; b["takes"] = b.w14
print("== framing over next 14 days ==")
for nm, d in [("train", b[b.season<=2024]), ("holdout", b[b.season>=2025]), ("all", b)]:
    print(nm, run(d, ["idx_in", "chronic28"]))
a.to_parquet(f"{WORK}/analysis_ac.parquet")
