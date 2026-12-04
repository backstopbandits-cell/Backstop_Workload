"""Recovery-aware strain score: carried strain x0.6 after a catching day, x0.5 after a non-catching day."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np, json, statsmodels.formula.api as smf, warnings; warnings.filterwarnings("ignore")
DP, DR = 0.6, 0.5
cal = pd.read_parquet(f"{WORK}/daily.parquet").sort_values(["catcher","season","date"])
out = []
for k, g in cal.groupby(["catcher","season"]):
    L = g.li_load.values; c = g.catch_day.values > 0; pre = np.zeros(len(g)); post = np.zeros(len(g)); x = 0.0
    for i in range(len(g)):
        pre[i] = x; x = x * (DP if c[i] else DR) + L[i]; post[i] = x
    gg = g[["catcher","season","date","li_load","pitches","catch_day","dh_day"]].copy()
    gg["strain_in"], gg["strain_out"] = pre, post
    gg["season_load"] = np.cumsum(L)
    out.append(gg)
s = pd.concat(out)
cd = s.groupby(["catcher","season"]).catch_day.transform("sum")
ref = s.loc[(cd >= 110) & (s.catch_day > 0), "strain_in"].mean()
s["idx_in"] = 100 * s.strain_in / ref; s["idx_out"] = 100 * s.strain_out / ref
print("ref strain entering a start (everyday starters):", round(ref, 1))
a = pd.read_parquet(f"{WORK}/analysis_sched.parquet").merge(s[["catcher","date","idx_in"]], on=["catcher","date"])
print(a.idx_in.describe(percentiles=[.25,.5,.75,.9,.95]).round(0))
def dm(x, d):
    m=(x*d.takes).groupby(d.grp).transform("sum")/d.takes.groupby(d.grp).transform("sum"); return x-m
a["yw"] = dm(a.y, a)
bins = [-1, 50, 100, 130, 160, 999]; lab = ["<50","50-100","100-130","130-160","160+"]
a["band"] = pd.cut(a.idx_in, bins, labels=lab)
for nm, d in [("train 21-24", a[a.season<=2024]), ("holdout 25-26", a[a.season>=2025])]:
    t = d.groupby("band").apply(lambda g: pd.Series({"es100": np.average(g.yw, weights=g.takes), "n": len(g), "share": len(g)/len(d)}))
    print(nm); print(t.round(3))
a["i10"] = dm(a.idx_in, a)/10; a["dos"] = dm(a.day_of_season.astype(float), a)
r = smf.wls("yw ~ i10 + dos", data=a, weights=a.takes).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(a.grp)[0]})
print("per +10 index:", round(r.params.i10, 4), "t", round(r.tvalues.i10, 1))
s.to_parquet(f"{WORK}/strain_daily.parquet")
json.dump({"decay_play": DP, "decay_rest": DR, "ref": ref, "es100_per10": r.params.i10}, open(REPORTS / "score_params.json", "w"))
