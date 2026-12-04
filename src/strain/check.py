import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np, statsmodels.formula.api as smf
d = pd.read_parquet(f"{WORK}/analysis.parquet")
def dm(s):
    m = (s*d.takes).groupby(d.grp).transform("sum")/d.takes.groupby(d.grp).transform("sum"); return s-m
d["dos"] = dm(d.day_of_season.astype(float))
for v in ["pitches_ew","li_load_ew","innings_ew","pitchers_handled_ew","catch_day_ew","consec_caught"]:
    d["x"] = dm(d[v]); d["xz"] = d.x / d.x.std()
    out = []
    for name, sub in [("train 21-24", d[d.season<=2024]), ("test 25-26", d[d.season>=2025]), ("all", d)]:
        r = smf.wls("y_w ~ xz + dos", data=sub, weights=sub.takes).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.grp)[0]})
        out.append(f"{name}: {r.params.xz:+.3f} (t {r.tvalues.xz:+.1f})")
    print(f"{v:22s}", " | ".join(out))
# effect size: quintiles of pitches_ew within catcher-season
d["q"] = d.groupby("grp").pitches_ew.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
t = d.groupby("q").apply(lambda g: pd.Series({"es_per100": np.average(g.y_w, weights=g.takes), "pitches_per_day": g.pitches_ew.mean(), "n": len(g)}))
print(t.round(3))
# ACWR bands on pitches (a9/c28), skip first 28 days
s = d[d.day_of_season >= 28].copy(); s["acwr"] = s.pitches_a9 / s.pitches_c28
s["band"] = pd.cut(s.acwr, [0, .8, 1.3, 1.5, 9], labels=["<0.8","0.8-1.3","1.3-1.5",">1.5"])
print(s.groupby("band").apply(lambda g: pd.Series({"es_per100": np.average(g.y_w, weights=g.takes), "n": len(g)})).round(3))
