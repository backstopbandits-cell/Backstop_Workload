import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np, statsmodels.formula.api as smf, warnings; warnings.filterwarnings("ignore")
G = str(BUILD)
w = pd.read_parquet(f"{WORK}/windows.parquet")
log = pd.concat([pd.read_csv(f"{G}/gamelog_{y}.csv") for y in range(2021, 2027)])
log["date"] = pd.to_datetime(log.game_date)
log["bs_x_sw"] = log.bat_speed * log.own_swings; log["xw_x_pa"] = log.xwobacon * log.pa
g = log.groupby(["catcher","date"]).agg(bc=("block_chances","sum"), wppb=("wp","sum"), pb=("pb","sum"),
      sb=("sb","sum"), cs=("cs","sum"), pa=("pa","sum"), sw=("own_swings","sum"), bs=("bs_x_sw","sum"),
      xw=("xw_x_pa","sum"), started=("started","max")).reset_index()
g["wppb"] = g.wppb + g.pb
d = w.drop(columns=["pa","own_swings"]).merge(g, on=["catcher","date"])
d = d[(d.day_of_season >= 21) & (d.started.astype(bool))].copy()
d["grp"] = d.catcher.astype(str) + "_" + d.season.astype(str)
tests = {"WP+PB per block chance (higher=worse)": ("wppb/bc", "bc", d.bc >= 3),
         "Caught-stealing rate": ("cs/(sb+cs)", "sb+cs", (d.sb + d.cs) >= 1),
         "Bat speed (2024+)": ("bs/sw", "sw", (d.sw >= 2) & (d.season >= 2024) & d.bs.gt(0)),
         "xwOBAcon": ("xw/pa", "pa", d.pa >= 3)}
for name, (yexpr, wexpr, mask) in tests.items():
    s = d[mask].copy(); s["yy"] = s.eval(yexpr); s["ww"] = s.eval(wexpr); s = s[np.isfinite(s.yy)]
    def dm(x):
        m = (x*s.ww).groupby(s.grp).transform("sum")/s.ww.groupby(s.grp).transform("sum"); return x - m
    s["yw"] = dm(s.yy); s["dos"] = dm(s.day_of_season.astype(float))
    res = []
    for v in ["li_load_ew", "pitches_ew", "consec_caught"]:
        s["xz"] = dm(s[v]); s["xz"] /= s.xz.std()
        r = smf.wls("yw ~ xz + dos", data=s, weights=s.ww).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.grp)[0]})
        res.append(f"{v}: {r.params.xz:+.4f} (t {r.tvalues.xz:+.1f})")
    print(f"{name} | n={len(s)} mean={np.average(s.yy, weights=s.ww):.3f}\n   " + " | ".join(res))
