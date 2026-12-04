import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np, statsmodels.formula.api as smf, warnings; warnings.filterwarnings("ignore")
G = str(BUILD)
s = pd.read_parquet(f"{WORK}/strain_daily_ac.parquet")
log = pd.concat([pd.read_csv(f"{G}/gamelog_{y}.csv") for y in range(2024, 2027)]); log["date"] = pd.to_datetime(log.game_date)
b = log[log.started.astype(bool) & (log.own_swings >= 2) & log.bat_speed.notna()].groupby(["catcher","date"]).agg(bs=("bat_speed","mean"), sw=("own_swings","sum")).reset_index()
b = b.merge(s[["catcher","date","season","idx_in","chronic28","acwr","season_cum","date"]].loc[:, lambda x: ~x.columns.duplicated()], on=["catcher","date"])
b = b.dropna(subset=["chronic28","acwr"]); b["grp"] = b.catcher.astype(str) + b.season.astype(str)
b["doy"] = b.date.dt.dayofyear.astype(float)
def dm(x): return x - (x*b.sw).groupby(b.grp).transform("sum")/b.sw.groupby(b.grp).transform("sum")
b["yw"] = dm(b.bs); b["dos"] = dm(b.doy)
for t in ["idx_in","chronic28","acwr","season_cum"]: b[t+"_z"] = dm(b[t]); b[t+"_z"] /= b[t+"_z"].std()
for f in ["idx_in_z + chronic28_z", "idx_in_z + acwr_z", "idx_in_z + season_cum_z"]:
    r = smf.wls(f"yw ~ {f} + dos", data=b, weights=b.sw).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(b.grp)[0]})
    print(f, "|", " ".join(f"{k} {r.params[k]:+.3f}(t {r.tvalues[k]:+.1f})" for k in f.split(" + ")))
# late-season decline: per catcher-season, Sept bat speed & framing vs Apr-Jun, against first-half chronic load (between catchers)
a = pd.read_parquet(f"{WORK}/analysis_ac.parquet")
a["m"] = a.date.dt.month
rows = []
for k, g in a.groupby("grp"):
    e, l = g[g.m <= 6], g[g.m >= 8]
    if e.takes.sum() < 1500 or l.takes.sum() < 1000: continue
    rows.append({"grp": k, "season": g.season.iloc[0], "drop": np.average(l.y, weights=l.takes) - np.average(e.y, weights=e.takes),
                 "load_to_aug": s[(s.catcher == g.catcher.iloc[0]) & (s.season == g.season.iloc[0]) & (s.date.dt.month <= 7)].li_load.sum()})
L = pd.DataFrame(rows); L["load_z"] = (L.load_to_aug - L.load_to_aug.mean()) / L.load_to_aug.std()
r = smf.ols("drop ~ load_z + C(season)", data=L).fit(cov_type="HC1")
print("late-season framing change (Aug-Sep minus Apr-Jun, ES/100) per SD of Mar-Jul load:", round(r.params.load_z, 3), "t", round(r.tvalues.load_z, 1), "n", len(L), "| avg change", round(L["drop"].mean(), 3))
