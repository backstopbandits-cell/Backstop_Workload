import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np
from sklearn.linear_model import RidgeCV
G = str(BUILD); D = str(WORK)
w = pd.read_parquet(f"{D}/windows.parquet")
fr = pd.concat([pd.read_csv(f"{G}/framing_game_{y}.csv") for y in range(2021, 2027)])
fr["date"] = pd.to_datetime(fr.game_date)
fr = fr.groupby(["catcher","date"])[["takes","xs_adj","runs_adj"]].sum().reset_index()
d = w.merge(fr, on=["catcher","date"], how="inner")
d = d[(d.takes >= 30) & (d.day_of_season >= 21)].copy()
d["y"] = 100 * d.xs_adj / d.takes                     # extra strikes per 100 takes
d["grp"] = d.catcher.astype(str) + "_" + d.season.astype(str)
def dm(s):                                           # within catcher-season, take-weighted
    m = (s * d.takes).groupby(d.grp).transform("sum") / d.takes.groupby(d.grp).transform("sum")
    return s - m
d["y_w"] = dm(d.y)
print("games:", len(d), "| y sd (within):", round(np.sqrt(np.average(d.y_w**2, weights=d.takes)), 2))
def wcorr(a, b, wt):
    a = a - np.average(a, weights=wt); b = b - np.average(b, weights=wt)
    return np.average(a*b, weights=wt) / np.sqrt(np.average(a*a, weights=wt) * np.average(b*b, weights=wt))
comps = ["pitches","difficulty_load","impact_load","li_load","block_chances","blocks","foul_tips","opp_swings",
         "throws","running_events","pitchers_handled","innings","pa","own_swings","catch_day","dh_day","doubleheader"]
tr = d.season <= 2024; te = ~tr
rows = []
for c in comps:
    r = {"var": c}
    for s in ["a9","ew","c28"]:
        x = dm(d[f"{c}_{s}"])
        r[s] = wcorr(x[tr], d.y_w[tr], d.takes[tr])
    x = dm(d[f"{c}_a9"] / d[f"{c}_c28"].replace(0, np.nan)).fillna(0)
    r["acwr"] = wcorr(x[tr], d.y_w[tr], d.takes[tr])
    rows.append(r)
for c in ["consec_caught", "day_of_season"]:
    x = dm(d[c]); rows.append({"var": c, "a9": wcorr(x[tr], d.y_w[tr], d.takes[tr])})
t = pd.DataFrame(rows).set_index("var").round(3); print(t.to_string())
# composite fit: ridge on within-demeaned acute(a9) components, train 2021-24
X = pd.DataFrame({c: dm(d[f"{c}_a9"]) for c in comps})
Xs = (X - X[tr].mean()) / X[tr].std()
m = RidgeCV(alphas=np.logspace(0, 5, 30)).fit(Xs[tr], d.y_w[tr], sample_weight=d.takes[tr])
print("alpha", round(m.alpha_, 1)); print(pd.Series(m.coef_, comps).round(4).sort_values().to_string())
pred = m.predict(Xs)
base = dm(d["catch_day_a9"])
print("TEST 2025-26 corr with framing: composite", round(wcorr(pred[te], d.y_w[te], d.takes[te]), 4),
      "| games-caught baseline", round(wcorr(base[te], d.y_w[te], d.takes[te]), 4))
print("n bootstrap SE ~", round(1/np.sqrt(te.sum()), 4))
d.to_parquet(f"{D}/analysis.parquet")
