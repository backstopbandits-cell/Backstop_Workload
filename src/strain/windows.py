import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np
D = str(WORK)
cal = pd.read_parquet(f"{D}/daily.parquet").sort_values(["catcher","season","date"])
comps = ["pitches","difficulty_load","impact_load","li_load","block_chances","blocks","foul_tips","opp_swings",
         "throws","running_events","pitchers_handled","innings","pa","own_swings","catch_day","dh_day","doubleheader"]
w9 = np.arange(1, 10, dtype=float); w9 /= w9.sum()   # oldest..newest, recent weighted more
def win(x):
    p = x.shift(1).fillna(0)          # PRIOR days only
    a9 = p.rolling(9, min_periods=1).apply(lambda v: np.dot(v, w9[-len(v):]) / w9[-len(v):].sum(), raw=True)
    a7 = p.rolling(7, min_periods=1).mean()
    ew = p.ewm(alpha=2/8, adjust=False).mean()
    c28 = p.rolling(28, min_periods=1).mean()
    cu = p.shift(7).rolling(28, min_periods=1).mean()
    return a9, a7, ew, c28, cu
out = []
for k, g in cal.groupby(["catcher","season"]):
    g = g.copy()
    g["day_of_season"] = np.arange(len(g))
    for c in comps:
        a9, a7, ew, c28, cu = win(g[c])
        g[f"{c}_a9"], g[f"{c}_a7"], g[f"{c}_ew"], g[f"{c}_c28"], g[f"{c}_cu"] = a9, a7, ew, c28, cu
    # streaks
    cd = (g.catch_day > 0).astype(int).shift(1).fillna(0)
    g["consec_caught"] = cd.groupby((cd == 0).cumsum()).cumsum()
    od = (g.catch_day == 0).astype(int).shift(1).fillna(0)
    g["days_since_rest"] = g.consec_caught
    out.append(g)
w = pd.concat(out); w.to_parquet(f"{D}/windows.parquet"); print(w.shape)
