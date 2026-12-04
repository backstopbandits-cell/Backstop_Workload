"""Daily load series per catcher-season + acute/chronic windows (all PRIOR to the day)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np, glob
G = str(BUILD); D = str(WORK)
logs, fr, nb = [], [], []
for y in range(2021, 2027):
    l = pd.read_csv(f"{G}/gamelog_{y}.csv"); l["season"] = y; logs.append(l)
    f = pd.read_csv(f"{G}/framing_game_{y}.csv"); fr.append(f)
    b = pd.read_csv(f"{D}/nocatch_bat_{y}.csv"); b["season"] = y; nb.append(b)
log = pd.concat(logs); fr = pd.concat(fr); nb = pd.concat(nb)
log["started"] = log.started.astype(bool)
log["throws"] = log.steal_attempts + log.pickoff
log = log.merge(fr[["game_pk","catcher","xs_adj","runs_adj","exp_strikes"]], on=["game_pk","catcher"], how="left")
# real catchers: 20+ catching games in a season
n = log.groupby(["catcher","season"]).size(); keep = n[n >= 20].index
log = log.set_index(["catcher","season"]).loc[lambda x: x.index.isin(keep)].reset_index()
nb = nb.set_index(["catcher","season"]).loc[lambda x: x.index.isin(keep)].reset_index()
nb["dh_day"] = 1
log["catch_day"] = 1
comp_c = ["pitches","difficulty_load","impact_load","li_load","block_chances","blocks","foul_tips","opp_swings",
          "throws","running_events","pitchers_handled","innings","pa","own_swings","catch_day"]
day = pd.concat([log[["catcher","season","game_date"]+comp_c+["started"]],
                 nb[["catcher","season","game_date","pa","own_swings","dh_day"]]]).fillna(0)
day["game_date"] = pd.to_datetime(day.game_date)
day = day.groupby(["catcher","season","game_date"]).sum(numeric_only=True).reset_index()   # doubleheaders summed
day["games"] = 1  # any appearance
comps = comp_c + ["dh_day", "started"]
day["doubleheader"] = (day.catch_day >= 2).astype(int)
# full calendar from season's first to last MLB game
rows = []
for (c, s), g in day.groupby(["catcher","season"]):
    allg = pd.to_datetime(pd.read_csv(f"{D}/games_{s}.csv", usecols=["game_date"]).game_date)
    idx = pd.date_range(allg.min(), allg.max())
    g = g.set_index("game_date").reindex(idx).fillna({k: 0 for k in g.columns})
    g["catcher"], g["season"] = c, s
    rows.append(g.rename_axis("date").reset_index())
cal = pd.concat(rows)
cal.to_parquet(f"{D}/daily.parquet")
print(cal.shape, cal.groupby("season").catcher.nunique().to_dict())
