"""Export the coach report data: one row per catcher per calendar day, 2021-2026."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np, json, os
G = str(BUILD)
s = pd.read_parquet(f"{WORK}/strain_daily.parquet")
log = pd.concat([pd.read_csv(f"{G}/gamelog_{y}.csv") for y in range(2021, 2027)]); log["date"] = pd.to_datetime(log.game_date)
fr = pd.concat([pd.read_csv(f"{G}/framing_game_{y}.csv") for y in range(2021, 2027)]); fr["date"] = pd.to_datetime(fr.game_date)
fr = fr.groupby(["catcher","date"])[["strikes","exp_strikes","takes"]].sum().reset_index()
nb = pd.concat([pd.read_csv(f"{WORK}/nocatch_bat_{y}.csv") for y in range(2021, 2027)]); nb["date"] = pd.to_datetime(nb.game_date)
team = pd.concat([log[["catcher","date","fld_team"]].rename(columns={"fld_team":"team"}), nb[["catcher","date","team"]]]).drop_duplicates(["catcher","date"])
st = log.groupby(["catcher","date"]).started.max().astype(int).rename("start").reset_index()
s = s.merge(team, on=["catcher","date"], how="left").merge(st, on=["catcher","date"], how="left").merge(fr, on=["catcher","date"], how="left")
s = s.sort_values(["catcher","season","date"])
s["team"] = s.groupby(["catcher","season"]).team.transform(lambda x: x.ffill().bfill())
fg = pd.read_csv(FG_CATCHERS).drop_duplicates("xMLBAMID").set_index("xMLBAMID").PlayerName
s["name"] = s.catcher.map(fg)
def zone(v): return np.select([v < 50, v < 130, v < 160], ["Fresh", "Normal", "Elevated"], "High")
s["zone_in"] = zone(s.idx_in); s["zone_out"] = zone(s.idx_out)
out = pd.DataFrame({"season": s.season, "date": s.date.dt.strftime("%Y-%m-%d"), "catcher_id": s.catcher.astype(str),
    "catcher": s.name, "team": s.team, "caught": s.catch_day.clip(upper=1).astype(int), "started": s.start.fillna(0).astype(int),
    "dh_day": s.dh_day.astype(int), "pitches": s.pitches.astype(int), "strain_points": s.li_load.round(0).astype(int),
    "strain_in": s.idx_in.round(0).astype(int), "strain_out": s.idx_out.round(0).astype(int), "zone_in": s.zone_in,
    "zone_out": s.zone_out, "takes": s.takes.fillna(0).astype(int), "strikes": s.strikes.fillna(0).astype(int),
    "exp_strikes": s.exp_strikes.round(2).fillna(0)})
out = out[out.season == 2026]
print(out.shape, out.isna().sum().sum())
code = open(__file__).read() + "\n\n# ---- score.py ----\n" + open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "score.py")).read()
meta = [{"label": "export_report.py + score.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Inputs", "value": "Statcast 2021-2026 (pybaseball), MLB play-by-play, FanGraphs names; derived game logs from Backstop_Workload/strain"},
        {"label": "Strain points", "value": "Leverage-weighted pitches caught that day (one average-leverage pitch = 1 point)"},
        {"label": "Recovery", "value": "Carried strain x0.6 after a catching day, x0.5 after a day not catching"},
        {"label": "Strain index", "value": "Carried strain / 178.7 (average for everyday starters entering a start) x 100"}]
json.dump({"rows": out.to_dict("records"), "meta": meta}, open(f"{WORK}/strain_daily_report.json", "w"), separators=(",", ":"))
print(round(os.path.getsize(f"{WORK}/strain_daily_report.json")/1e6, 1), "MB")
