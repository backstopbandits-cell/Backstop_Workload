import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
import statsmodels.formula.api as smf
G = str(BUILD)
sch = pd.read_csv(RAW / "schedule_2021_2026.csv")
sch = sch[sch.status.isin(["Final","Completed Early"])].drop_duplicates("game_pk")
gm = pd.concat([pd.read_csv(f"{WORK}/games_{y}.csv") for y in range(2021, 2027)])
sch = sch.merge(gm[["game_pk","home_team","away_team"]], on="game_pk")
print("schedule matched to statcast games:", len(sch), "of", len(gm))
sch["t"] = pd.to_datetime(sch.game_datetime_utc, utc=True)
sch["utc_off"] = sch.apply(lambda r: r.t.tz_convert(r.tz).utcoffset().total_seconds()/3600, axis=1)
long = pd.concat([sch.assign(team=sch.home_team), sch.assign(team=sch.away_team)])
long = long.sort_values(["team","t"])
R = 6371
def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, [a1, o1, a2, o2])
    return 2*R*np.arcsin(np.sqrt(np.sin((a2-a1)/2)**2 + np.cos(a1)*np.cos(a2)*np.sin((o2-o1)/2)**2))
p = long.groupby(["team","season"]).shift(1)
long["travel_km"] = hav(p.lat, p.lon, long.lat, long.lon).fillna(0)
long["tz_shift"] = (long.utc_off - p.utc_off).abs().fillna(0)
long["hours_since_prev"] = (long.t - p.t).dt.total_seconds()/3600
long["date"] = pd.to_datetime(long.official_date)
long["day_after_night"] = ((long.day_night == "day") & (p.day_night == "night") & ((long.date - pd.to_datetime(p.official_date)).dt.days == 1)).astype(int)
long["short_turn"] = (long.hours_since_prev < 16).astype(int)    # e.g. 7pm -> 1pm next day = 18h; <16h = very short
long[["game_pk","team","season","date","travel_km","tz_shift","hours_since_prev","day_after_night","short_turn","day_night"]].to_csv(f"{WORK}/team_schedule.csv", index=False)
print(long.groupby("season")[["travel_km","day_after_night"]].agg({"travel_km":"sum","day_after_night":"sum"}).div(30).round(0))
# team daily calendar -> EWMA travel (prior days)
td = long.groupby(["team","season","date"])[["travel_km","tz_shift"]].sum().reset_index()
cal = []
for (tm, s), g in td.groupby(["team","season"]):
    g = g.set_index("date").reindex(pd.date_range(g.date.min(), g.date.max())).fillna({"travel_km":0,"tz_shift":0})
    g["team"], g["season"] = tm, s
    g["travel_ew"] = g.travel_km.shift(1).fillna(0).ewm(alpha=2/8, adjust=False).mean()
    g["tz_ew"] = g.tz_shift.shift(1).fillna(0).ewm(alpha=2/8, adjust=False).mean()
    cal.append(g.rename_axis("date").reset_index())
cal = pd.concat(cal)
# attach to catcher games (first game of day)
log = pd.concat([pd.read_csv(f"{G}/gamelog_{y}.csv") for y in range(2021, 2027)])
log["date"] = pd.to_datetime(log.game_date)
first = log.merge(long[["game_pk","team","t"]], left_on=["game_pk","fld_team"], right_on=["game_pk","team"]).sort_values("t").drop_duplicates(["catcher","date"])
first = first.merge(long[["game_pk","team","travel_km","tz_shift","day_after_night","short_turn","hours_since_prev"]], on=["game_pk","team"])
first = first.merge(cal[["team","date","travel_ew","tz_ew"]], on=["team","date"])
a = pd.read_parquet(f"{WORK}/analysis.parquet")
a = a.merge(first[["catcher","date","travel_km","tz_shift","day_after_night","short_turn","travel_ew","tz_ew"]], on=["catcher","date"], how="left")
print("analysis rows with schedule:", a.travel_km.notna().sum(), "of", len(a))
a.to_parquet(f"{WORK}/analysis_sched.parquet")
a = a.dropna(subset=["travel_km"])
def dm(x):
    m = (x*a.takes).groupby(a.grp).transform("sum")/a.takes.groupby(a.grp).transform("sum"); return x - m
a["dos"] = dm(a.day_of_season.astype(float)); a["li"] = dm(a.li_load_ew); a["li"] /= a.li.std()
for v in ["day_after_night","short_turn","travel_km","tz_shift","travel_ew","tz_ew"]:
    a["x"] = dm(a[v].astype(float)); a["xz"] = a.x / a.x.std()
    r = smf.wls("y_w ~ xz + li + dos", data=a, weights=a.takes).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(a.grp)[0]})
    print(f"framing ~ {v:16s} {r.params.xz:+.3f} per SD (t {r.tvalues.xz:+.1f})   [li load still {r.params.li:+.3f}, t {r.tvalues.li:+.1f}]")
r = smf.wls("y_w ~ day_after_night + li + dos", data=a.assign(day_after_night=dm(a.day_after_night.astype(float))), weights=a.takes).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(a.grp)[0]})
print("day-after-night raw effect (extra strikes/100 takes):", round(r.params.day_after_night, 3), "t", round(r.tvalues.day_after_night, 1), "| share of games:", round(a.day_after_night.mean(), 3))
