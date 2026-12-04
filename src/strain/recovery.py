import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np, statsmodels.formula.api as smf, warnings; warnings.filterwarnings("ignore")
cal = pd.read_parquet(f"{WORK}/daily.parquet").sort_values(["catcher","season","date"])
a = pd.read_parquet(f"{WORK}/analysis_sched.parquet")
ts = pd.read_csv(f"{WORK}/team_schedule.csv", parse_dates=["date"])
# --- recovery-aware loads: separate decay on catching days vs non-catching days
def build(dp, dr, flat7=False):
    out = []
    for k, g in cal.groupby(["catcher","season"]):
        L = g.li_load.values; c = g.catch_day.values > 0; s = np.zeros(len(g)); x = 0.0
        for i in range(len(g)):
            s[i] = x                                    # load carried INTO day i (prior days)
            x = x * (dp if c[i] else dr) + L[i]
        if flat7: s = pd.Series(L).shift(1).fillna(0).rolling(7, min_periods=1).sum().values
        out.append(pd.DataFrame({"catcher": g.catcher.values, "date": g.date.values, "v": s}))
    return pd.concat(out)
def dm(x, d):
    m = (x*d.takes).groupby(d.grp).transform("sum")/d.takes.groupby(d.grp).transform("sum"); return x - m
def fit(d, col):
    d = d.copy(); d["x"] = dm(d[col], d); d["x"] /= d.x.std(); d["dos"] = dm(d.day_of_season.astype(float), d)
    r = smf.wls("y_w ~ x + dos", data=d, weights=d.takes).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.grp)[0]})
    return r.params.x, r.tvalues.x
res = []
specs = [("flat 7-day sum", None, None, True)] + [(f"play {dp} / rest {dr}", dp, dr, False)
         for dp in [0.6, 0.75, 0.85, 0.92] for dr in [0.3, 0.5, 0.6, 0.75, 0.85, 0.92] if dr <= dp]
for name, dp, dr, flat in specs:
    b = build(dp or 0, dr or 0, flat); d = a.merge(b, on=["catcher","date"])
    tr = fit(d[d.season <= 2024], "v"); te = fit(d[d.season >= 2025], "v"); al = fit(d, "v")
    res.append((name, *tr, *te, *al))
r = pd.DataFrame(res, columns=["model","b_tr","t_tr","b_te","t_te","b_all","t_all"]).round(3).sort_values("t_tr")
print(r.to_string(index=False))
# --- direct recovery uptick: days since last catching appearance, and travel since
rows = []
for k, g in cal.groupby(["catcher","season"]):
    c = (g.catch_day.values > 0); last = -99; ds = []
    for i in range(len(g)):
        ds.append(i - last if last >= 0 else np.nan)
        if c[i]: last = i
    rows.append(pd.DataFrame({"catcher": g.catcher.values, "date": g.date.values, "days_since": ds}))
dsn = pd.concat(rows)
d = a.merge(dsn, on=["catcher","date"])
d["rest_band"] = pd.cut(d.days_since, [0, 1, 2, 3, 99], labels=["0 off days", "1 off day", "2 off days", "3+ off days"])
d["dos"] = dm(d.day_of_season.astype(float), d)
for b in ["1 off day", "2 off days", "3+ off days"]: d[b] = dm((d.rest_band == b).astype(float), d)
m = smf.wls('y_w ~ Q("1 off day") + Q("2 off days") + Q("3+ off days") + dos', data=d, weights=d.takes).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.grp)[0]})
print("\nFraming vs back-to-back starts (extra strikes / 100 takes):"); print(pd.DataFrame({"b": m.params, "t": m.tvalues}).round(3))
print(d.rest_band.value_counts(normalize=True).round(3))
# travel since last catching game: team travel on days between
tt = ts.groupby(["team","date"]).travel_km.sum().reset_index()
d.to_parquet(f"{WORK}/recovery.parquet")
