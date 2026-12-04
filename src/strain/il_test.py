"""Does acute or chronic load predict an IL stint starting in the next 7 days?"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import pandas as pd, numpy as np, re, statsmodels.formula.api as smf, warnings; warnings.filterwarnings("ignore")
il = pd.read_csv(RAW / "il_transactions_2021_2026.csv")
il = il.dropna(subset=["player_id"]).drop_duplicates(["date","description"])
pl = il[il.description.str.contains(r"placed .* on the \d+-day injured list", case=False, regex=True)].copy()
pl = pl[~pl.description.str.contains("COVID", case=False)]
def start(r):
    m = re.search(r"retroactive to ([A-Z][a-z]+ \d{1,2}, \d{4})", r.description)
    return pd.to_datetime(m.group(1)) if m else pd.to_datetime(r.date)
pl["il_start"] = pl.apply(start, axis=1); pl["player_id"] = pl.player_id.astype(int)
pl["injury"] = pl.description.str.split(".").apply(lambda x: x[-2].strip() if len(x) > 1 else "")
s = pd.read_parquet(f"{WORK}/strain_daily_ac.parquet")
cats = set(s.catcher)
pc = pl[pl.player_id.isin(cats)].copy(); pc["season"] = pc.il_start.dt.year
# in-season placements only (within each catcher-season calendar)
rng = s.groupby(["catcher","season"]).date.agg(["min","max"]).reset_index()
pc = pc.merge(rng, left_on=["player_id","season"], right_on=["catcher","season"])
pc = pc[(pc.il_start >= pc["min"] + pd.Timedelta(days=28)) & (pc.il_start <= pc["max"])]
print("in-season IL placements of our catchers (non-COVID, after first 4 weeks):", len(pc))
print(pc.injury.str.lower().str.extract(r"(concussion|hamstring|knee|hand|thumb|wrist|back|oblique|shoulder|elbow|finger|hip|ankle|foot|groin|calf|quad)")[0].value_counts().head(10).to_string())
# active days: appeared (caught or DH) in prior 3 days and not already on IL
s = s.sort_values(["catcher","season","date"])
s["app"] = ((s.catch_day > 0) | (s.dh_day > 0)).astype(int)
s["recent"] = s.groupby(["catcher","season"]).app.transform(lambda x: x.rolling(3, min_periods=1).max())
s["ds"] = s.groupby(["catcher","season"]).cumcount()
d = s[(s.recent == 1) & (s.ds >= 28) & s.chronic28.notna()].copy()
d["y"] = 0
for r in pc.itertuples():
    m = (d.catcher == r.player_id) & (d.date < r.il_start) & (d.date >= r.il_start - pd.Timedelta(days=7))
    d.loc[m, "y"] = 1
    d = d[~((d.catcher == r.player_id) & (d.date >= r.il_start) & (d.date < r.il_start + pd.Timedelta(days=10)))]
print("active catcher-days:", len(d), "| days with IL start in next 7:", int(d.y.sum()))
for c in ["idx_out","chronic28","acwr","season_cum"]: d[c+"_z"] = (d[c] - d[c].mean()) / d[c].std()
d["acwr_z"] = d.acwr_z.fillna(0)
for f in ["idx_out_z", "chronic28_z", "idx_out_z + chronic28_z", "idx_out_z + acwr_z", "idx_out_z + chronic28_z + season_cum_z"]:
    r = smf.logit(f"y ~ {f} + ds", data=d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.catcher.astype(str) + d.season.astype(str))[0]})
    print(f"{f:42s}", " ".join(f"{k}: OR {np.exp(r.params[k]):.2f} (t {r.tvalues[k]:+.1f})" for k in f.split(" + ")))
# within-player: compare each injured catcher's pre-IL week to his own season average
pre = d[d.y == 1].groupby(["catcher","season"])[["idx_out","chronic28","acwr"]].mean()
own = d.groupby(["catcher","season"])[["idx_out","chronic28","acwr"]].mean().loc[pre.index]
print("pre-IL week vs his own season average (mean diff, n catcher-seasons):", (pre - own).mean().round(2).to_dict(), len(pre))
pc.to_csv(f"{WORK}/catcher_il_2021_2026.csv", index=False)
# exposure control: only days he caught (one game of exposure each), within catcher-season LPM
e = d[d.catch_day > 0].copy(); e["grp"] = e.catcher.astype(str) + e.season.astype(str)
for c in ["idx_out","chronic28","ds"]: e[c+"_w"] = e[c] - e.groupby("grp")[c].transform("mean")
e["y_w"] = e.y - e.groupby("grp").y.transform("mean")
for c in ["idx_out_w","chronic28_w"]: e[c] /= e[c].std()
r = smf.ols("y_w ~ idx_out_w + chronic28_w + ds_w", data=e).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(e.grp)[0]})
base = e.y.mean()
print(f"catching days only, within catcher-season: base IL-in-7-days rate {base:.3%}")
for k in ["idx_out_w","chronic28_w"]: print(f"  {k}: {r.params[k]:+.4f} per SD ({r.params[k]/base:+.0%} relative), t {r.tvalues[k]:+.1f}")
r2 = smf.logit("y ~ idx_out_z + chronic28_z + ds", data=e).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(e.grp)[0]})
print("  pooled logit, catching days:", {k: (round(np.exp(r2.params[k]),2), round(r2.tvalues[k],1)) for k in ["idx_out_z","chronic28_z"]})
# robustness: only days BEFORE each catcher-season's first IL stint (no post-return low-load artifact); holdout split
first = pc.groupby(["player_id","season"]).il_start.min()
e["first_il"] = [first.get((c, s_), pd.NaT) for c, s_ in zip(e.catcher, e.season)]
f = e[e.first_il.isna() | (e.date < e.first_il)].copy()
for nm, sub in [("all", f), ("2021-24", f[f.season <= 2024]), ("2025-26", f[f.season >= 2025])]:
    sub = sub.copy()
    for c in ["idx_out","chronic28","ds"]: sub[c+"_w"] = sub[c] - sub.groupby("grp")[c].transform("mean")
    sub["y_w"] = sub.y - sub.groupby("grp").y.transform("mean")
    for c in ["idx_out_w","chronic28_w"]: sub[c] /= sub[c].std()
    r = smf.ols("y_w ~ idx_out_w + chronic28_w + ds_w", data=sub).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.grp)[0]})
    b = sub.y.mean()
    print(f"pre-first-IL {nm}: base {b:.2%}, IL events-days {int(sub.y.sum())} | acute {r.params.idx_out_w/b:+.0%} (t {r.tvalues.idx_out_w:+.1f}) | chronic {r.params.chronic28_w/b:+.0%} (t {r.tvalues.chronic28_w:+.1f})")
cd_ = s.groupby(["catcher","season"]).catch_day.transform("sum")
cref = s.loc[(cd_ >= 110) & (s.ds >= 28), "chronic28"].mean()
print("chronic ref (everyday starters, avg daily points over 28 days):", round(cref, 1))
f["cidx"] = 100 * f.chronic28 / cref
print(f.cidx.describe(percentiles=[.25,.5,.75,.9]).round(0).to_dict())
f["cband"] = pd.cut(f.cidx, [-1, 60, 90, 110, 999], labels=["Light (<60)", "Moderate (60-90)", "Full (90-110)", "Heavy (110+)"])
t = f.groupby("cband").agg(days=("y","size"), il_rate=("y","mean"))
print(t.assign(il_rate=lambda x: (100*x.il_rate).round(2)))
import json; json.dump({"chronic_ref": cref}, open(REPORTS / "chronic_params.json", "w"))
f["vs_norm"] = 100 * f.chronic28 / f.season_avg.replace(0, np.nan)
print(f.vs_norm.describe(percentiles=[.1,.25,.5,.75,.9]).round(0).to_dict())
f["nb"] = pd.cut(f.vs_norm, [-1, 90, 110, 125, 999], labels=["Below normal (<90%)", "Normal (90-110%)", "Above (110-125%)", "Well above (125%+)"])
t = f.groupby("nb").agg(days=("y","size"), il_rate=("y","mean"))
print(t.assign(il_rate=lambda x: (100*x.il_rate).round(2)))
for nm, sub in [("2021-24", f[f.season<=2024]), ("2025-26", f[f.season>=2025])]:
    print(nm, sub.groupby("nb").y.mean().mul(100).round(2).to_dict())
rows = [{"band": str(k), "catching_days": int(v.days), "il_within_7_days_pct": round(100*v.il_rate, 2),
         "il_pct_2021_24": round(100*f[(f.season<=2024)&(f.nb==k)].y.mean(), 2), "il_pct_2025_26": round(100*f[(f.season>=2025)&(f.nb==k)].y.mean(), 2)} for k, v in t.iterrows()]
json.dump({"rows": rows, "meta": [{"label": "il_test.py", "value": open(__file__).read(), "type": "code", "lang": "python"},
  {"label": "Sample", "value": "Days a catcher caught, after the season's first 4 weeks, before his first IL stint that season. IL = non-COVID injured-list placement (retroactive date) from MLB transactions."}]}, open(REPORTS / "il_evidence.json", "w"))
