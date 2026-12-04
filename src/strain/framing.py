"""2026 pilot framing, following FanGraphs/Cross (2019):
 1. strike chance per taken pitch from location x count x batter hand (no catcher, pitcher, umpire)
 2. split extra strikes among catcher, pitcher, batter with shrinkage (ridge = random effects)
 3. value each strike by count; calibrate season totals to FanGraphs CFraming."""
import sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
from scipy import sparse
from sklearn.linear_model import Ridge

def _read(path, columns=None):
    import pandas as _pd
    if str(path).endswith(".parquet"):
        return _pd.read_parquet(path, columns=columns)
    return _pd.read_csv(path, usecols=columns, low_memory=False)


src, fg_path, out_dir = sys.argv[1:4]
abs_path = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] not in ("", "none") else None
d = _read(src)
if abs_path:   # ABS (2026+): score the umpire's ORIGINAL call. Statcast shows the call that stood.
    a = pd.read_csv(abs_path)
    a = a[(a.review_type == "MJ") & a.overturned][["game_pk", "at_bat_number", "pitch_number"]].assign(flip=True)
    d = d.merge(a, on=["game_pk", "at_bat_number", "pitch_number"], how="left")
    f = d.flip.fillna(False).astype(bool)
    orig = d.description.copy()
    d.loc[f & orig.eq("called_strike"), "description"] = "ball"
    d.loc[f & orig.isin(["ball", "blocked_ball"]), "description"] = "called_strike"
    print("ABS: reverted", int(f.sum()), "overturned calls to the original call")
d = d[(d.game_type == "R") & d.description.isin(["called_strike", "ball", "blocked_ball"])]
d = d.dropna(subset=["plate_x", "plate_z", "sz_top", "sz_bot", "fielder_2", "balls", "strikes"]).copy()
d["strike"] = d.description.eq("called_strike").astype(int)
mid, half = (d.sz_top + d.sz_bot) / 2, (d.sz_top - d.sz_bot) / 2
d["xn"] = d.plate_x / (17 / 24) * np.where(d.stand == "L", -1, 1)   # mirrored so inside/outside match by hand
d["zn"] = (d.plate_z - mid) / half
d["cnt"] = d.balls * 3 + d.strikes
d["lefty"] = (d.stand == "L").astype(int)
X = d[["xn", "zn", "plate_z", "balls", "strikes", "lefty"]].to_numpy()
y = d.strike.to_numpy()

# 1. strike chance, out-of-fold so no pitch predicts itself
p = np.zeros(len(d))
for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, random_state=0)
    m.fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
d["p"] = p
d["resid"] = d.strike - d.p

# 2. split the residual between catcher, pitcher, batter (ridge on one-hots ~ random effects)
blocks, names = [], []
for col in ["fielder_2", "pitcher", "batter"]:
    codes, uniq = pd.factorize(d[col].astype(int))
    blocks.append(sparse.csr_matrix((np.ones(len(d)), (np.arange(len(d)), codes)), shape=(len(d), len(uniq))))
    names.append((col, uniq))
A = sparse.hstack(blocks).tocsr()
w = (d.p * (1 - d.p)).clip(0.02)                     # binomial variance weights
rid = Ridge(alpha=300.0, fit_intercept=False).fit(A, d.resid.to_numpy(), sample_weight=w.to_numpy())
coef, off = {}, 0
for col, uniq in names:
    coef[col] = pd.Series(rid.coef_[off:off + len(uniq)], index=uniq); off += len(uniq)
d["pit_eff"] = d.pitcher.astype(int).map(coef["pitcher"]).to_numpy()
d["bat_eff"] = d.batter.astype(int).map(coef["batter"]).to_numpy()
d["cat_eff"] = d.fielder_2.astype(int).map(coef["fielder_2"]).to_numpy()
d["xs_raw"] = d.resid                                  # raw extra strikes (SLAA-style)
d["xs_adj"] = d.resid - d.pit_eff - d.bat_eff          # catcher's share after pitcher and batter

# 3. run value of a strike instead of a ball, by count (from this season's delta_run_exp)
allp = _read(src, columns=["game_type", "description", "balls", "strikes", "delta_run_exp"])
allp = allp[(allp.game_type == "R") & allp.description.isin(["called_strike", "ball"])]
rv = allp.groupby(["balls", "strikes", "description"]).delta_run_exp.mean().unstack()
val = (rv["ball"] - rv["called_strike"]).rename("val").reset_index()
d = d.merge(val, on=["balls", "strikes"], how="left")
d["runs_raw"] = d.xs_raw * d.val
d["runs_adj"] = d.xs_adj * d.val

game = d.groupby(["game_pk", "game_date", "fielder_2"]).agg(takes=("strike", "size"), strikes=("strike", "sum"),
        exp_strikes=("p", "sum"), xs_raw=("xs_raw", "sum"), xs_adj=("xs_adj", "sum"),
        runs_raw=("runs_raw", "sum"), runs_adj=("runs_adj", "sum")).reset_index().rename(columns={"fielder_2": "catcher"})
game["slaa_plus"] = 100 * game.strikes / game.exp_strikes

season = game.groupby("catcher").agg(games=("game_pk", "nunique"), takes=("takes", "sum"), xs_raw=("xs_raw", "sum"),
        xs_adj=("xs_adj", "sum"), runs_raw=("runs_raw", "sum"), runs_adj=("runs_adj", "sum"),
        strikes=("strikes", "sum"), exp_strikes=("exp_strikes", "sum")).reset_index()
season["catcher_effect_runs"] = season.catcher.map(coef["fielder_2"]) * season.takes * season.runs_adj.sum() / season.xs_adj.sum() \
    if season.xs_adj.sum() != 0 else np.nan
season["slaa_plus"] = 100 * season.strikes / season.exp_strikes

fg = pd.read_csv(fg_path)
year = int(pd.to_datetime(d.game_date).dt.year.mode()[0])
fg = fg[fg.Season == year][["xMLBAMID", "PlayerName", "CFraming", "G"]]
mm = season.merge(fg, left_on="catcher", right_on="xMLBAMID", how="inner")
# calibrate: one scale factor so our season runs line up with FanGraphs (least squares through 0)
for c in ["runs_raw", "runs_adj", "catcher_effect_runs"]:
    k = (mm[c] * mm.CFraming).sum() / (mm[c] ** 2).sum()
    mm[c + "_cal"] = mm[c] * k
    big = mm.takes >= 1500
    print(f"{c:22s} r(all)={mm[c].corr(mm.CFraming):.3f}  r(1500+ takes, n={big.sum()})={mm.loc[big, c].corr(mm.loc[big, 'CFraming']):.3f}  scale={k:.3f}")
mm.to_csv(f"{out_dir}/framing_season_{year}_vs_fg.csv", index=False)
game.to_csv(f"{out_dir}/framing_game_{year}.csv", index=False)
print("takes", len(d), "league extra strikes", round(d.resid.sum(), 1), "| strike value by count:")
print(val.pivot(index="balls", columns="strikes", values="val").round(3))
