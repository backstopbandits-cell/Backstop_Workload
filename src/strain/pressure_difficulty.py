"""Per-pitch leverage index and pitch difficulty; adds both to the game log."""
import sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

def _read(path, columns=None):
    import pandas as _pd
    if str(path).endswith(".parquet"):
        return _pd.read_parquet(path, columns=columns)
    return _pd.read_csv(path, usecols=columns, low_memory=False)


src, log_path, out_dir = sys.argv[1:4]
d = _read(src)
d = d[d.game_type == "R"].sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)

# ---- 1. Leverage index: how much a PA in this game state swings win expectancy, vs the average PA ----
pa = d.groupby(["game_pk", "at_bat_number"]).agg(swing=("delta_home_win_exp", lambda s: abs(s.sum())),
        inning=("inning", "first"), top=("inning_topbot", "first"), diff=("bat_score_diff", "first"),
        outs=("outs_when_up", "first"), b1=("on_1b", "first"), b2=("on_2b", "first"), b3=("on_3b", "first")).reset_index()
def state(x):
    inn = x.inning.clip(upper=9).astype(int).astype(str)
    dif = x["diff"].clip(-5, 5).astype(int).astype(str)
    bases = x.b1.notna().astype(int).astype(str) + x.b2.notna().astype(int).astype(str) + x.b3.notna().astype(int).astype(str)
    return inn + x.top.str[0] + "|" + dif + "|" + x.outs.astype(int).astype(str) + bases
pa["state"] = state(pa)
avg = pa.swing.mean()
tab = pa.groupby("state").swing.agg(["mean", "size"])
tab["li"] = (tab["mean"] * tab["size"] + avg * 20) / (tab["size"] + 20) / avg      # shrink thin states toward 1
d["state"] = state(d.rename(columns={"bat_score_diff": "diff", "on_1b": "b1", "on_2b": "b2", "on_3b": "b3",
                                     "outs_when_up": "outs", "inning_topbot": "top"}))
d["li"] = d.state.map(tab.li).fillna(1.0)
print("LI: mean", round(d.li.mean(), 2), "| 9th, tie, bases loaded, 2 out:",
      round(tab.li.get("9B|0|2111", np.nan), 2), "| 1st inning empty 0 out:", round(tab.li.get("1T|0|0000", np.nan), 2))

# ---- 2. Pitch difficulty: chance an average catcher has trouble with this pitch ----
caught = d.description.isin(["ball", "called_strike", "blocked_ball", "swinging_strike", "swinging_strike_blocked",
                              "foul_tip", "pitchout"])
c = d[caught].copy()
mid, half = (c.sz_top + c.sz_bot) / 2, (c.sz_top - c.sz_bot) / 2
inzone = (c.plate_x.abs() <= 17 / 24) & ((c.plate_z - mid).abs() <= half)
blockneed = c.description.isin(["blocked_ball", "swinging_strike_blocked"])
lost = inzone & c.description.eq("ball")                                  # strike in the zone called a ball
c["trouble"] = (blockneed | lost).astype(int)
arm = np.where(c.p_throws == "L", -1, 1)
# approach angles at the plate
yf = 17 / 12
vyf = -np.sqrt((c.vy0 ** 2 - 2 * c.ay * (50 - yf)).clip(0))
t = (vyf - c.vy0) / c.ay
c["vaa"] = -np.degrees(np.arctan((c.vz0 + c.az * t) / vyf))
c["haa"] = -np.degrees(np.arctan((c.vx0 + c.ax * t) / vyf)) * arm
feats = pd.DataFrame({"speed": c.release_speed, "spin": c.release_spin_rate, "ivb": c.pfx_z * 12,
        "hb": c.pfx_x * 12 * arm, "vaa": c.vaa, "haa": c.haa, "ext": c.release_extension,
        "x": c.plate_x * arm, "zn": (c.plate_z - mid) / half, "z": c.plate_z,
        "ptype": c.pitch_type.astype("category").cat.codes, "same_hand": (c.p_throws == c.stand).astype(int)})
X, y = feats.to_numpy(), c.trouble.to_numpy()
p = np.zeros(len(c))
for tr, te in GroupKFold(5).split(X, y, c.game_pk):
    m = HistGradientBoostingClassifier(max_iter=300, max_leaf_nodes=63, categorical_features=[10], random_state=0)
    m.fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
c["difficulty"] = p
print("difficulty: trouble rate", round(y.mean(), 3), "AUC", round(roc_auc_score(y, p), 3))
# what drives it: compare with a location-only model
loc = [7, 8, 9]
pl = np.zeros(len(c))
for tr, te in GroupKFold(5).split(X, y, c.game_pk):
    m = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(X[tr][:, loc], y[tr]); pl[te] = m.predict_proba(X[te][:, loc])[:, 1]
print("location-only AUC", round(roc_auc_score(y, pl), 3))
by = c.groupby("pitch_type").difficulty.agg(["mean", "size"]).query("size > 5000").sort_values("mean", ascending=False)
print(by.round(3).head(10))

# ---- 3. add to game log ----
d = d.merge(c[["difficulty"]], left_index=True, right_index=True, how="left")
d["impact"] = (d.release_speed.fillna(0) / 90.0) ** 2
d["fld_team"] = np.where(d.inning_topbot == "Top", d.home_team, d.away_team)
g = d.groupby(["game_pk", "fld_team", "fielder_2"]).agg(li_mean=("li", "mean"), li_load=("li", "sum"),
        difficulty_load=("difficulty", "sum"), impact_load=("impact", "sum")).reset_index().rename(columns={"fielder_2": "catcher"})
log = pd.read_csv(log_path).drop(columns=["velo_load"], errors="ignore")
log = log.merge(g, on=["game_pk", "fld_team", "catcher"], how="left")
log.to_csv(log_path, index=False)
c[["game_pk", "at_bat_number", "pitch_number", "fielder_2", "pitch_type", "trouble", "difficulty"]].to_csv(
    f"{out_dir}/pitch_difficulty_" + str(int(pd.to_datetime(d.game_date).dt.year.mode()[0])) + ".csv.gz", index=False)
print(log[["li_mean", "li_load", "difficulty_load", "impact_load"]].describe().round(2).loc[["mean", "min", "max"]])
