"""2026 pilot: one row per catcher per game (counts only)."""
import sys, numpy as np, pandas as pd

def _read(path, columns=None):
    import pandas as _pd
    if str(path).endswith(".parquet"):
        return _pd.read_parquet(path, columns=columns)
    return _pd.read_csv(path, usecols=columns, low_memory=False)

src, out = sys.argv[1], sys.argv[2]
d = _read(src)
d = d[d.game_type == "R"].copy()
d["fld_team"] = np.where(d.inning_topbot == "Top", d.home_team, d.away_team)
d = d.sort_values(["game_pk", "at_bat_number", "pitch_number"])
desc, des = d.description, d.des.fillna("").str.lower()
last = ~d.duplicated(["game_pk", "at_bat_number"], keep="last")   # PA-ending pitch (des lives here)
d["n_pitch"] = 1
d["take"] = desc.isin(["called_strike", "ball", "blocked_ball"])
d["block_chance"] = desc.isin(["blocked_ball", "swinging_strike_blocked"]) | (d.plate_z < 0.75)   # in the dirt / low
d["blocked"] = desc.isin(["blocked_ball", "swinging_strike_blocked"])
d["foul_tip"] = desc.isin(["foul_tip", "bunt_foul_tip"])
d["swing"] = desc.isin(["foul", "hit_into_play", "swinging_strike", "foul_tip", "swinging_strike_blocked", "foul_bunt", "missed_bunt"])
d["velo2"] = (d.release_speed.fillna(0) / 90.0) ** 2           # impact, 90 mph = 1
# running events between pitches (steal attempts, wild pitches, passed balls, pickoffs): base/out state changes
# from one pitch to the next inside a plate appearance with no ball in play
st = d[["on_1b", "on_2b", "on_3b"]].notna().astype(int).astype(str).agg("".join, axis=1) + d.outs_when_up.astype(str)
nxt = st.groupby([d.game_pk, d.at_bat_number]).shift(-1)
d["run_event"] = nxt.notna() & (nxt != st)
d["wp"] = des.str.contains("wild pitch")
d["pb"] = des.str.contains("passed ball")
d["ci"] = d.events.eq("catcher_interf")
d["outs_rec"] = 0
g = d.groupby(["game_pk", "game_date", "fld_team", "fielder_2"])
log = g.agg(pitches=("n_pitch", "sum"), takes=("take", "sum"), block_chances=("block_chance", "sum"),
            blocks=("blocked", "sum"), foul_tips=("foul_tip", "sum"), opp_swings=("swing", "sum"),
            velo_load=("velo2", "sum"), wild_pitches=("wp", "sum"), passed_balls=("pb", "sum"),
            running_events=("run_event", "sum"), interference=("ci", "sum"),
            pitchers_handled=("pitcher", "nunique"), innings=("inning", "nunique")).reset_index()
first = d.drop_duplicates(["game_pk", "fld_team"])[["game_pk", "fld_team", "fielder_2"]]
first["started"] = True
log = log.merge(first, on=["game_pk", "fld_team", "fielder_2"], how="left").fillna({"started": False})
# his offense the same game
bat = d.groupby(["game_pk", "batter"]).agg(pa=("at_bat_number", "nunique"), own_swings=("swing", "sum"),
                                         bat_speed=("bat_speed", "mean"), xwobacon=("estimated_woba_using_speedangle", "mean")).reset_index()
log = log.merge(bat, left_on=["game_pk", "fielder_2"], right_on=["game_pk", "batter"], how="left").drop(columns="batter")
log = log.rename(columns={"fielder_2": "catcher"})
log.to_csv(out, index=False)
print(log.shape, log.started.sum(), "starts;", log.catcher.nunique(), "catchers")
print(log.describe().T[["mean", "max"]].round(2))
