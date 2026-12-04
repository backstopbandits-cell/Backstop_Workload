"""Add running-game events (MLB play-by-play) and ABS challenges to the catcher game log."""
import sys, numpy as np, pandas as pd

def _read(path, columns=None):
    import pandas as _pd
    if str(path).endswith(".parquet"):
        return _pd.read_parquet(path, columns=columns)
    return _pd.read_csv(path, usecols=columns, low_memory=False)

src, runners, abs_path, log_path = sys.argv[1:5]
d = _read(src, columns=["game_pk", "at_bat_number", "pitch_number", "fielder_2", "inning_topbot", "home_team", "away_team", "game_type"])
d = d[d.game_type == "R"].sort_values(["game_pk", "at_bat_number", "pitch_number"])
d["fld_team"] = np.where(d.inning_topbot == "Top", d.home_team, d.away_team)
pa = d.drop_duplicates(["game_pk", "at_bat_number"])[["game_pk", "at_bat_number", "fielder_2", "fld_team"]]
r = pd.read_csv(runners)
ev = r.event_type.fillna("")
r["kind"] = np.select([ev.str.startswith("stolen_base"), ev.str.startswith("caught_stealing"),
                       ev.str.startswith("pickoff_caught_stealing"), ev.eq("wild_pitch"), ev.eq("passed_ball"),
                       ev.str.startswith("pickoff")],
                      ["sb", "cs", "pk_cs", "wp", "pb", "pickoff"], "")
r = r[r.kind != ""].drop_duplicates(["game_pk", "at_bat_number", "play_index", "kind"])   # one per play
r = r.merge(pa, on=["game_pk", "at_bat_number"], how="left")
cnt = r.pivot_table(index=["game_pk", "fld_team", "fielder_2"], columns="kind", values="play_index", aggfunc="size", fill_value=0)
cnt = cnt.reindex(columns=["sb", "cs", "pk_cs", "wp", "pb", "pickoff"], fill_value=0).reset_index().rename(columns={"fielder_2": "catcher"})
cnt["steal_attempts"] = cnt.sb + cnt.cs
import os
a = pd.read_csv(abs_path) if abs_path not in ("", "none") and os.path.exists(abs_path) else pd.DataFrame(columns=["game_pk", "challenger", "overturned", "review_type"])
a = a[a.review_type == "MJ"]
ch = a.groupby(["game_pk", "challenger"]).agg(abs_challenges=("overturned", "size"), abs_won=("overturned", "sum")).reset_index()
log = pd.read_csv(log_path).drop(columns=["wild_pitches", "passed_balls"], errors="ignore")
log = log.merge(cnt, on=["game_pk", "fld_team", "catcher"], how="left")
log = log.merge(ch.rename(columns={"challenger": "catcher"}), on=["game_pk", "catcher"], how="left")
fill = ["sb", "cs", "pk_cs", "wp", "pb", "pickoff", "steal_attempts", "abs_challenges", "abs_won"]
log[fill] = log[fill].fillna(0).astype(int)
log.to_csv(log_path, index=False)
print(log[fill].sum().to_dict()); print(log.shape)
