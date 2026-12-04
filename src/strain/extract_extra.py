"""Per season: catchers' non-catching batting days (DH/PH) and a game/venue table."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RAW, BUILD, WORK, REPORTS, FG_CATCHERS
import sys, pandas as pd, numpy as np
src, out = sys.argv[1], sys.argv[2]
cols = ["game_pk","game_date","game_type","batter","fielder_2","inning_topbot","home_team","away_team",
        "at_bat_number","description","bat_speed","estimated_woba_using_speedangle"]
d = pd.read_csv(src, usecols=cols, low_memory=False)
d = d[d.game_type == "R"]
yr = str(d.game_date.iloc[0])[:4]
swing = d.description.isin(["foul","hit_into_play","swinging_strike","foul_tip","swinging_strike_blocked","foul_bunt","missed_bunt"])
d = d.assign(swing=swing, bat_team=np.where(d.inning_topbot=="Top", d.away_team, d.home_team))
catchers = set(d.fielder_2.dropna().astype(int))
caught = set(zip(d.game_pk, d.fielder_2.dropna().astype(int)))
b = d[d.batter.isin(catchers)]
g = b.groupby(["game_pk","game_date","bat_team","batter"]).agg(pa=("at_bat_number","nunique"), own_swings=("swing","sum"),
    bat_speed=("bat_speed","mean"), xwobacon=("estimated_woba_using_speedangle","mean")).reset_index()
g = g[[ (k, c) not in caught for k, c in zip(g.game_pk, g.batter)]].rename(columns={"batter":"catcher","bat_team":"team"})
g.to_csv(f"{out}/nocatch_bat_{yr}.csv", index=False)
gm = d.drop_duplicates("game_pk")[["game_pk","game_date","home_team","away_team"]]
gm.to_csv(f"{out}/games_{yr}.csv", index=False)
print(yr, len(g), "non-catching batting days;", len(gm), "games")
