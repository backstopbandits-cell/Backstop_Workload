"""Pull MLB regular-season schedule 2021-2026 (start time, day/night, venue + coordinates) from statsapi."""
import sys, json, time, urllib.request, pandas as pd
out = sys.argv[1]
def get(u):
    for i in range(4):
        try:
            with urllib.request.urlopen(u, timeout=60) as r: return json.load(r)
        except Exception as e: time.sleep(2 ** i); err = e
    raise err
# statsapi lacks coords/tz for some neutral-site venues
FALLBACK = {5340: (19.4040, -99.0870, "America/Mexico_City")}  # Estadio Alfredo Harp Helu, Mexico City
rows = []
for y in range(2021, 2027):
    j = get(f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&season={y}&gameType=R&hydrate=venue(location,timezone)")
    for dt in j["dates"]:
        for g in dt["games"]:
            loc = g.get("venue", {}).get("location", {}).get("defaultCoordinates", {})
            rows.append(dict(game_pk=g["gamePk"], season=y, official_date=g.get("officialDate"), game_datetime_utc=g.get("gameDate"),
                             day_night=g.get("dayNight"), doubleheader=g.get("doubleHeader"), game_number=g.get("gameNumber"),
                             status=g["status"].get("detailedState"), home_id=g["teams"]["home"]["team"]["id"],
                             away_id=g["teams"]["away"]["team"]["id"], home=g["teams"]["home"]["team"]["name"],
                             away=g["teams"]["away"]["team"]["name"], venue_id=g.get("venue", {}).get("id"),
                             venue=g.get("venue", {}).get("name"), lat=loc.get("latitude"), lon=loc.get("longitude"),
                             tz=g.get("venue", {}).get("timeZone", {}).get("id")))
    for r in rows:
        fb = FALLBACK.get(r["venue_id"])
        if fb and (r["lat"] is None or r["tz"] is None):
            r["lat"], r["lon"], r["tz"] = r["lat"] or fb[0], r["lon"] or fb[1], r["tz"] or fb[2]
    print(y, sum(r["season"] == y for r in rows))
df = pd.DataFrame(rows); df.to_csv(out, index=False)
print(df.shape, "missing coords:", df.lat.isna().sum(), "| missing tz:", df.tz.isna().sum(), "| final games:", (df.status == "Final").sum())
