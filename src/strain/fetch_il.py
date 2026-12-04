"""Pull MLB transactions 2021-2026 and keep injured-list placements/activations."""
import sys, json, time, urllib.request, pandas as pd
out = sys.argv[1]
def get(u):
    for i in range(4):
        try:
            with urllib.request.urlopen(u, timeout=90) as r: return json.load(r)
        except Exception as e: time.sleep(2 ** i); err = e
    raise err
rows = []
for y in range(2021, 2027):
    for a, b in [(f"{y}-02-01", f"{y}-05-31"), (f"{y}-06-01", f"{y}-11-30")]:
        j = get(f"https://statsapi.mlb.com/api/v1/transactions?sportId=1&startDate={a}&endDate={b}")
        for t in j.get("transactions", []):
            d = (t.get("description") or "")
            if "injured list" not in d.lower(): continue
            rows.append(dict(date=t.get("date") or t.get("effectiveDate"), effective=t.get("effectiveDate"), player_id=t.get("person", {}).get("id"),
                             player=t.get("person", {}).get("fullName"), team=t.get("toTeam", t.get("fromTeam", {})).get("abbreviation") or t.get("toTeam", {}).get("name"),
                             type=t.get("typeDesc"), description=d))
    print(y, len(rows))
df = pd.DataFrame(rows); df.to_csv(out, index=False); print(df.shape)
