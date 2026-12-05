"""
Home-game schedule for downtown venues, 2014 onward, written to events.parquet.

- Maple Leafs (NHL web API) and Raptors (ESPN public API) at Scotiabank Arena, by Union station
- Blue Jays (MLB Stats API) at Rogers Centre, by Union station
Concerts have no free historical source and are not included.

Usage: python scripts/fetch_events.py <out_dir>
"""
import sys
from pathlib import Path

import pandas as pd
import requests

TZ = "America/Toronto"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
out.mkdir(parents=True, exist_ok=True)
rows, notes = [], []
this_year = pd.Timestamp.now().year


def get(url, **kw):
    r = requests.get(url, timeout=60, headers={"User-Agent": "ttc-weather-events/0.4"}, **kw)
    r.raise_for_status()
    return r.json()


# Maple Leafs: one call per season, e.g. 20232024
for y in range(2013, this_year + 1):
    try:
        j = get(f"https://api-web.nhle.com/v1/club-schedule-season/TOR/{y}{y + 1}")
        for g in j.get("games", []):
            if g.get("homeTeam", {}).get("abbrev") == "TOR" and g.get("gameType") in (2, 3):
                rows.append({"start_utc": g["startTimeUTC"], "team": "leafs", "venue": "scotiabank_arena"})
    except Exception as e:  # noqa: BLE001
        notes.append(f"leafs {y}: {e}")

# Blue Jays: regular season and postseason
for y in range(2014, this_year + 1):
    try:
        j = get("https://statsapi.mlb.com/api/v1/schedule",
                params={"sportId": 1, "teamId": 141, "season": y, "gameType": "R,F,D,L,W"})
        for d in j.get("dates", []):
            for g in d.get("games", []):
                if g["teams"]["home"]["team"]["id"] == 141 and "Rogers" in g.get("venue", {}).get("name", ""):
                    rows.append({"start_utc": g["gameDate"], "team": "bluejays", "venue": "rogers_centre"})
    except Exception as e:  # noqa: BLE001
        notes.append(f"bluejays {y}: {e}")

# Raptors: ESPN team schedule by season (season = year the season ends)
for y in range(2014, this_year + 2):
    for st in (2, 3):  # regular season, playoffs
        try:
            j = get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/tor/schedule",
                    params={"season": y, "seasontype": st})
            for ev in j.get("events", []):
                comp = ev["competitions"][0]
                home = [c for c in comp["competitors"] if c.get("homeAway") == "home"][0]
                venue = comp.get("venue", {}).get("fullName", "")
                if home["team"].get("abbreviation") == "TOR" and ("Scotiabank" in venue or "Air Canada" in venue):
                    rows.append({"start_utc": ev["date"], "team": "raptors", "venue": "scotiabank_arena"})
        except Exception as e:  # noqa: BLE001
            notes.append(f"raptors {y}/{st}: {e}")

ev = pd.DataFrame(rows).drop_duplicates()
ev["start"] = pd.to_datetime(ev["start_utc"], utc=True, format="ISO8601").dt.tz_convert(TZ).dt.tz_localize(None)
ev = ev.drop(columns="start_utc").sort_values("start").reset_index(drop=True)
ev.to_parquet(out / "events.parquet", index=False)
print(ev.groupby([ev["start"].dt.year, "team"]).size().unstack(fill_value=0))
print("\n".join(notes[:20]) or "no errors")
