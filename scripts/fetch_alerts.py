"""
Snapshot TTC live service alerts and append them to an archive (alerts_archive.parquet).

TTC publishes alerts live only, with no history, so they cannot be used to train a model yet.
Archiving them hourly builds that history for later. Also prints the feed's structure.

Usage: python scripts/fetch_alerts.py <out_dir> [existing_archive_url]
"""
import json
import sys
from pathlib import Path

import pandas as pd
import requests

URL = "https://alerts.ttc.ca/api/alerts/live-alerts"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
out.mkdir(parents=True, exist_ok=True)
r = requests.get(URL, timeout=60, headers={"User-Agent": "ttc-weather-alerts/0.4"})
r.raise_for_status()
j = r.json()
print("top-level:", list(j)[:20] if isinstance(j, dict) else type(j))
print(json.dumps(j, indent=1)[:3000])

items = []
def walk(x, path=""):
    if isinstance(x, list) and x and isinstance(x[0], dict) and any(k in x[0] for k in ("route", "routeType", "title", "headerText", "id")):
        for a in x:
            items.append({"group": path, **{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in a.items()}})
        return
    if isinstance(x, dict):
        for k, v in x.items():
            walk(v, f"{path}/{k}")
walk(j)
snap = pd.DataFrame(items)
snap["captured_at"] = pd.Timestamp.now(tz="America/Toronto").tz_localize(None)
if len(sys.argv) > 2:
    try:
        old = pd.read_parquet(sys.argv[2])
        snap = pd.concat([old, snap], ignore_index=True)
    except Exception as e:  # noqa: BLE001
        print("no existing archive:", e)
snap = snap.astype({c: "string" for c in snap.columns if c != "captured_at"})
snap.to_parquet(out / "alerts_archive.parquet", index=False)
print(len(items), "alerts now;", len(snap), "rows in archive")
