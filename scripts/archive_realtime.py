"""
Snapshot TTC real-time feeds (GTFS-Realtime, bustime.ttc.ca) and append them to daily archives.

  vehicles_YYYY-MM-DD.parquet   every bus/streetcar position: route, trip, lat/lon, speed, stop
  lateness_YYYY-MM-DD.parquet   per route and snapshot: vehicles in service and the delay that
                                the trip-updates feed reports at each trip's next stop

TTC publishes these live only, so a history has to be built by archiving. Over time they give
measured lateness and bunching (not just logged incidents) and a recent-delay signal that the
monthly delay logs cannot.

Usage: python scripts/archive_realtime.py <out_dir> [release_download_url_prefix]
"""
import sys
from pathlib import Path

import pandas as pd
import requests
from google.transit import gtfs_realtime_pb2

BASE = "https://bustime.ttc.ca/gtfsrt"
TZ = "America/Toronto"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
out.mkdir(parents=True, exist_ok=True)
prefix = sys.argv[2] if len(sys.argv) > 2 else None
now = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("min")


def feed(name):
    r = requests.get(f"{BASE}/{name}", timeout=60, headers={"User-Agent": "ttc-weather-research"})
    r.raise_for_status()
    f = gtfs_realtime_pb2.FeedMessage()
    f.ParseFromString(r.content)
    print(f"{name}: {len(r.content):,} bytes, {len(f.entity):,} entities, header time "
          f"{pd.Timestamp(f.header.timestamp, unit='s', tz='UTC').tz_convert(TZ)}")
    return f


def ts(x):
    return pd.to_datetime(x, unit="s", utc=True).dt.tz_convert(TZ).dt.tz_localize(None)


# vehicle positions
rows = []
for e in feed("vehicles").entity:
    if not e.HasField("vehicle"):
        continue
    v = e.vehicle
    rows.append({"vehicle_id": v.vehicle.id, "route_id": v.trip.route_id, "trip_id": v.trip.trip_id,
                 "direction_id": v.trip.direction_id if v.trip.HasField("direction_id") else None,
                 "lat": v.position.latitude, "lon": v.position.longitude,
                 "bearing": v.position.bearing if v.position.HasField("bearing") else None,
                 "speed_ms": v.position.speed if v.position.HasField("speed") else None,
                 "stop_id": v.stop_id or None,
                 "current_status": v.current_status if v.HasField("current_status") else None,
                 "occupancy": v.occupancy_status if v.HasField("occupancy_status") else None,
                 "timestamp": v.timestamp})
veh = pd.DataFrame(rows)
veh["timestamp"] = ts(veh["timestamp"])
veh["snapshot"] = now
for c in ("lat", "lon", "bearing", "speed_ms"):
    veh[c] = veh[c].astype("float32")

# trip updates: delay at each trip's next stop
rows = []
try:
    for e in feed("trips").entity:
        if not e.HasField("trip_update"):
            continue
        tu = e.trip_update
        d = None
        for s in tu.stop_time_update:
            ev = s.arrival if s.HasField("arrival") else s.departure
            if ev.HasField("delay"):
                d = ev.delay
                break
        if d is None and tu.HasField("delay"):
            d = tu.delay
        rows.append({"route_id": tu.trip.route_id, "trip_id": tu.trip.trip_id, "delay_s": d})
except Exception as e:  # noqa: BLE001
    print("trip updates unavailable:", type(e).__name__, e)
tu = pd.DataFrame(rows, columns=["route_id", "trip_id", "delay_s"])

g = veh.groupby("route_id")
late = pd.DataFrame({"vehicles": g.size(), "mean_speed_ms": g["speed_ms"].mean()})
if len(tu) and tu["delay_s"].notna().any():
    t = tu.dropna(subset=["delay_s"]).groupby("route_id")["delay_s"]
    late["trips_with_delay"] = t.size()
    late["median_delay_s"] = t.median()
    late["mean_delay_s"] = t.mean()
    late["share_late_5min"] = t.apply(lambda s: float((s >= 300).mean()))
late = late.reset_index().assign(snapshot=now)
print(f"{len(veh):,} vehicles on {veh['route_id'].nunique()} routes; "
      f"{tu['delay_s'].notna().sum():,} trips with a delay value")


def append(df, name):
    path = out / f"{name}_{now.date()}.parquet"
    if prefix:
        try:
            old = pd.read_parquet(f"{prefix}/{path.name}")
            df = pd.concat([old, df], ignore_index=True)
        except Exception:  # noqa: BLE001  (first snapshot of the day)
            pass
    df.to_parquet(path, index=False, compression="zstd")
    print(path.name, len(df), "rows", f"{path.stat().st_size / 1e6:.2f} MB")


append(veh, "vehicles")
append(late, "lateness")
