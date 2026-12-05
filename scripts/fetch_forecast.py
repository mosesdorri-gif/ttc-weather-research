"""
Fetch the Open-Meteo forecast for Toronto and write it as forecast_hourly.parquet.

Run hourly by .github/workflows/forecast.yml and published to the data-latest release, so the
API reads one small file instead of calling Open-Meteo from a shared hosting IP (which gets
rate-limited).
"""
import sys
from pathlib import Path

import pandas as pd

from ttc_weather.core import HOURLY_VARS, LAT, LON, TZ, _get
from ttc_weather.predict import FORECAST, _to_local_frame

out = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
out.mkdir(parents=True, exist_ok=True)
j = _get(FORECAST, timeout=60, params={
    "latitude": LAT, "longitude": LON, "hourly": ",".join(HOURLY_VARS), "timezone": "GMT",
    "past_days": 7, "forecast_days": 16}).json()
w = _to_local_frame(j["hourly"]).reset_index()
w["fetched_at"] = pd.Timestamp.now(tz=TZ).tz_localize(None)
w.to_parquet(out / "forecast_hourly.parquet", index=False)
print(len(w), w["hour"].min(), w["hour"].max())

# multi-point forecast for the citywide aggregates
from ttc_weather.core import POINTS, POINT_VARS, _points_frame  # noqa: E402
jp = _get(FORECAST, timeout=60, params={
    "latitude": ",".join(str(v[0]) for v in POINTS.values()),
    "longitude": ",".join(str(v[1]) for v in POINTS.values()),
    "hourly": ",".join(POINT_VARS), "timezone": "GMT", "past_days": 7, "forecast_days": 16}).json()
pts = _points_frame(jp).reset_index()
pts["fetched_at"] = w["fetched_at"].iloc[0]
pts.to_parquet(out / "forecast_points.parquet", index=False)
print("points", pts.shape)
