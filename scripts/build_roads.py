"""Road conditions (police collisions, 311 snow/ice requests) -> parquet files for the release."""
import sys
from pathlib import Path

from ttc_weather import roads as R

out = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
out.mkdir(parents=True, exist_ok=True)
c = R.collisions(refresh=True)
c.to_parquet(out / "collisions.parquet", index=False, compression="zstd")
s = R.snow_requests(refresh=True)
s.to_parquet(out / "snow311.parquet", index=False, compression="zstd")
h = R.hourly()
h.to_parquet(out / "road_hourly.parquet", index=False, compression="zstd")
print("collisions", c.shape, c["hour"].min(), c["hour"].max())
print("snow311", s.shape, s["created"].min(), s["created"].max(), s["category"].value_counts().to_dict())
print("road_hourly", h.shape)
