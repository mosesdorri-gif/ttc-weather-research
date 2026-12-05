"""Multi-point citywide weather history (2014 onward) -> weather_points.parquet."""
import sys
from pathlib import Path

import ttc_weather.core as tw

out = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
out.mkdir(parents=True, exist_ok=True)
w = tw.weather_points(tw.DEFAULT_START)
w.to_parquet(out / "weather_points.parquet", index=False)
print(w.shape, w["hour"].min(), w["hour"].max())
