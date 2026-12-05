"""Build all tables and write them to dist/ (run daily by .github/workflows/data.yml).

Full tables go out as .parquet and .csv.gz. The two big ones (incidents_weather, hourly_panel)
are also split into one Parquet file per year, which the REST API reads on demand.
"""
import sys
from pathlib import Path

import pandas as pd

import ttc_weather as tw

out = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
counts = tw.export(out)
for name in counts:
    csv = out / f"{name}.csv"
    pd.read_csv(csv, low_memory=False).to_csv(out / f"{name}.csv.gz", index=False, compression="gzip")
    csv.unlink()
for name, col in [("incidents_weather", "datetime"), ("hourly_panel", "hour")]:
    df = pd.read_parquet(out / f"{name}.parquet")
    for year, part in df.groupby(df[col].dt.year):
        part.to_parquet(out / f"{name}_{year}.parquet", index=False)
print(counts)
