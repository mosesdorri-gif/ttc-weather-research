# ttc-weather-research

[![tests](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/tests.yml/badge.svg)](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/tests.yml) [![live smoke test](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/smoke.yml/badge.svg)](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/smoke.yml) [![refresh data](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/data.yml/badge.svg)](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/data.yml)

TTC subway, bus and streetcar delay logs (City of Toronto Open Data) merged with hourly Toronto weather (Open-Meteo), as a Python package and a REST API.

## Research analysis
The paper's analysis notebooks are in [`analysis/`](analysis/README.md): Part I (incident-level delay prediction and climate trends, a reproducibility assessment), Part II (weather and transit reliability), an appendix on classifying high-delay hours and days, and the [predictive performance benchmarks](analysis/predictive_performance_benchmarks.md).

## Use it in Colab or any notebook
[Open the quick-start in Colab](https://colab.research.google.com/github/mosesdorri-gif/ttc-weather-research/blob/main/notebooks/quickstart_colab.ipynb)

```python
!pip install -q "git+https://github.com/mosesdorri-gif/ttc-weather-research.git"
import ttc_weather as tw

daily = tw.load("daily")                                   # mode x day, with weather
hourly = tw.load("hourly", start="2025-01-01")             # mode x hour, zero hours included
inc = tw.load("incidents", modes=["subway"])               # one row per delay incident
wx = tw.weather("2025-01-01", "2025-03-31")                # weather only
tw.export("/content/drive/MyDrive/ttc_weather/data")       # all tables as CSV + Parquet
```
Downloads are cached in `./ttc_weather_cache` (set `TTC_WEATHER_CACHE` to a Drive folder to keep them between sessions). The live "since 2025" TTC file is re-downloaded at most once a day.

If the repository is private, install with a token: `pip install "git+https://<TOKEN>@github.com/mosesdorri-gif/ttc-weather-research.git"` (store the token in Colab's Secrets panel, not in the notebook).

## Download the data directly
Covers 2014 onward. Rebuilt every morning by a GitHub Actions workflow and published to the [`data-latest` release](https://github.com/mosesdorri-gif/ttc-weather-research/releases/tag/data-latest):
`incidents_weather`, `hourly_panel`, `daily_panel`, `weather_hourly`, each as `.parquet` and `.csv.gz`. The two big tables also come per year, e.g. `hourly_panel_2019.parquet`.

```python
import pandas as pd
base = "https://github.com/mosesdorri-gif/ttc-weather-research/releases/download/data-latest"
daily = pd.read_parquet(f"{base}/daily_panel.parquet")
```

## Road conditions (police collisions, 311 snow and ice requests)
`ttc_weather.roads` and three release files, refreshed weekly: `collisions.parquet` (every police-reported collision since 2014: hour, location, injury/pedestrian flags; published yearly, so recent months lag), `snow311.parquet` (311 requests about road plowing, road salting, sidewalks and bus stops since 2014, with ward and postal area) and `road_hourly.parquet` (both counted per hour, joinable to the hourly panel on `hour`).

## Delay prediction API (for apps)
`GET /predict?mode=streetcar&route=504` returns the expected delay incidents and minutes for that hour, a `risk_level` versus typical weather, 80% prediction ranges, and per-route figures from a per-line model (subway lines, busiest streetcar and bus routes) with live TTC service alerts. Weather comes from the Open-Meteo forecast unless you supply it. Full guide for app developers: [docs/API_GUIDE.md](docs/API_GUIDE.md).

## REST API
Live at **https://ttc-weather-api.onrender.com** (interactive docs at [/docs](https://ttc-weather-api.onrender.com/docs)). It runs on Render's free plan, so the first request after it has been idle takes about a minute.

```python
import pandas as pd, requests
r = requests.get("https://ttc-weather-api.onrender.com/daily", params={"start": "2026-01-01", "mode": "bus"})
daily = pd.DataFrame(r.json())
```

Run it yourself:
```bash
pip install "ttc-weather[api] @ git+https://github.com/mosesdorri-gif/ttc-weather-research.git"
uvicorn ttc_weather.api:app
```
Deploy for free on Render: New > Blueprint, pick this repo (it reads `render.yaml`). Or `docker build -t ttc-weather . && docker run -p 8000:8000 ttc-weather`. The Dockerfile works as-is on Render, Fly.io, Railway, Google Cloud Run or a Hugging Face Docker Space.

| endpoint | returns |
|---|---|
| `GET /daily` | mode x day panel |
| `GET /hourly` | mode x hour panel (defaults to the latest year) |
| `GET /years` | years available and the per-year files |
| `GET /incidents` | one row per incident with its hour's weather (defaults to the latest year; pass `start` for older) |
| `GET /weather` | hourly weather |
| `GET /summary` | delay minutes per day by snowfall and temperature bucket |
| `GET/POST /predict`, `GET /predict/next24`, `GET /routes`, `GET /model` | delay prediction, see [docs/API_GUIDE.md](docs/API_GUIDE.md) |
| `POST /refresh` | reload now (otherwise every `REFRESH_HOURS`, default 6) |

The API keeps the daily and weather tables in memory and reads hourly/incident data one year at a time from the release (`DATA_URL`), so 2014+ fits a small free instance. Without the release it builds everything from the sources itself.

Query parameters: `start`, `end` (YYYY-MM-DD), `mode` (subway, bus, streetcar; comma-separated), `format` (json or csv). Interactive docs at `/docs`.

## Data licences
- TTC delay data: City of Toronto, [Open Government Licence - Toronto](https://open.toronto.ca/open-data-license/).
- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), ERA5 reanalysis from Copernicus/ECMWF. Open-Meteo's free API is for non-commercial use.
- Code: MIT.

## Sources and cleaning choices
- TTC delay data: CKAN datasets `ttc-subway-delay-data`, `ttc-bus-delay-data`, `ttc-streetcar-delay-data` (yearly Excel to 2024, "since 2025" CSV after). Coverage starts 2014-01-01 for all three modes. Before 2022 the bus and streetcar files have one sheet per month and older header names; the loader handles both.
- Weather: Open-Meteo Historical Weather API (ERA5 reanalysis), downtown Toronto grid cell, pulled in UTC and converted to Toronto local time (repeated DST hour averaged, missing one filled).
- Delays over 600 minutes (mostly 999 placeholders) are flagged `delay_outlier`, kept in incidents, excluded from panel totals and counted in `n_outliers_excluded`.
- Exact duplicate rows are dropped. Subway lines are normalized to LINE 1 to 4, MULTI or OTHER.
- Causes: `cause` is the raw category or code description. `cause_group` harmonises everything into equipment / operations / infrastructure / security / other (TTC code prefix E/T/P/S/M, or the old text category). `cause_comparable` is True for subway (codes throughout) and for bus/streetcar from 2021; earlier bus/streetcar years used 7-9 broad categories, so treat cause shares before 2021 with care. `cause_weather` marks incidents the TTC coded as weather (WEA codes, ice/snow, force majeure) and is summed into `n_weather_cause` in the panels.
- `covid_period` (2020-03-17 to 2021-12-31) flags the pandemic service cuts; incident counts roughly halve. Use it as a dummy or drop those years.
- Logging practice changes over time (e.g. 94k bus incidents in 2014 vs 56k in 2023), so compare within years (year fixed effects) rather than levels across years.
- Weather is one point for the whole city.
