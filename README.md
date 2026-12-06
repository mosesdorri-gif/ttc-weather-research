# TTC delays and weather

[![tests](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/tests.yml/badge.svg)](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/tests.yml) [![live smoke test](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/smoke.yml/badge.svg)](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/smoke.yml) [![refresh data](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/data.yml/badge.svg)](https://github.com/mosesdorri-gif/ttc-weather-research/actions/workflows/data.yml)

**How snow, extreme cold and rain disrupt Toronto transit.** This project merges every logged TTC subway, bus and streetcar delay since 2014 (1.26 million incidents) with hourly weather, measures how much each kind of weather adds to delays, and serves the result as a live prediction API.

Working paper title: *Get in the Streetcar, Shinji: How Snow and Extreme Cold Disrupt the TTC*

## Key findings (2014 to October 2026)
- **Snow hits surface transit, not the subway.** Hours with heavy snowfall have 43% more bus delays and 49% more streetcar delays than comparable hours (negative binomial, incidence rate ratios 1.43 and 1.49); the subway shows no significant change (1.07). After 10 cm or more of snow in a day, bus and streetcar delays rise by about 70%.
- **Extreme cold hits everything.** At -15 °C or colder, delays rise 47% on the subway, 48% on buses and 75% on streetcars; on the subway this is mostly vehicle equipment failures (IRR 2.12).
- **Why snow hurts buses and streetcars:** delays coded as collisions and road blockages more than double in heavy snow (IRR 2.58 for buses, 2.49 for streetcars), and police-reported collisions across the city rise 76%. Controlling for those collisions explains part, not all, of the snow effect on buses (1.43 falls to 1.36). Within the same day, areas with more snow see more surface delays (+7% per cm).
- **Not a seasonal artefact.** A placebo test using the next day's snowfall shows no effect (IRR 1.00).
- **Weather improves forecasts where it matters.** On the untouched 2026 test period, adding weather to XGBoost cuts Poisson deviance by 0.047 overall and by 0.21 in weather-event hours; the per-line model improves route forecasts most on snowy days.
- **Cost to riders:** about 236,000 passenger-hours of weather-related delay a year (using TTC's published ridership), rising from about 670 passenger-hours on an ordinary day to about 7,800 on days with 10 cm or more of snow.

Part I also reassesses an earlier study of TTC subway delays (Tian et al., 2024; see [References](#references)): with a chronological split, no model beats the training mean at predicting the length of a single delay, which is why this project models delay counts per hour instead.

## What's in the repository
| folder | contents |
|---|---|
| [`analysis/`](analysis/README.md) | the paper's notebooks, one per part, saved with outputs: Part I (reproducibility assessment), Part II (weather and transit reliability), appendix (classifying high-delay hours and days), and [predictive performance benchmarks](analysis/predictive_performance_benchmarks.md) |
| [`src/ttc_weather/`](src/ttc_weather) | the data package: download, clean and merge TTC delays with weather (`core`), road conditions (`roads`), features and models behind the API (`features`, `lines`, `predict`), the REST API (`api`) |
| [`scripts/`](scripts) | build the published data, train the serving models, fetch forecasts, game schedules and road data |
| [`docs/API_GUIDE.md`](docs/API_GUIDE.md) | guide for app developers using the prediction API |
| [`notebooks/`](notebooks) | Colab quick-start and full pipeline |
| [`.github/workflows/`](.github/workflows) | daily data rebuild and model retraining, hourly forecasts, weekly sources, tests, live smoke test |

## Data sources
- **TTC delay logs:** subway, bus and streetcar, 2014 onward (Toronto Open Data).
- **Weather:** hourly historical weather and forecasts from Open-Meteo, downtown Toronto, plus five points across the city. The historical series is Open-Meteo's default best-match blend: ERA5 and ERA5-Land reanalysis, with the 9 km ECMWF IFS analysis from 2017.
- **Maps:** TTC routes and schedules (GTFS) and the Toronto Centreline road network (Toronto Open Data).
- **Road conditions:** police-reported collisions since 2014 (Toronto Police Service) and 311 snow and ice requests (Toronto Open Data).
- **Ridership:** TTC annual boardings by mode and weekday boardings by line and route (TTC Operating Statistics), used for the passenger-hours estimate.
- **Context for the API:** Leafs, Raptors and Blue Jays home games (public NHL, NBA/ESPN and MLB schedule endpoints, which carry no open licence; used for research only), and live TTC service alerts.
- **Part I only:** Environment and Climate Change Canada daily and hourly station data, and the CanSWE snow survey dataset (version 8).

## Live prediction API
**https://ttc-weather-api.onrender.com** ([interactive docs](https://ttc-weather-api.onrender.com/docs)), v0.4.0, retrained every morning.

```bash
curl "https://ttc-weather-api.onrender.com/predict?mode=streetcar&route=504"       # this hour
curl "https://ttc-weather-api.onrender.com/predict/next24?mode=subway&route=1"     # next 24 hours
```
Each prediction gives expected delays and delay minutes for the mode, how much the weather adds compared with a typical hour, a risk level, 80% prediction ranges, and route figures from a per-line model (subway Lines 1, 2 and 4, the 10 busiest streetcar routes and the 25 busiest bus routes) with the chance of at least one delay and live service alerts. See [docs/API_GUIDE.md](docs/API_GUIDE.md).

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

## Data API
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

## Data licences and attribution
- Contains information licensed under the [Open Government Licence - Toronto](https://open.toronto.ca/open-data-license/) (TTC delay data, TTC routes and schedules, Toronto Centreline, 311 service requests, and Toronto Police Service traffic collisions, all from Toronto Open Data).
- Weather data by [Open-Meteo.com](https://open-meteo.com/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Open-Meteo's free API is for non-commercial use. Contains modified Copernicus Climate Change Service information 2026 (ERA5, ERA5-Land) and ECMWF IFS data; neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.
- Part I: Data Source: Environment and Climate Change Canada. CanSWE contains information licensed under the [Open Government Licence - Canada](https://open.canada.ca/en/open-government-licence-canada).
- Ridership figures: Toronto Transit Commission published statistics (see References).
- Code: MIT.

## How to cite
Use the "Cite this repository" button on GitHub (from [`CITATION.cff`](CITATION.cff)).

## References
- Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz-Sabater, J., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society, 146*(730), 1999-2049. https://doi.org/10.1002/qj.3803
- Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., Albergel, C., Arduini, G., Balsamo, G., et al. (2021). ERA5-Land: A state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data, 13*(9), 4349-4383. https://doi.org/10.5194/essd-13-4349-2021
- Tian, X., Lu, C., Song, Z., An, C., Wan, S., Peng, H., Feng, Q., & Chen, Z. (2024). Quantifying weather-induced unreliable public transportation service in cold regions under future climate model scenarios. *Sustainable Cities and Society, 113*, 105660. https://doi.org/10.1016/j.scs.2024.105660
- Toronto Transit Commission. (2025). *Operating statistics 2025*; *Subway ridership by line, November 2025*; *Surface route ridership, fall 2024*. https://www.ttc.ca/transparency-and-accountability/Operating-Statistics/Operating-Statistics---2025
- Vionnet, V., Mortimer, C., Brady, M., Arnal, L., & Brown, R. (2026). *Canadian historical Snow Water Equivalent dataset (CanSWE, 1928-2025)* (Version 8) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.19075529
- Zippenfenig, P. (2023). *Open-Meteo.com weather API* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.7970649

Each notebook in [`analysis/`](analysis/README.md) ends with its full reference list.

## Sources and cleaning choices
- TTC delay data: CKAN datasets `ttc-subway-delay-data`, `ttc-bus-delay-data`, `ttc-streetcar-delay-data` (yearly Excel to 2024, "since 2025" CSV after). Coverage starts 2014-01-01 for all three modes. Before 2022 the bus and streetcar files have one sheet per month and older header names; the loader handles both.
- Weather: Open-Meteo Historical Weather API (default best-match: ERA5 and ERA5-Land, with ECMWF IFS from 2017), downtown Toronto grid point, pulled in UTC and converted to Toronto local time (repeated DST hour averaged, missing one filled).
- Delays over 600 minutes (mostly 999 placeholders) are flagged `delay_outlier`, kept in incidents, excluded from panel totals and counted in `n_outliers_excluded`.
- Exact duplicate rows are dropped. Subway lines are normalized to LINE 1 to 4, MULTI or OTHER.
- Causes: `cause` is the raw category or code description. `cause_group` harmonises everything into equipment / operations / infrastructure / security / other (TTC code prefix E/T/P/S/M, or the old text category). `cause_comparable` is True for subway (codes throughout) and for bus/streetcar from 2021; earlier bus/streetcar years used 7-9 broad categories, so treat cause shares before 2021 with care. `cause_weather` marks incidents the TTC coded as weather (WEA codes, ice/snow, force majeure) and is summed into `n_weather_cause` in the panels.
- `covid_period` (2020-03-17 to 2021-12-31) flags the pandemic service cuts; incident counts roughly halve. Use it as a dummy or drop those years.
- Logging practice changes over time (e.g. 94k bus incidents in 2014 vs 56k in 2023), so compare within years (year fixed effects) rather than levels across years.
- Weather for the panels is one downtown point; a five-point citywide version is in `weather_points.parquet`.
