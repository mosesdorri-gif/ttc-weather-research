# Delay prediction API: guide for app developers

Base URL: **https://ttc-weather-api.onrender.com** · interactive docs: [/docs](https://ttc-weather-api.onrender.com/docs) · OpenAPI schema: [/openapi.json](https://ttc-weather-api.onrender.com/openapi.json)

The service predicts how disrupted TTC service is likely to be in a given hour, from the time and the weather. No API key is needed. It runs on a free Render instance, so **the first request after ~15 idle minutes takes up to a minute** while it wakes; show a loading state and set a 90 s timeout on the first call.

## Quick start

```bash
# next hour for the 504 King streetcar, weather from the forecast
curl "https://ttc-weather-api.onrender.com/predict?mode=streetcar&route=504"

# a specific hour
curl "https://ttc-weather-api.onrender.com/predict?mode=bus&route=35&datetime=2026-12-07T08:00"

# hour-by-hour for the next 24 hours
curl "https://ttc-weather-api.onrender.com/predict/next24?mode=subway&route=1"
```

```js
// JavaScript (fetch)
const r = await fetch("https://ttc-weather-api.onrender.com/predict", {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({ items: [
    { mode: "streetcar", route: "504", datetime: "2026-12-07T08:00:00" },
    { mode: "bus", datetime: "2026-12-07T17:00:00",
      weather: { temp_c: -8, snowfall_cm: 2, snowfall_24h_cm: 12 } }
  ]})
});
const { predictions } = await r.json();
```

```python
import requests
r = requests.get("https://ttc-weather-api.onrender.com/predict",
                 params={"mode": "subway", "route": "1"}, timeout=90)
print(r.json()["predictions"][0]["risk_level"])
```

## Endpoints

| method | path | what it does |
|---|---|---|
| GET | `/predict?mode=&route=&datetime=` | one hour (default: the current hour) |
| POST | `/predict` | up to 168 items `{mode, route?, datetime, weather?}` in one call |
| GET | `/predict/next24?mode=&route=` | the next 24 hours, plus a 24 h total with an 80% range (`route_total`) |
| GET | `/routes?mode=` | routes the model knows, with typical delays; `line_model: true` marks routes with their own model (use it to populate a route picker) |
| GET | `/model` | features, hyperparameters and holdout metrics |
| GET | `/health` | liveness check |

- `mode`: `subway`, `bus` or `streetcar`.
- `route`: bus/streetcar route number (`504`, `35`); subway line number (`1`, `2`, `4`). Optional.
- `datetime`: Toronto local time (`2026-12-07T08:00`), or any ISO time with an offset. Rounded down to the hour.
- `weather` (POST only, optional): any of `temp_c, feels_like_c, humidity_pct, precip_mm, rain_mm, snowfall_cm, snow_depth_m, wind_kmh, gust_kmh, snowfall_24h_cm, precip_24h_mm`. Fields you leave out take the typical value for that month and hour. Leave `weather` out entirely to use the Open-Meteo forecast (16 days ahead, 92 days back) or, for older dates, observed weather.

## Response

```json
{
  "mode": "streetcar", "hour": "2026-12-07T08:00:00",
  "expected_incidents": 3.1, "expected_delays": 2.2, "expected_delay_minutes": 61.0,
  "typical_incidents": 2.4, "typical_delay_minutes": 42.5,
  "weather_impact_ratio": 1.44, "risk_level": "elevated",
  "weather_source": "forecast",
  "intervals_80": {"incidents": [1.2, 5.0], "delays": [0.8, 3.6], "delay_minutes": [18.4, 103.6]},
  "weather": {"temp_c": -4.2, "snowfall_cm": 0.8, "snowfall_24h_cm": 6.1, "...": "..."},
  "route": {"route": "504", "model": "line",
            "expected_delays": 0.31, "probability_of_delay": 0.27, "interval_80": [0, 1],
            "typical_expected_delays": 0.21, "weather_impact_ratio": 1.48,
            "typical_delay_if_delayed_min": 10.0, "p90_delay_if_delayed_min": 45.0,
            "downtown_game_nearby": false,
            "active_alerts": [{"effect": "DETOUR", "severity": "Minor", "title": "..."}]}
}
```

For `/predict/next24` with a route (or any POST batch for one route), the response also has
`"route_total": {"route": "504", "hours": 24, "expected_delays": 4.9, "interval_80": [1, 9]}`.

| field | meaning |
|---|---|
| `expected_incidents`, `expected_delays`, `expected_delay_minutes` | system-wide for that mode in that hour (`expected_delays` counts only incidents that actually delayed service) |
| `typical_*` | the same hour with typical weather for the month and time of day |
| `weather_impact_ratio` | expected ÷ typical delay minutes: how much the weather adds |
| `risk_level` | `low` (≤ 0.85), `normal`, `elevated` (≥ 1.25), `high` (≥ 1.6) from the ratio. Good for a badge or colour |
| `intervals_80` | 80% prediction ranges for the three mode-wide numbers: in about 4 hours out of 5 the actual value falls inside |
| `route.model` | `line`: the route has its own model (subway Lines 1, 2, 4, the 10 busiest streetcar routes, the 25 busiest bus routes). `share_of_mode`: other routes, the mode-wide number times the route's share of the mode's delays |
| `route.expected_delays`, `route.probability_of_delay` | expected incidents that delay service on that route in the hour, and the chance of at least one. **Use the probability for display**: a route usually has 0 or 1 delays in an hour |
| `route.interval_80` | 10th–90th percentile of the delay count in the hour (usually `[0, 0]` or `[0, 1]`; more useful over a day, see `route_total`) |
| `route.weather_impact_ratio` | expected ÷ typical-weather delays on that route |
| `route.downtown_game_nearby` | a Leafs, Raptors or Blue Jays home game starts between 2 h after and 4 h before this hour (shown for context; it did not improve accuracy, see below) |
| `route.active_alerts` | live TTC service alerts on the route (detours, slow zones, closures), only for hours within 2 h of now; `null` if unavailable |
| `route.typical_delay_if_delayed_min`, `p90_…` | median and 90th-percentile delay length on that route (last ~3 years) |
| `weather_source` | `supplied`, `observed`, `forecast`, or `typical` (forecast briefly unavailable; typical weather for that month and hour was used, so the ratio is 1) |

Errors: `404` unknown route, `422` bad input or a time with no weather available (supply `weather`), `503` model temporarily unavailable (retry). Forecast weather is refreshed hourly from Open-Meteo by a GitHub Actions job and shared by all requests.

## How it works

Three XGBoost models trained on every mode × hour (TTC delay logs from Toronto Open Data, hourly Open-Meteo historical weather: ERA5 and ERA5-Land reanalysis, with the ECMWF IFS analysis from 2017):

- logged incidents per hour (Poisson, trained from 2014), incidents that actually delayed service (Poisson, from 2018), and delay minutes (Tweedie, from 2022).
- Features (21): year, hour, weekday, month, weekend, Ontario holiday, temperature, feels-like, humidity, precipitation, rain, snowfall, snow depth, wind, gusts, 24-hour snowfall and precipitation, an icing flag (rain at ≤ 1 °C) and the mode.
- Hyperparameters: the two count models use the settings (depth 8, learning rate 0.05, 300 trees, training start year) chosen on a 2025 validation year in the project's modelling study; the delay-minutes model uses a 12-combination grid search with 3-fold expanding-window time-series cross-validation. All are tested once on 2026 (Jan to the latest month), then refitted on everything and retrained daily with the data.
- Route figures come from a fourth model: one pooled XGBoost (Poisson) over 37 lines × every hour since 2022, with the line as a categorical feature, so quieter routes borrow strength from busy ones. Features: line, mode, hour, weekday, day type, month, holiday, a time trend, the weather above plus cloud cover and snow and rain in the previous 1–3 and 4–12 hours. Train 2022 to mid-2025, validation second half of 2025 (early stopping and choice of inputs), test 2026. Other routes fall back to the share-based estimate.
- Intervals: mode-wide numbers use split conformal prediction on scaled residuals, per mode, calibrated on the 2026 holdout. Route totals over a day use the same method on line-days of the validation period.

### Holdout results (2026, 21,888 mode-hours; lower is better)

From the training run on 2026-12-05; `GET /model` always shows the current numbers.

| model | incidents: deviance | incidents: MAE | delays: deviance | delays: MAE | delay min: deviance | delay min: MAE | delay min: MAE in snowy hours |
|---|---|---|---|---|---|---|---|
| XGBoost, calendar + weather (served) | 1.575 | 1.84 | 1.500 | 1.47 | 61.7 | 43.0 | 109.4 |
| XGBoost, calendar only | 1.673 | 1.89 | 1.572 | 1.50 | 63.7 | 43.6 | 127.1 |
| Seasonal mean, 2023–25 (mode × weekday × hour) | 1.613 | 1.83 | 1.531 | 1.47 | 63.7 | 43.1 | 123.4 |

"Snowy hours" have ≥ 5 cm of snow in the previous 24 h. The weather model has the lowest deviance for all three targets. On ordinary hours its MAE is close to the seasonal average, since most hour-to-hour variation is random; the gain is in bad weather. In snowy hours the seasonal average under-predicts delay minutes by 111 min/hour and incidents by 3.5/hour; the served models under-predict by 69 and 1.0.

### Per-line results (2026 holdout, 270,000 line-hours; lower is better)

| model | deviance | Brier score, P(any delay) | deviance on snowy days |
|---|---|---|---|
| per-line XGBoost, calendar + weather (served) | **0.478** | **0.0849** | **0.708** |
| previous route estimate (mode model × route share) | 0.482 | 0.0854 | 0.733 |
| line × day type × hour average (2025) | 0.498 | 0.0856 | – |
| per-line XGBoost, calendar only | 0.480 | 0.0851 | 0.788 |
| + downtown home games | 0.478 | 0.0850 | 0.717 |
| + weather at five points across the city | 0.478 | 0.0849 | 0.717 |
| + yesterday's and last week's delays on the line (not served) | 0.472 | 0.0841 | 0.717 |
| + the last 1–3 hours' delays (not served) | 0.470 | 0.0839 | 0.696 |

Weather matters most on snowy days (0.788 → 0.708). Game schedules and five-point weather did not improve validation accuracy, so they are not served. Recent delays on the line would help, but TTC publishes its delay logs monthly, so they are not known at request time; live service alerts are shown instead, and archived hourly so they can be tested once a history builds up. Intervals: 80% route-day ranges covered 94% of 2026 line-days (86% on the subway), so they are on the safe side.

### Limits

- These are averages for an hour, not live arrivals. Pair them with the TTC real-time feed for "is my bus late right now".
- Logged incidents only: short delays that were never logged are invisible.
- Weather for the mode-wide models comes from one downtown point; five-point weather was tested for routes and did not help.
