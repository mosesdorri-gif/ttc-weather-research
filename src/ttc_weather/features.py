"""
Feature builder shared by model training and the /predict endpoint, so the two never drift apart.

Every feature can be known at request time: the calendar, Ontario holidays and the weather
(observed for history, forecast for the future). Nothing depends on recent incident counts.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

MODES = ("subway", "bus", "streetcar")
WEATHER_FEATURES = ["temp_c", "feels_like_c", "humidity_pct", "precip_mm", "rain_mm", "snowfall_cm",
                    "snow_depth_m", "wind_kmh", "gust_kmh", "snowfall_24h_cm", "precip_24h_mm"]
CALENDAR_FEATURES = ["year", "hour_of_day", "dow", "month", "is_weekend", "is_holiday"]
DERIVED_FEATURES = ["icing", "mode_subway", "mode_bus", "mode_streetcar"]
FEATURES = CALENDAR_FEATURES + WEATHER_FEATURES + DERIVED_FEATURES

# "Ordinary" weather used to express a prediction relative to a typical day at the same hour
NEUTRAL_WEATHER = {"temp_c": 10.0, "feels_like_c": 8.0, "humidity_pct": 70.0, "precip_mm": 0.0,
                   "rain_mm": 0.0, "snowfall_cm": 0.0, "snow_depth_m": 0.0, "wind_kmh": 12.0,
                   "gust_kmh": 25.0, "snowfall_24h_cm": 0.0, "precip_24h_mm": 0.0}


@lru_cache(maxsize=64)
def _holidays(year: int):
    import holidays
    return set(holidays.Canada(prov="ON", years=year).keys())


def is_holiday(ts: pd.Series) -> pd.Series:
    d = pd.to_datetime(ts).dt.date
    years = pd.to_datetime(ts).dt.year
    return pd.Series([day in _holidays(int(y)) for day, y in zip(d, years)], index=ts.index)


def build(df: pd.DataFrame) -> pd.DataFrame:
    """
    df needs: `hour` (local Toronto datetime), `mode`, and the weather columns in WEATHER_FEATURES
    (rolling 24 h sums may be omitted; they then fall back to the current hour). Returns FEATURES.
    """
    hour = pd.to_datetime(df["hour"])
    out = pd.DataFrame(index=df.index)
    # year captures slow shifts in how often incidents are logged; trees hold the last
    # training year's level flat for future dates
    out["year"] = hour.dt.year
    out["hour_of_day"] = hour.dt.hour
    out["dow"] = hour.dt.dayofweek
    out["month"] = hour.dt.month
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["is_holiday"] = is_holiday(hour).astype(int)
    for c in WEATHER_FEATURES:
        if c in df:
            out[c] = pd.to_numeric(df[c], errors="coerce")
        elif c == "snowfall_24h_cm":
            out[c] = pd.to_numeric(df.get("snowfall_cm", 0.0), errors="coerce")
        elif c == "precip_24h_mm":
            out[c] = pd.to_numeric(df.get("precip_mm", 0.0), errors="coerce")
        else:
            out[c] = np.nan  # XGBoost handles missing values
    # the reanalysis weather codes never report freezing rain, so icing is proxied by rain at or near freezing
    out["icing"] = ((out["rain_mm"].fillna(0) > 0) & (out["temp_c"] <= 1)).astype(int)
    mode = df["mode"].astype(str).str.lower()
    for m in MODES:
        out[f"mode_{m}"] = (mode == m).astype(int)
    return out[FEATURES].astype(float)
