"""
Per-line delay model: features shared by scripts/train_lines.py and the /predict endpoint.

One pooled XGBoost model covers every modelled line (subway lines, the busiest streetcar
routes and the busiest bus routes), with the line as a categorical feature, so quiet lines
borrow strength from busy ones. The target is the number of incidents that delayed service on
that line in that hour.

Every served feature is known in advance: calendar, weather (observed or forecast) including
recent-hours weather, downtown home games, and weather spread across five Toronto points.
Recent-delay lags are evaluated in training (they help), but they are not served, because TTC
publishes its delay logs monthly, so nobody knows yesterday's delay count at request time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import features as F

MODE_ID = {"subway": 0, "bus": 1, "streetcar": 2}
WX = ["temp_c", "feels_like_c", "humidity_pct", "precip_mm", "rain_mm", "snowfall_cm",
      "snow_depth_m", "wind_kmh", "gust_kmh", "cloud_pct", "snowfall_24h_cm", "precip_24h_mm"]
WX_LAGS = ["snowfall_cm_lag1_3", "snowfall_cm_lag4_12", "rain_mm_lag1_3"]
CALENDAR = ["line", "mode_id", "hour_of_day", "dow", "daytype_id", "month", "is_holiday", "trend"]
EVENTS = ["event_arrival", "event_in_progress", "event_exit"]
POINTS = ["pts_snowfall_max_cm", "pts_snowfall_24h_max_cm", "pts_snowfall_24h_spread_cm",
          "pts_precip_max_mm", "pts_temp_min_c", "pts_gust_max_kmh"]
# lag features: evaluated for the paper, not served (no live delay feed)
LAGS_DAY_AHEAD = ["lag24", "lag168", "roll168_lag24"]
LAGS_NEXT_HOUR = ["lag1", "lag2", "lag3", "sum1_3", "roll24_lag1"]
TREND_ORIGIN = pd.Timestamp("2022-01-01")

FEATURE_SETS = {
    "calendar_only": CALENDAR,
    "calendar_weather": CALENDAR + WX + WX_LAGS + ["icing"],
    "plus_events": CALENDAR + WX + WX_LAGS + ["icing"] + EVENTS,
    "plus_events_points": CALENDAR + WX + WX_LAGS + ["icing"] + EVENTS + POINTS,
    "plus_day_ahead_lags": CALENDAR + WX + WX_LAGS + ["icing"] + EVENTS + POINTS + LAGS_DAY_AHEAD,
    "plus_next_hour_lags": CALENDAR + WX + WX_LAGS + ["icing"] + EVENTS + POINTS + LAGS_DAY_AHEAD
    + LAGS_NEXT_HOUR,
}


def line_id(mode: str, route: str) -> str:
    return f"{mode}:{route}"


def weather_with_lags(w: pd.DataFrame) -> pd.DataFrame:
    """w: hourly weather indexed by local hour (continuous). Adds recent-hours weather sums."""
    w = w.sort_index()
    w = w[~w.index.duplicated()].asfreq("h")
    zero = pd.Series(0.0, index=w.index)
    s = w["snowfall_cm"].fillna(0) if "snowfall_cm" in w else zero
    r = w["rain_mm"].fillna(0) if "rain_mm" in w else zero
    w["snowfall_cm_lag1_3"] = s.shift(1).rolling(3, min_periods=1).sum()
    w["snowfall_cm_lag4_12"] = s.shift(4).rolling(9, min_periods=1).sum()
    w["rain_mm_lag1_3"] = r.shift(1).rolling(3, min_periods=1).sum()
    if "snowfall_24h_cm" not in w:
        w["snowfall_24h_cm"] = s.rolling(24, min_periods=1).sum()
    if "precip_24h_mm" not in w:
        w["precip_24h_mm"] = (w["precip_mm"].fillna(0) if "precip_mm" in w else zero).rolling(24, min_periods=1).sum()
    return w


def event_features(hours: pd.Series, events: pd.DataFrame | None) -> pd.DataFrame:
    """
    Downtown home games (Leafs, Raptors, Blue Jays). For each hour:
      event_arrival      games starting in the next 2 hours (crowds heading in)
      event_in_progress  games that started 0 to 2 hours ago
      event_exit         games that started 2 to 4 hours ago (crowds heading home)
    """
    out = pd.DataFrame(0, index=hours.index, columns=EVENTS, dtype=float)
    if events is None or not len(events):
        return out
    starts = pd.to_datetime(events["start"]).dt.floor("h").value_counts()
    ix = pd.date_range(min(starts.index.min(), hours.min()) - pd.Timedelta(hours=6),
                       max(starts.index.max(), hours.max()) + pd.Timedelta(hours=6), freq="h")
    n = starts.reindex(ix, fill_value=0).astype(float)
    # n.shift(-k) at hour t = games starting at t+k
    arrival = n.shift(-1, fill_value=0) + n.shift(-2, fill_value=0)
    progress = n + n.shift(1, fill_value=0)
    exit_ = n.shift(2, fill_value=0) + n.shift(3, fill_value=0) + n.shift(4, fill_value=0)
    h = pd.to_datetime(hours).values
    out["event_arrival"] = arrival.reindex(h).values
    out["event_in_progress"] = progress.reindex(h).values
    out["event_exit"] = exit_.reindex(h).values
    return out.fillna(0)


def build(df: pd.DataFrame, lines: list[str]) -> pd.DataFrame:
    """
    df needs `hour`, `line` (line_id), `mode`, and whichever of WX, WX_LAGS, EVENTS, POINTS and lag
    columns are available (missing ones become NaN, which XGBoost treats as missing).
    Returns every feature in the largest feature set; select a set with FEATURE_SETS.
    """
    hour = pd.to_datetime(df["hour"])
    out = pd.DataFrame(index=df.index)
    out["line"] = pd.Categorical(df["line"], categories=lines)
    out["mode_id"] = df["mode"].astype(str).map(MODE_ID).astype(float)
    out["hour_of_day"] = hour.dt.hour
    out["dow"] = hour.dt.dayofweek
    hol = F.is_holiday(hour).astype(int)
    out["daytype_id"] = np.where((out["dow"] == 6) | (hol == 1), 2, np.where(out["dow"] == 5, 1, 0))
    out["month"] = hour.dt.month
    out["is_holiday"] = hol
    out["trend"] = (hour - TREND_ORIGIN).dt.days
    for c in WX + WX_LAGS + EVENTS + POINTS + LAGS_DAY_AHEAD + LAGS_NEXT_HOUR:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    out["icing"] = ((out["rain_mm"].fillna(0) > 0) & (out["temp_c"] <= 1)).astype(int)
    num = [c for c in out if c != "line"]
    out[num] = out[num].astype(float)
    return out


def interval(q10: np.ndarray, q90: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conformalised quantile regression interval (80%) for counts."""
    lo = np.maximum(0, np.floor(q10 - Q))
    hi = np.ceil(np.maximum(q90 + Q, lo))
    return lo, hi
