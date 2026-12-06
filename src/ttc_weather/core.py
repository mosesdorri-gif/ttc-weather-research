"""
ttc_weather: pull TTC delay logs and Toronto weather, clean them, and merge them.

Use it from any notebook (Colab or local):

    import ttc_weather as tw
    hourly = tw.load("hourly")                       # mode x hour panel with weather
    daily = tw.load("daily", start="2024-01-01")     # mode x day panel with weather
    inc = tw.load("incidents", modes=["subway"])     # one row per delay incident
    wx = tw.weather("2025-01-01", "2025-03-31")      # weather only
    ttc = tw.delays(modes=["bus"])                   # TTC delays only

Sources
- TTC delay data: City of Toronto Open Data (CKAN), datasets ttc-subway-delay-data,
  ttc-bus-delay-data, ttc-streetcar-delay-data. Yearly Excel files to 2024, and the
  "since 2025" CSV after that.
- Weather: Open-Meteo Historical Weather API (default best-match: ERA5 and ERA5-Land, with ECMWF IFS from 2017), hourly, one point for the city.

Downloads are cached in CACHE_DIR (default ./ttc_weather_cache) so repeat calls are fast.
Call tw.refresh() or pass refresh=True to pull fresh copies (the TTC files update monthly).
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

__version__ = "0.4.0"

CKAN = "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show"
METEO = "https://archive-api.open-meteo.com/v1/archive"
MODES = ("subway", "bus", "streetcar")
TZ = "America/Toronto"
LAT, LON = 43.6532, -79.3832          # downtown Toronto
DEFAULT_START = "2014-01-01"         # earliest year on the portal for all three modes
DELAY_OUTLIER_MIN = 600               # flagged in incidents, left out of panel totals
CACHE_DIR = Path(os.environ.get("TTC_WEATHER_CACHE", "ttc_weather_cache"))

HOURLY_VARS = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "precipitation",
               "rain", "snowfall", "snow_depth", "cloud_cover", "wind_speed_10m", "wind_gusts_10m",
               "weather_code"]
WEATHER_RENAME = {"temperature_2m": "temp_c", "apparent_temperature": "feels_like_c",
                  "relative_humidity_2m": "humidity_pct", "precipitation": "precip_mm",
                  "rain": "rain_mm", "snowfall": "snowfall_cm", "snow_depth": "snow_depth_m",
                  "cloud_cover": "cloud_pct", "wind_speed_10m": "wind_kmh",
                  "wind_gusts_10m": "gust_kmh"}
TTC_RENAME = {"Route": "line", "Line": "line", "Location": "location", "Station": "location",
              "Incident": "incident", "Code": "code", "Direction": "direction", "Bound": "direction",
              "Min Delay": "min_delay", "Min Gap": "min_gap", "Date": "date", "Time": "time",
              "Day": "day", "Vehicle": "vehicle", "Report Date": "date", "Delay": "min_delay",
              "Gap": "min_gap"}
COVID_START, COVID_END = "2020-03-17", "2021-12-31"   # Ontario emergency to end of 2021 (a convention)

# Harmonised cause groups. TTC codes start with a letter for the responsible area
# (E equipment, P plant/infrastructure, S security, T transportation/operations, M miscellaneous);
# pre-2025 bus/streetcar text categories are mapped to the same groups.
CAUSE_GROUP_BY_PREFIX = {"E": "equipment", "P": "infrastructure", "S": "security", "T": "operations",
                         "M": "other"}
CAUSE_GROUP_BY_CATEGORY = {
    "MECHANICAL": "equipment", "LATE ENTERING SERVICE - MECHANICAL": "equipment",
    "LATE LEAVING GARAGE - MECHANICAL": "equipment",
    "OPERATIONS - OPERATOR": "operations", "OPERATIONS": "operations", "COLLISION - TTC": "operations",
    "LATE LEAVING GARAGE": "operations", "LATE LEAVING GARAGE - OPERATOR": "operations",
    "LATE LEAVING GARAGE - MANAGEMENT": "operations", "LATE ENTERING SERVICE": "operations",
    "UTILIZED OFF ROUTE": "operations", "MANAGEMENT": "operations",
    "SECURITY": "security", "OVERHEAD - PANTOGRAPH": "infrastructure", "RAIL/SWITCHES": "infrastructure",
    "OVERHEAD": "infrastructure",
}
WEATHER_CODES = {"MFWEA", "MTWEA", "MUWEA", "PUTIS", "PUSIS", "MUFM"}


# ----------------------------------------------------------------------------- helpers
def _get(url, params=None, timeout=300, tries=8):
    """GET with backoff on rate limits (429) and transient server errors."""
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == tries - 1:
                raise
            time.sleep(min(60, 10 * (attempt + 1)))
            continue
        if r.status_code not in (429, 500, 502, 503, 504):
            r.raise_for_status()
            return r
        time.sleep(min(60, 10 * (attempt + 1)))
    r.raise_for_status()
    return r


def _cache(*parts) -> Path:
    p = CACHE_DIR.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def refresh():
    """Delete cached downloads so the next call pulls fresh data."""
    import shutil
    shutil.rmtree(CACHE_DIR, ignore_errors=True)


def _window(start, end):
    s = pd.Timestamp(start or DEFAULT_START).normalize()
    e = pd.Timestamp(end).normalize() if end else None
    return s, e


# ----------------------------------------------------------------------------- TTC
def _ttc_files(mode, first_year, refresh=False):
    meta = _get(CKAN, params={"id": f"ttc-{mode}-delay-data"}, timeout=60).json()
    files = {}
    for res in meta["result"]["resources"]:
        name = res["name"].strip()
        years = [int(y) for y in re.findall(r"(20\d{2})", name)]
        historic = bool(years) and "since" not in name.lower() and res["format"].upper() == "XLSX" \
            and max(years) >= first_year and min(years) <= 2024
        keep = historic or name.endswith("since 2025.csv") or name == "Code Descriptions.csv"
        if not keep:
            continue
        ext = ".csv" if res["format"].upper() == "CSV" else ".xlsx"
        fname = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        path = _cache("raw", f"{mode}__{fname}{'' if fname.endswith(ext) else ext}")
        live = "since 2025" in name  # the only file that still changes
        if refresh or not path.exists() or (live and time.time() - path.stat().st_mtime > 86400):
            path.write_bytes(_get(res["url"]).content)
        files[name] = path
    return files


def _read_table(p: Path) -> pd.DataFrame:
    """Read a TTC file; Excel files are converted to Parquet once, since openpyxl is slow and heavy."""
    if p.suffix == ".csv":
        return pd.read_csv(p)
    pq = p.with_suffix(".parquet")
    if pq.exists() and pq.stat().st_mtime >= p.stat().st_mtime:
        return pd.read_parquet(pq)
    sheets = []  # older years have one sheet per month, and headers vary between sheets
    for d in pd.read_excel(p, sheet_name=None).values():
        d = d.rename(columns=lambda c: str(c).strip()).drop(columns=["Incident ID"], errors="ignore")
        d = d.rename(columns=TTC_RENAME)
        d = d.loc[:, ~d.columns.duplicated()]
        sheets.append(d)
    d = pd.concat(sheets, ignore_index=True)
    d = d.astype({c: "string" for c in d.columns if d[c].dtype == object or c == "time"})
    d.to_parquet(pq, index=False)
    return d


def _subway_line(s):
    if s is None or pd.isna(s):
        return pd.NA
    parts = {p for p in re.split(r"[/&]", s.replace(" ", "")) if p}
    norm = set()
    for p in parts:
        if p.startswith("YU"):
            norm.add("1")
        elif p.startswith("BD") or "BLOOR" in p:
            norm.add("2")
        elif p.startswith("SRT"):
            norm.add("3")
        elif p.startswith("SH"):
            norm.add("4")
        else:
            norm.add("?")
    if norm == {"?"}:
        return "OTHER"
    return "MULTI" if len(norm) > 1 else "LINE " + norm.pop()


def delays(start=None, end=None, modes=MODES, refresh=False) -> pd.DataFrame:
    """Cleaned TTC delay incidents, one row each, local Toronto time."""
    s, e = _window(start, end)
    modes = [modes] if isinstance(modes, str) else list(modes)
    frames, codes = [], {}
    for mode in modes:
        for name, p in _ttc_files(mode, s.year, refresh).items():
            if name == "Code Descriptions.csv":
                cd = pd.read_csv(p)
                codes[mode] = dict(zip(cd["CODE"].str.strip().str.upper(), cd["DESCRIPTION"].str.strip()))
                continue
            d = _read_table(p)
            d = d.drop(columns=["_id"], errors="ignore").rename(columns=TTC_RENAME)
            d["mode"], d["source_file"] = mode, p.name
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    df["date"] = pd.to_datetime(df["date"].astype(str).str[:10], errors="coerce")
    # times arrive as "HH:MM", "HH:MM:SS" or "1900-01-01 HH:MM:SS"; take the first HH:MM
    hm = df["time"].astype(str).str.extract(r"(\d{1,2}):(\d{2})")
    df["datetime"] = df["date"] + pd.to_timedelta(pd.to_numeric(hm[0], errors="coerce") * 60
                                                  + pd.to_numeric(hm[1], errors="coerce"), unit="min")
    df = df[df["datetime"].notna() & (df["date"] >= s)]
    if e is not None:
        df = df[df["date"] <= e]

    for c in ["line", "location", "incident", "code", "direction"]:
        if c not in df:
            df[c] = pd.NA
        df[c] = df[c].astype("string").str.strip().str.upper().replace({"": pd.NA, "NAN": pd.NA})
    df["direction"] = df["direction"].where(df["direction"].isin(["N", "S", "E", "W", "B"]))

    is_sub = df["mode"] == "subway"
    df["route"] = pd.Series(pd.NA, index=df.index, dtype="string")
    df.loc[is_sub, "route"] = df.loc[is_sub, "line"].map(_subway_line)
    df.loc[~is_sub, "route"] = df.loc[~is_sub, "line"].str.extract(r"^(\d{1,3})\b")[0]

    # 2023-24 bus/streetcar give a category in "incident"; 2025+ and subway give a code
    desc = pd.Series([codes.get(m, {}).get(c) if isinstance(c, str) else None
                      for m, c in zip(df["mode"], df["code"])], index=df.index, dtype="string")
    df["cause_code"] = df["code"]
    df["cause"] = df["incident"].fillna(desc).fillna(df["code"])
    grp_code = df["code"].str[0].map(CAUSE_GROUP_BY_PREFIX)
    grp_cat = df["incident"].map(lambda x: CAUSE_GROUP_BY_CATEGORY.get(x, "other") if isinstance(x, str) else None)
    df["cause_group"] = grp_cat.where(df["incident"].notna(), grp_code).fillna("other")
    # subway uses codes throughout; bus/streetcar categories only line up from 2021
    df["cause_comparable"] = (df["mode"] == "subway") | (df["date"].dt.year >= 2021)
    df["cause_weather"] = df["code"].isin(WEATHER_CODES).fillna(False).astype(bool)

    df["min_delay"] = pd.to_numeric(df["min_delay"], errors="coerce")
    df["min_gap"] = pd.to_numeric(df["min_gap"], errors="coerce")
    df["delay_outlier"] = df["min_delay"] > DELAY_OUTLIER_MIN
    df["is_delay"] = df["min_delay"] > 0
    df["vehicle"] = pd.to_numeric(df["vehicle"], errors="coerce").astype("Int64")
    df = df.drop_duplicates(["mode", "datetime", "line", "location", "code", "incident",
                             "min_delay", "min_gap", "vehicle"])
    df["hour"] = df["datetime"].dt.floor("h")
    cols = ["mode", "datetime", "hour", "date", "route", "line", "location", "direction", "cause",
            "cause_code", "cause_group", "cause_comparable", "cause_weather", "min_delay", "min_gap", "is_delay", "delay_outlier", "vehicle", "source_file"]
    df = df[cols].sort_values(["datetime", "mode"]).reset_index(drop=True)
    for c in ["mode", "route", "line", "location", "direction", "cause", "cause_code", "cause_group",
              "source_file"]:
        df[c] = df[c].astype("category")  # far smaller in memory; behaves like text
    return df


# ----------------------------------------------------------------------------- weather
def _weather_chunk(s, e, refresh=False):
    path = _cache("raw", f"weather_{LAT}_{LON}_{s.date()}_{e.date()}.json")
    final = e < pd.Timestamp.now().normalize() - pd.Timedelta(days=10)
    if path.exists() and not refresh and final:
        return json.loads(path.read_text())
    j = _get(METEO, timeout=120, params={
        "latitude": LAT, "longitude": LON, "start_date": s.date().isoformat(),
        "end_date": e.date().isoformat(), "hourly": ",".join(HOURLY_VARS), "timezone": "GMT"}).json()
    if final:
        path.write_text(json.dumps(j))
    return j


def weather(start=None, end=None, refresh=False) -> pd.DataFrame:
    """Hourly Toronto weather in local wall-clock time, with derived flags."""
    s, e = _window(start, end)
    e = e if e is not None else pd.Timestamp.now().normalize() - pd.Timedelta(days=6)
    chunks = []
    for y in range(s.year, e.year + 1):  # one request per year, padded a day for UTC offsets
        cs = max(s, pd.Timestamp(f"{y}-01-01")) - pd.Timedelta(days=1)
        ce = min(e, pd.Timestamp(f"{y}-12-31")) + pd.Timedelta(days=1)
        ce = min(ce, pd.Timestamp.now().normalize() - pd.Timedelta(days=2))
        chunks.append(pd.DataFrame(_weather_chunk(cs, ce, refresh)["hourly"]))
    w = pd.concat(chunks).drop_duplicates("time")

    # UTC -> Toronto local. Fall-back hour appears twice (averaged); spring-forward hour is filled.
    w["hour"] = pd.to_datetime(w["time"]).dt.tz_localize("UTC").dt.tz_convert(TZ).dt.tz_localize(None)
    w = w.drop(columns="time").groupby("hour").agg(
        {**{c: "mean" for c in HOURLY_VARS if c != "weather_code"}, "weather_code": "max"})
    w = w.reindex(pd.date_range(s, e + pd.Timedelta(hours=23), freq="h", name="hour")).ffill(limit=2)
    w = w.rename(columns=WEATHER_RENAME)

    w["is_rain"] = w["rain_mm"] >= 0.1
    w["is_snow"] = w["snowfall_cm"] >= 0.1
    w["heavy_snow_hr"] = w["snowfall_cm"] >= 1.0
    w["freezing_rain"] = w["weather_code"].isin([56, 57, 66, 67])
    w["below_freezing"] = w["temp_c"] < 0
    w["extreme_cold"] = w["temp_c"] <= -15
    w["extreme_heat"] = w["temp_c"] >= 30
    w["high_wind"] = w["gust_kmh"] >= 60
    w["snow_on_ground"] = w["snow_depth_m"] >= 0.02
    w["snowfall_24h_cm"] = w["snowfall_cm"].rolling(24, min_periods=1).sum()
    w["precip_24h_mm"] = w["precip_mm"].rolling(24, min_periods=1).sum()
    return w.reset_index()


# ----------------------------------------------------------------------------- multi-point weather
# Extra grid points around the city: lake-effect snow and squalls often hit one part of Toronto
# and not another, which a single downtown point misses.
POINTS = {"downtown": (43.6532, -79.3832), "north_york": (43.7615, -79.4111),
          "scarborough": (43.7731, -79.2578), "etobicoke": (43.6205, -79.5132),
          "pearson": (43.6777, -79.6248)}
POINT_VARS = ["temperature_2m", "precipitation", "rain", "snowfall", "snow_depth", "wind_gusts_10m"]


def _points_frame(payload) -> pd.DataFrame:
    """Open-Meteo multi-location payload -> local-time hourly frame of citywide aggregates."""
    per = []
    for name, loc in zip(POINTS, payload if isinstance(payload, list) else [payload]):
        d = pd.DataFrame(loc["hourly"])
        d["hour"] = pd.to_datetime(d["time"]).dt.tz_localize("UTC").dt.tz_convert(TZ).dt.tz_localize(None)
        d = d.drop(columns="time").groupby("hour").mean()
        d["snow24"] = d["snowfall"].rolling(24, min_periods=1).sum()
        d["precip24"] = d["precipitation"].rolling(24, min_periods=1).sum()
        per.append(d.add_prefix(f"{name}__"))
    w = pd.concat(per, axis=1)
    def cols(v):
        return [f"{n}__{v}" for n in POINTS]
    out = pd.DataFrame(index=w.index)
    out["pts_snowfall_max_cm"] = w[cols("snowfall")].max(axis=1)
    out["pts_snowfall_24h_max_cm"] = w[cols("snow24")].max(axis=1)
    out["pts_snowfall_24h_spread_cm"] = w[cols("snow24")].max(axis=1) - w[cols("snow24")].min(axis=1)
    out["pts_precip_max_mm"] = w[cols("precipitation")].max(axis=1)
    out["pts_precip_24h_max_mm"] = w[cols("precip24")].max(axis=1)
    out["pts_rain_max_mm"] = w[cols("rain")].max(axis=1)
    out["pts_temp_min_c"] = w[cols("temperature_2m")].min(axis=1)
    out["pts_gust_max_kmh"] = w[cols("wind_gusts_10m")].max(axis=1)
    out["pts_snow_depth_max_m"] = w[cols("snow_depth")].max(axis=1)
    return out


def weather_points(start=None, end=None, refresh=False) -> pd.DataFrame:
    """Hourly citywide aggregates over POINTS (max snowfall, min temperature, ...), local time."""
    s, e = _window(start, end)
    e = e if e is not None else pd.Timestamp.now().normalize() - pd.Timedelta(days=6)
    lats = ",".join(str(v[0]) for v in POINTS.values())
    lons = ",".join(str(v[1]) for v in POINTS.values())
    chunks = []
    for y in range(s.year, e.year + 1):
        cs = max(s, pd.Timestamp(f"{y}-01-01")) - pd.Timedelta(days=1)
        ce = min(min(e, pd.Timestamp(f"{y}-12-31")) + pd.Timedelta(days=1),
                 pd.Timestamp.now().normalize() - pd.Timedelta(days=2))
        path = _cache("raw", f"points_{len(POINTS)}_{cs.date()}_{ce.date()}.json")
        final = ce < pd.Timestamp.now().normalize() - pd.Timedelta(days=10)
        if path.exists() and not refresh and final:
            j = json.loads(path.read_text())
        else:
            j = _get(METEO, timeout=180, params={
                "latitude": lats, "longitude": lons, "start_date": cs.date().isoformat(),
                "end_date": ce.date().isoformat(), "hourly": ",".join(POINT_VARS), "timezone": "GMT"}).json()
            if final:
                path.write_text(json.dumps(j))
        chunks.append(_points_frame(j))
    w = pd.concat(chunks)
    w = w[~w.index.duplicated()].sort_index()
    w = w.reindex(pd.date_range(s, e + pd.Timedelta(hours=23), freq="h", name="hour")).ffill(limit=2)
    return w.reset_index()


# ----------------------------------------------------------------------------- merges
def _hourly(inc, w, modes):
    ok = inc[~inc["delay_outlier"]]
    agg = ok.groupby(["mode", "hour"]).agg(
        n_incidents=("min_delay", "size"), n_delays=("is_delay", "sum"),
        delay_min_total=("min_delay", "sum"), delay_min_max=("min_delay", "max"),
        gap_min_total=("min_gap", "sum"), n_weather_cause=("cause_weather", "sum"))
    grid = pd.MultiIndex.from_product([list(modes), w["hour"]], names=["mode", "hour"])
    h = agg.reindex(grid, fill_value=0).reset_index()
    h["delay_min_mean"] = (h["delay_min_total"] / h["n_delays"]).where(h["n_delays"] > 0)
    h["n_outliers_excluded"] = (inc[inc["delay_outlier"]].groupby(["mode", "hour"]).size()
                                .reindex(grid, fill_value=0).values)
    h = h.merge(w, on="hour", how="left")
    h["date"] = h["hour"].dt.normalize()
    h["hour_of_day"] = h["hour"].dt.hour
    h["dow"] = h["hour"].dt.dayofweek
    h["month"] = h["hour"].dt.month
    h["is_weekend"] = h["dow"] >= 5
    h["covid_period"] = h["date"].between(pd.Timestamp(COVID_START), pd.Timestamp(COVID_END))
    return h


def _daily(h, w):
    wd = w.assign(date=w["hour"].dt.normalize()).groupby("date").agg(
        temp_mean_c=("temp_c", "mean"), temp_min_c=("temp_c", "min"), temp_max_c=("temp_c", "max"),
        precip_mm=("precip_mm", "sum"), rain_mm=("rain_mm", "sum"),
        snowfall_cm=("snowfall_cm", "sum"), snow_depth_m=("snow_depth_m", "max"),
        gust_max_kmh=("gust_kmh", "max"), wind_mean_kmh=("wind_kmh", "mean"),
        freezing_rain_hours=("freezing_rain", "sum"))
    d = (h.groupby(["mode", "date"])[["n_incidents", "n_delays", "delay_min_total", "gap_min_total",
                                      "n_outliers_excluded", "n_weather_cause"]].sum().reset_index()
         .merge(wd.reset_index(), on="date", how="left"))
    d["dow"] = d["date"].dt.dayofweek
    d["month"] = d["date"].dt.month
    d["is_weekend"] = d["dow"] >= 5
    d["covid_period"] = d["date"].between(pd.Timestamp(COVID_START), pd.Timestamp(COVID_END))
    return d


def load(level="hourly", start=None, end=None, modes=MODES, refresh=False) -> pd.DataFrame:
    """
    Merged TTC + weather data.

    level: "incidents" (one row per delay, with its hour's weather),
           "hourly" (mode x hour, zero-incident hours included), or "daily" (mode x day).
    start, end: "YYYY-MM-DD". Defaults: 2023-01-01 to the last day in the TTC data.
    modes: any of "subway", "bus", "streetcar".
    """
    modes = [modes] if isinstance(modes, str) else list(modes)
    inc = delays(start, end, modes, refresh)
    s, e = _window(start, end)
    e = e if e is not None else inc["date"].max()
    w = weather(s, e, refresh)
    if level in ("incident", "incidents"):
        return inc.merge(w, on="hour", how="left", validate="many_to_one")
    h = _hourly(inc, w, modes)
    if level == "hourly":
        return h
    if level == "daily":
        return _daily(h, w)
    raise ValueError("level must be 'incidents', 'hourly' or 'daily'")


def export(folder="ttc_weather_data", start=None, end=None, modes=MODES, refresh=False):
    """Write all four tables as CSV and Parquet to a folder (e.g. on Google Drive)."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    modes = [modes] if isinstance(modes, str) else list(modes)
    inc = delays(start, end, modes, refresh)
    s, e = _window(start, end)
    e = e if e is not None else inc["date"].max()
    w = weather(s, e, refresh)
    h = _hourly(inc, w, modes)
    tables = {"incidents_weather": inc.merge(w, on="hour", how="left"), "hourly_panel": h,
              "daily_panel": _daily(h, w), "weather_hourly": w}
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "metadata.json").write_text(json.dumps({
        "start": str(s.date()), "end": str(e.date()), "modes": modes, "lat": LAT, "lon": LON,
        "delay_outlier_min": DELAY_OUTLIER_MIN, "version": __version__,
        "built_at": pd.Timestamp.now(tz=TZ).isoformat()}, indent=2))
    return {k: len(v) for k, v in tables.items()}
