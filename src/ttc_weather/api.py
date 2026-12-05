"""
REST API over the merged TTC delay + Toronto weather data.

Run:            uvicorn ttc_weather.api:app        (after pip install "ttc-weather[api]")
Docs:           http://127.0.0.1:8000/docs

Endpoints (all GET, all accept ?start=YYYY-MM-DD&end=YYYY-MM-DD&mode=bus&format=json|csv):
  /incidents   one row per delay incident with the weather of its hour (default: latest year)
  /hourly      mode x hour panel (zero-incident hours included) with weather (default: latest year)
  /daily       mode x day panel with daily weather
  /weather     hourly weather only
  /summary     delay minutes per day by snowfall and temperature bucket
  /refresh     POST: re-pull the source data now (otherwise it reloads every REFRESH_HOURS)

Prediction (for apps):
  /predict          GET one hour, or POST up to 168 items; weather from the forecast if not supplied
  /predict/next24   GET the next 24 hours for a mode (and route)
  /routes           GET routes known to the model, with their typical delays
  /model            GET model metadata and holdout metrics
"""
from __future__ import annotations

import io
import os
import sys
import threading
import time
from pathlib import Path

import pandas as pd
from datetime import datetime as dt
from typing import List, Literal, Optional

from fastapi import Body, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse

import ttc_weather.core as tw  # noqa: E402
from ttc_weather import predict as P  # noqa: E402

REFRESH_HOURS = float(os.environ.get("REFRESH_HOURS", "6"))
MAX_ROWS = int(os.environ.get("MAX_ROWS", "150000"))

app = FastAPI(title="TTC delays x Toronto weather", version=tw.__version__,
              description="Cleaned TTC subway/bus/streetcar delay logs merged with hourly weather. "
                          "Data: City of Toronto Open Data (Open Government Licence - Toronto) and "
                          "Open-Meteo (CC BY 4.0).")
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"])

_state: dict = {"tables": None, "built": 0.0}
_lock = threading.Lock()

DATA_URL = os.environ.get(
    "DATA_URL", "https://github.com/mosesdorri-gif/ttc-weather-research/releases/download/data-latest")
FILES = {"incidents": "incidents_weather", "hourly": "hourly_panel"}


def _build():
    """
    Daily and weather tables are small and kept in memory. Hourly and incident tables (2014+) are
    too big for a small instance, so they are read one year at a time from the release on request.
    Without a release (DATA_URL empty or unreachable) everything is built from the sources and kept
    in memory.
    """
    if DATA_URL:
        try:
            return {"daily": pd.read_parquet(f"{DATA_URL}/daily_panel.parquet"),
                    "weather": pd.read_parquet(f"{DATA_URL}/weather_hourly.parquet")}
        except Exception as e:  # noqa: BLE001
            print(f"could not load prebuilt data from {DATA_URL} ({e}); building from sources")
    inc = tw.delays()
    w = tw.weather(tw.DEFAULT_START, inc["date"].max())
    h = tw._hourly(inc, w, tw.MODES)
    return {"incidents": inc.merge(w, on="hour", how="left"), "hourly": h,
            "daily": tw._daily(h, w), "weather": w}


def tables(force=False):
    with _lock:
        stale = time.time() - _state["built"] > REFRESH_HOURS * 3600
        if force or _state["tables"] is None or stale:
            _state["tables"] = _build()
            _state["built"] = time.time()
        return _state["tables"]


def _modes(mode):
    if not mode:
        return None
    modes = [m.strip().lower() for m in mode.split(",")]
    bad = set(modes) - set(tw.MODES)
    if bad:
        raise HTTPException(400, f"unknown mode(s) {sorted(bad)}; use {list(tw.MODES)}")
    return modes


def _year_table(kind, year, mode=None):
    """One year of a big table. Read fresh each time (files are a few MB) so memory stays flat."""
    t = tables()
    if kind in t:  # built locally: everything is in memory
        col = "datetime" if kind == "incidents" else "hour"
        return t[kind][t[kind][col].dt.year == year]
    modes = _modes(mode)
    return pd.read_parquet(f"{DATA_URL}/{FILES[kind]}_{year}.parquet",
                           filters=[("mode", "in", modes)] if modes else None)


def _years(start, end):
    """Years a request covers. With no start, default to the latest year (these tables are big)."""
    last = tables()["daily"]["date"].max()
    e = pd.Timestamp(end) if end else last
    s = pd.Timestamp(start) if start else pd.Timestamp(year=e.year, month=1, day=1)
    if s > e:
        raise HTTPException(400, "start is after end")
    first = tables()["daily"]["date"].min().year
    return [y for y in range(max(s.year, first), min(e.year, last.year) + 1)], s, e


def _filter(df, start, end, mode, time_col):
    if start is not None:
        df = df[df[time_col] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df[time_col] < pd.Timestamp(end) + pd.Timedelta(days=1)]
    modes = _modes(mode)
    if modes and "mode" in df:
        df = df[df["mode"].astype(str).isin(modes)]
    return df


def _expected_rows(kind, s, e, mode):
    """Row count a request will return, from the small daily table, before loading anything big."""
    d = _filter(tables()["daily"], s, e, mode, "date")
    if kind == "hourly":
        return len(d) * 24
    return int(d["n_incidents"].sum() + d["n_outliers_excluded"].sum())


def _big(kind, start, end, mode, time_col):
    years, s, e = _years(start, end)
    if not years:
        return pd.DataFrame()
    n = _expected_rows(kind, s, e, mode)
    if n > MAX_ROWS:
        raise HTTPException(413, f"about {n:,} rows; narrow the date range or mode (limit {MAX_ROWS:,}), "
                                 "or download the per-year files listed at /years")
    parts = [_filter(_year_table(kind, y, mode), s, e, mode, time_col) for y in years]
    return pd.concat(parts, ignore_index=True)


def _respond(df, fmt, chunk=5000):
    """Stream the response in chunks so a large result never sits in memory as one big string."""
    if len(df) > MAX_ROWS:
        raise HTTPException(413, f"{len(df):,} rows; narrow the date range or mode (limit {MAX_ROWS:,})")
    if fmt == "csv":
        def gen():
            for i in range(0, max(len(df), 1), chunk):
                yield df.iloc[i:i + chunk].to_csv(index=False, header=(i == 0))
        return StreamingResponse(gen(), media_type="text/csv")

    def gen_json():
        yield "["
        for i in range(0, len(df), chunk):
            body = df.iloc[i:i + chunk].to_json(orient="records", date_format="iso")[1:-1]
            yield ("," if i else "") + body
        yield "]"
    return StreamingResponse(gen_json(), media_type="application/json")


Start = Query(None, description="first day, YYYY-MM-DD")
End = Query(None, description="last day, YYYY-MM-DD")
Mode = Query(None, description="subway, bus, streetcar (comma-separated)")
Fmt = Query("json", pattern="^(json|csv)$")


@app.get("/health")
def health():
    return {"ok": True, "loaded": _state["tables"] is not None,
            "model_loaded": _model.get("m") is not None, "forecast": P.forecast_status}


@app.get("/")
def root():
    t = tables()
    return {"tables_in_memory": {k: len(v) for k, v in t.items() if not k.startswith("_")},
            "period": [str(t["weather"]["hour"].min().date()), str(t["weather"]["hour"].max().date())],
            "built_at": pd.Timestamp(_state["built"], unit="s", tz="UTC").tz_convert(tw.TZ).isoformat(),
            "docs": "/docs"}


@app.get("/incidents")
def incidents(start: str | None = Start, end: str | None = End, mode: str | None = Mode, format: str = Fmt):
    return _respond(_big("incidents", start, end, mode, "datetime"), format)


@app.get("/hourly")
def hourly(start: str | None = Start, end: str | None = End, mode: str | None = Mode, format: str = Fmt):
    return _respond(_big("hourly", start, end, mode, "hour"), format)


@app.get("/daily")
def daily(start: str | None = Start, end: str | None = End, mode: str | None = Mode, format: str = Fmt):
    return _respond(_filter(tables()["daily"], start, end, mode, "date"), format)


@app.get("/weather")
def weather(start: str | None = Start, end: str | None = End, format: str = Fmt):
    return _respond(_filter(tables()["weather"], start, end, None, "hour"), format)


@app.get("/summary")
def summary(start: str | None = Start, end: str | None = End, mode: str | None = Mode):
    d = _filter(tables()["daily"], start, end, mode, "date").copy()
    d["snowfall_bucket_cm"] = pd.cut(d["snowfall_cm"], [-0.01, 0, 2, 5, 10, 100],
                                     labels=["0", "0-2", "2-5", "5-10", "10+"])
    d["temp_bucket_c"] = pd.cut(d["temp_mean_c"], [-40, -15, -5, 0, 5, 15, 25, 40],
                                labels=["<=-15", "-15..-5", "-5..0", "0..5", "5..15", "15..25", "25+"])
    out = {}
    for col in ["snowfall_bucket_cm", "temp_bucket_c"]:
        g = d.groupby(["mode", col], observed=True, sort=True).agg(days=("date", "size"),
                                         mean_delay_min_per_day=("delay_min_total", "mean"),
                                         mean_incidents_per_day=("n_incidents", "mean")).round(1)
        g = g.reset_index()
        g[col] = g[col].astype(str)  # rows stay in bucket order, coldest/driest first
        out[col] = g.to_dict(orient="records")
    return out


@app.post("/refresh")
def refresh():
    """Reload the data tables and the prediction model from the release now."""
    _model["m"] = None
    t = tables(force=True)
    return {k: len(v) for k, v in t.items() if not k.startswith("_")}


@app.get("/years")
def years():
    """Years available, and the per-year Parquet files behind /hourly and /incidents."""
    d = tables()["daily"]["date"]
    ys = list(range(d.min().year, d.max().year + 1))
    return {"years": ys, "files": {k: [f"{DATA_URL}/{v}_{y}.parquet" for y in ys] for k, v in FILES.items()}
            if DATA_URL else {}}



# ============================================================================ prediction
MODEL_URL = os.environ.get("MODEL_URL", DATA_URL)
_model: dict = {"m": None, "loaded": 0.0}


def model() -> "P.Model":
    with _lock:
        if _model["m"] is None or time.time() - _model["loaded"] > REFRESH_HOURS * 3600:
            if not MODEL_URL:
                raise HTTPException(503, "no model configured (set MODEL_URL)")
            try:
                _model["m"] = P.Model.load(MODEL_URL)
                _model["loaded"] = time.time()
            except Exception as e:  # noqa: BLE001
                if _model["m"] is None:
                    raise HTTPException(503, f"model not available: {e}")
        return _model["m"]


class Weather(BaseModel):
    """Any subset; fields left out take the typical value for that month and hour. Units match /weather."""
    temp_c: Optional[float] = Field(None, examples=[-6.0])
    feels_like_c: Optional[float] = None
    humidity_pct: Optional[float] = None
    precip_mm: Optional[float] = Field(None, description="precipitation in the hour")
    rain_mm: Optional[float] = None
    snowfall_cm: Optional[float] = Field(None, examples=[2.5], description="snowfall in the hour")
    snow_depth_m: Optional[float] = None
    wind_kmh: Optional[float] = None
    gust_kmh: Optional[float] = None
    snowfall_24h_cm: Optional[float] = Field(None, description="snowfall over the previous 24 h")
    precip_24h_mm: Optional[float] = None


class PredictItem(BaseModel):
    mode: Literal["subway", "bus", "streetcar"]
    route: Optional[str] = Field(None, description="bus/streetcar route number (e.g. 504) or subway line (1, 2, 4)",
                                 examples=["504"])
    datetime: dt = Field(..., description="Toronto local time, or any ISO time with an offset",
                         examples=["2026-12-07T08:00:00"])
    weather: Optional[Weather] = Field(None, description="omit to use the Open-Meteo forecast")


class PredictRequest(BaseModel):
    items: List[PredictItem] = Field(..., min_length=1, max_length=168)


class RoutePrediction(BaseModel):
    route: str
    model: Literal["line", "share_of_mode"] = Field(
        ..., description="'line': the per-line model (subway lines, busiest streetcar and bus routes); "
                         "'share_of_mode': the mode-wide prediction times the route's share of the mode's delays")
    expected_incidents: Optional[float] = Field(None, description="expected logged incidents on this route in the hour (share-based)")
    expected_delays: float = Field(..., description="expected incidents that delay service on this route in the hour")
    probability_of_delay: float = Field(..., description="chance of at least one incident that delays service on this route in the hour")
    interval_80: Optional[List[int]] = Field(None, description="10th to 90th percentile of the delay count in the hour")
    typical_expected_delays: Optional[float] = Field(None, description="the same hour with typical weather")
    weather_impact_ratio: Optional[float] = Field(None, description="expected / typical delays on this route")
    typical_delay_if_delayed_min: float
    p90_delay_if_delayed_min: float
    downtown_game_nearby: Optional[bool] = Field(None, description="a Leafs, Raptors or Blue Jays home game starts within 2 h before to 4 h after")
    active_alerts: Optional[List[dict]] = Field(None, description="live TTC service alerts on this route (only for hours within 2 h of now)")


class Prediction(BaseModel):
    mode: str
    hour: str
    expected_incidents: float = Field(..., description="system-wide logged delay incidents for the mode in the hour")
    expected_delays: Optional[float] = Field(None, description="of those, incidents that actually delayed service (delay > 0 min)")
    expected_delay_minutes: float = Field(..., description="system-wide delay minutes for the mode in the hour")
    typical_incidents: float = Field(..., description="the same hour with typical weather for that month and time of day")
    typical_delay_minutes: float
    weather_impact_ratio: float = Field(..., description="expected / typical delay minutes")
    risk_level: Literal["low", "normal", "elevated", "high"]
    weather_source: Literal["supplied", "observed", "forecast", "typical"] = Field(
        ..., description="'typical' means the forecast was unavailable and typical weather for that month and hour was used")
    intervals_80: Optional[dict] = Field(None, description="80% prediction intervals [low, high] for incidents, delays and delay minutes (split conformal, calibrated on the holdout year)")
    weather: dict
    route: Optional[RoutePrediction] = None


class PredictResponse(BaseModel):
    model: dict
    predictions: List[Prediction]
    route_total: Optional[dict] = Field(None, description="for several hours on one modelled line: total expected delays with an 80% interval")


def _run(items):
    m = model()
    try:
        preds = P.predict(m, items, weather_history=tables().get("weather"), clim=_clim())
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'\""))
    except (ValueError, LookupError) as e:
        raise HTTPException(422, str(e))
    except requests_exc() as e:
        raise HTTPException(503, f"weather forecast unavailable: {e}")
    info = {"trained_on": [m.meta.get("train_start"), m.meta.get("data_through")],
            "holdout_year": m.meta.get("test_year"), "features": len(m.meta["features"]),
            "line_model": None if not m.line_meta else {
                "lines": len(m.line_meta["lines"]), "feature_set": m.line_meta["served_feature_set"],
                "trained_on": [m.line_meta["train_start"], m.line_meta["data_through"]]}}
    return {"model": info, "predictions": preds, "route_total": P.window_total(m, preds) if len(preds) > 1 else None}


def _clim():
    t = tables()
    if t.get("_clim") is None:
        t["_clim"] = P.climatology(t["weather"])
    return t["_clim"]


def requests_exc():
    import requests
    return requests.RequestException


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict_post(req: PredictRequest = Body(..., examples=[{"items": [
        {"mode": "streetcar", "route": "504", "datetime": "2026-12-07T08:00:00"},
        {"mode": "bus", "datetime": "2026-12-07T17:00:00",
         "weather": {"temp_c": -8, "snowfall_cm": 2.0, "snowfall_24h_cm": 12}}]}])):
    """Predict delays for up to 168 (mode, route, hour) items in one call."""
    return _run([i.model_dump(mode="json") | {"weather": i.weather.model_dump() if i.weather else None}
                 for i in req.items])


@app.get("/predict", response_model=PredictResponse, tags=["prediction"])
def predict_get(mode: Literal["subway", "bus", "streetcar"],
                route: Optional[str] = Query(None, description="e.g. 504, or 1 for Line 1"),
                datetime: Optional[str] = Query(None, description="Toronto local time; default: the current hour")):
    """Predict delays for one hour, using forecast weather."""
    when = datetime or pd.Timestamp.now(tz=tw.TZ).tz_localize(None).floor("h").isoformat()
    return _run([{"mode": mode, "route": route, "datetime": when}])


@app.get("/predict/next24", response_model=PredictResponse, tags=["prediction"])
def predict_next24(mode: Literal["subway", "bus", "streetcar"], route: Optional[str] = None):
    """Hour-by-hour predictions for the next 24 hours, using forecast weather."""
    now = pd.Timestamp.now(tz=tw.TZ).tz_localize(None).floor("h")
    return _run([{"mode": mode, "route": route, "datetime": (now + pd.Timedelta(hours=k)).isoformat()}
                 for k in range(24)])


@app.get("/routes", tags=["prediction"])
def routes(mode: Optional[Literal["subway", "bus", "streetcar"]] = None):
    """Routes the model knows. `line_model: true` routes get their own per-line prediction; the rest
    use their share of the mode's delays."""
    m = model()
    r = m.routes.copy()
    covered = set(m.line_ids)
    r["line_model"] = [(a, b) in covered for a, b in zip(r["mode"], r["route"])]
    if mode:
        r = r[r["mode"] == mode]
    return r.sort_values(["mode", "line_model", "incidents"], ascending=[True, False, False]).to_dict(orient="records")


@app.get("/model", tags=["prediction"])
def model_info():
    """Model metadata: features, hyperparameters, holdout metrics against simple baselines, and the
    per-line model's ablation (which inputs help) and interval coverage."""
    m = model()
    return m.meta | {"line_model": m.line_meta}
