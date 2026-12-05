"""
Delay prediction for the /predict endpoint.

Given a mode (and optionally a route), an hour, and the weather, return the expected number of
delay incidents and delay minutes in that hour, how that compares with an ordinary-weather hour,
and route-level figures. Weather can be supplied by the caller; if not, it comes from the
Open-Meteo forecast (up to 16 days ahead, or recent past) or from the observed history.
"""
from __future__ import annotations

import io
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import features as F
from . import lines as L
from .core import LAT, LON, TZ, HOURLY_VARS, WEATHER_RENAME, _get

FORECAST = "https://api.open-meteo.com/v1/forecast"
FORECAST_DAYS_AHEAD = 16
FORECAST_DAYS_BACK = 92
TARGETS = ("n_incidents", "n_delays", "delay_min_total")


@dataclass
class Model:
    boosters: dict
    meta: dict
    routes: pd.DataFrame
    line_booster: object = None   # pooled per-line model (scripts/train_lines.py), optional
    line_meta: dict | None = None
    events: pd.DataFrame | None = None
    points_history: pd.DataFrame | None = None

    @classmethod
    def load(cls, source: str) -> "Model":
        """source: a local folder or a URL prefix holding the files written by train_model.py."""
        import xgboost as xgb

        def read(name, binary=False):
            if source.startswith("http"):
                r = _get(f"{source}/{name}", timeout=120)
                return r.content if binary else r.text
            p = Path(source) / name
            return p.read_bytes() if binary else p.read_text()

        boosters = {}
        for t in TARGETS:
            b = xgb.Booster()
            for ext in ("ubj", "json"):  # UBJSON is smaller and faster to load
                try:
                    b.load_model(bytearray(read(f"model_{t}.{ext}", binary=True)))
                    boosters[t] = b
                    break
                except Exception:  # noqa: BLE001
                    continue
        if "n_incidents" not in boosters or "delay_min_total" not in boosters:
            raise FileNotFoundError(f"model files not found at {source}")
        meta = json.loads(read("model_meta.json"))
        routes = pd.read_csv(io.StringIO(read("route_stats.csv")), dtype={"route": str, "mode": str})
        m = cls(boosters, meta, routes)
        try:  # the per-line model and its inputs are optional: without them routes use shares
            lb = xgb.Booster()
            lb.load_model(bytearray(read("model_lines.ubj", binary=True)))
            m.line_booster, m.line_meta = lb, json.loads(read("lines_meta.json"))
        except Exception:  # noqa: BLE001
            pass
        if m.line_booster is not None:
            feats = set(m.line_meta["features"])
            for attr, name, cols in (("events", "events.parquet", L.EVENTS),
                                     ("points_history", "weather_points.parquet", L.POINTS)):
                if attr == "points_history" and not feats & set(cols):
                    continue  # the served feature set does not use them: save memory
                try:
                    setattr(m, attr, pd.read_parquet(io.BytesIO(read(name, binary=True))))
                except Exception:  # noqa: BLE001
                    pass
        return m

    @property
    def line_ids(self) -> dict:
        if not self.line_meta:
            return {}
        return {(x["mode"], x["route"]): x for x in self.line_meta["lines"]}

    def predict_lines(self, df: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb
        lines = [x["line_id"] for x in self.line_meta["lines"]]
        X = L.build(df, lines)[self.line_meta["features"]]
        return self.line_booster.predict(xgb.DMatrix(X, enable_categorical=True))

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        import xgboost as xgb
        X = F.build(df)[self.meta["features"]]
        out = pd.DataFrame(index=df.index)
        d = xgb.DMatrix(X)
        for t, b in self.boosters.items():
            out[t] = b.predict(d)
        return out


# ----------------------------------------------------------------------------- weather
def _to_local_frame(hourly: dict) -> pd.DataFrame:
    w = pd.DataFrame(hourly)
    w["hour"] = pd.to_datetime(w["time"]).dt.tz_localize("UTC").dt.tz_convert(TZ).dt.tz_localize(None)
    w = w.drop(columns="time").groupby("hour").mean(numeric_only=True).rename(columns=WEATHER_RENAME)
    w["snowfall_24h_cm"] = w["snowfall_cm"].rolling(24, min_periods=1).sum()
    w["precip_24h_mm"] = w["precip_mm"].rolling(24, min_periods=1).sum()
    return w


FORECAST_CACHE_SECONDS = int(os.environ.get("FORECAST_CACHE_SECONDS", "1800"))
FORECAST_FILE_URL = os.environ.get(
    "FORECAST_FILE_URL",
    "https://github.com/mosesdorri-gif/ttc-weather-research/releases/download/data-latest/forecast_hourly.parquet")
_forecast_cache: dict = {}
forecast_status: dict = {"ok": None, "error": None, "at": None, "seconds": None}


def forecast_weather(hours: pd.Series, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Open-Meteo forecast (and recent past) for the requested local hours. One call covers the whole
    16-day window, so it is cached for FORECAST_CACHE_SECONDS and shared by every request; this
    keeps the API well inside Open-Meteo's free rate limit. Fails fast rather than retrying for
    minutes, so callers can fall back to typical weather.
    """
    import time as _t
    now = now or pd.Timestamp.now(tz=TZ).tz_localize(None)
    need_back = int(min(FORECAST_DAYS_BACK, max(1, (now - hours.min()).days + 2)))
    back = 7 if need_back <= 7 else FORECAST_DAYS_BACK
    hit = _forecast_cache.get(back)
    if hit and _t.time() - hit[0] < FORECAST_CACHE_SECONDS:
        return hit[1]
    # 1) the hourly forecast file published to the release by .github/workflows/forecast.yml
    if FORECAST_FILE_URL:
        try:
            f = pd.read_parquet(FORECAST_FILE_URL)
            age_h = (now - pd.Timestamp(f["fetched_at"].iloc[0])).total_seconds() / 3600
            if age_h <= 6:
                frame = f.drop(columns="fetched_at").set_index("hour")
                _forecast_cache[back] = (_t.time(), frame)
                forecast_status.update(ok=True, error=None, source="release file",
                                       at=pd.Timestamp.now(tz=TZ).isoformat(), seconds=None,
                                       fetched_at=str(f["fetched_at"].iloc[0]))
                if hours.min() >= frame.index.min():
                    return frame
        except Exception as e:  # noqa: BLE001
            forecast_status.update(file_error=f"{type(e).__name__}: {e}"[:200])
    # 2) Open-Meteo directly
    t0 = _t.time()
    try:
        j = _get(FORECAST, timeout=20, tries=2, params={
            "latitude": LAT, "longitude": LON, "hourly": ",".join(HOURLY_VARS), "timezone": "GMT",
            "past_days": back, "forecast_days": FORECAST_DAYS_AHEAD}).json()
    except Exception as e:  # noqa: BLE001
        forecast_status.update(ok=False, error=f"{type(e).__name__}: {e}"[:300],
                               at=pd.Timestamp.now(tz=TZ).isoformat(), seconds=round(_t.time() - t0, 1))
        raise
    forecast_status.update(ok=True, error=None, source="open-meteo",
                           at=pd.Timestamp.now(tz=TZ).isoformat(), seconds=round(_t.time() - t0, 1))
    frame = _to_local_frame(j["hourly"])
    _forecast_cache[back] = (_t.time(), frame)
    return frame


# ----------------------------------------------------------------------------- routes
def normalize_route(mode: str, route: str | None) -> str | None:
    if route is None or str(route).strip() == "":
        return None
    r = str(route).strip().upper()
    if mode == "subway":
        digits = "".join(ch for ch in r if ch.isdigit())
        return f"LINE {digits}" if digits else r
    digits = ""
    for ch in r:
        if ch.isdigit():
            digits += ch
        else:
            break
    return digits or r


# ----------------------------------------------------------------------------- per-line helpers
FORECAST_POINTS_URL = os.environ.get(
    "FORECAST_POINTS_URL",
    "https://github.com/mosesdorri-gif/ttc-weather-research/releases/download/data-latest/forecast_points.parquet")
ALERTS_URL = os.environ.get("ALERTS_URL", "https://alerts.ttc.ca/api/alerts/live-alerts")
_points_cache: dict = {}
_alerts_cache: dict = {}


def _forecast_points() -> pd.DataFrame | None:
    import time as _t
    hit = _points_cache.get("f")
    if hit and _t.time() - hit[0] < FORECAST_CACHE_SECONDS:
        return hit[1]
    try:
        f = pd.read_parquet(FORECAST_POINTS_URL).drop(columns="fetched_at", errors="ignore").set_index("hour")
    except Exception:  # noqa: BLE001
        f = None
    _points_cache["f"] = (_t.time(), f)
    return f


def active_alerts(mode: str, route: str) -> list | None:
    """Live TTC service alerts for a line (informational; TTC keeps no alert history to learn from)."""
    import time as _t
    hit = _alerts_cache.get("a")
    if not hit or _t.time() - hit[0] > 300:
        try:
            r = requests.get(ALERTS_URL, timeout=8, headers={"User-Agent": "ttc-weather-api"})
            r.raise_for_status()
            hit = (_t.time(), r.json().get("routes", []))
        except Exception:  # noqa: BLE001
            hit = (_t.time(), None)
        _alerts_cache["a"] = hit
    if hit[1] is None:
        return None
    rtype = {"subway": "Subway", "bus": "Bus", "streetcar": "Streetcar"}[mode]
    want = route.replace("LINE ", "") if mode == "subway" else route
    return [{"effect": a.get("effect"), "severity": a.get("severity"), "title": a.get("title")}
            for a in hit[1] if str(a.get("route")) == want and a.get("routeType") == rtype]


def poisson_interval(mu: float, lo_q: float = 0.1, hi_q: float = 0.9) -> list[int]:
    """10th and 90th percentiles of a Poisson count with mean mu."""
    out, cdf, k, pk = [], 0.0, 0, math.exp(-mu)
    for q in (lo_q, hi_q):
        while cdf + pk < q - 1e-12:
            cdf += pk
            k += 1
            pk = pk * mu / k
        out.append(k)
    return out


def _derived_lags(w: dict) -> dict:
    """Recent-hours weather when only the hour and the 24 h totals are known: spread the rest of
    the 24 h total evenly over the previous 23 hours."""
    rest_s = max(0.0, (w.get("snowfall_24h_cm") or 0) - (w.get("snowfall_cm") or 0))
    rest_p = max(0.0, (w.get("precip_24h_mm") or 0) - (w.get("precip_mm") or 0))
    warm = (w.get("temp_c") if w.get("temp_c") is not None else 0) > 0
    return {"snowfall_cm_lag1_3": rest_s * 3 / 23, "snowfall_cm_lag4_12": rest_s * 9 / 23,
            "rain_mm_lag1_3": rest_p * 3 / 23 if warm else 0.0}


def _points_from_downtown(w: dict) -> dict:
    return {"pts_snowfall_max_cm": w.get("snowfall_cm"), "pts_snowfall_24h_max_cm": w.get("snowfall_24h_cm"),
            "pts_snowfall_24h_spread_cm": 0.0, "pts_precip_max_mm": w.get("precip_mm"),
            "pts_temp_min_c": w.get("temp_c"), "pts_gust_max_kmh": w.get("gust_kmh")}


def window_total(model: "Model", results: list[dict]) -> dict | None:
    """Total expected delays on one line over the requested hours, with a conformal 80% interval."""
    rs = [r["route"] for r in results if r.get("route")]
    if not rs or len(rs) != len(results) or len({(r["route"], m["mode"]) for r, m in zip(rs, results)}) != 1 \
            or rs[0].get("model") != "line" or not model.line_meta:
        return None
    mode = results[0]["mode"]
    p = sum(r["expected_delays"] for r in rs)
    q = model.line_meta["conformal_Q"][mode]
    return {"route": rs[0]["route"], "mode": mode, "hours": len(rs), "expected_delays": round(p, 2),
            "interval_80": [int(max(0, math.floor(p - q * math.sqrt(p)))), int(math.ceil(p + q * math.sqrt(p)))],
            "note": "conformal interval calibrated on line-days; most reliable for windows of about a day"}


def risk_level(ratio: float) -> str:
    if ratio >= 1.6:
        return "high"
    if ratio >= 1.25:
        return "elevated"
    if ratio <= 0.85:
        return "low"
    return "normal"


def climatology(weather_history: pd.DataFrame) -> pd.DataFrame:
    """Median weather for each (month, hour of day): what an ordinary hour looks like then."""
    cols = [c for c in L.WX if c in weather_history]
    w = L.weather_with_lags(weather_history.set_index("hour")[cols].copy()).rename_axis("hour").reset_index()
    w = w.assign(month=w["hour"].dt.month, hod=w["hour"].dt.hour)
    w = w.rename_axis(None)
    return w.groupby(["month", "hod"])[[c for c in L.WX + L.WX_LAGS if c in w]].median()


def _typical(clim: pd.DataFrame | None, hour: pd.Timestamp) -> dict:
    if clim is None:
        return dict(F.NEUTRAL_WEATHER)
    row = clim.loc[(hour.month, hour.hour)].to_dict()
    return {k: float(row.get(k, F.NEUTRAL_WEATHER[k])) for k in F.WEATHER_FEATURES}


def _line_predictions(model, sub, wx, clim, weather_history, fc):
    """Expected delays per line-hour (actual weather and typical weather) for the rows in sub."""
    # a continuous hourly weather series (observed history, then forecast) for recent-hours weather
    parts = []
    if weather_history is not None and len(weather_history):
        lo = sub["hour"].min() - pd.Timedelta(hours=30)
        wh = weather_history[(weather_history["hour"] >= lo) & (weather_history["hour"] <= sub["hour"].max())]
        if len(wh):
            parts.append(wh.set_index("hour")[[c for c in L.WX if c in wh]])
    if fc is not None and len(fc):
        parts.append(fc[[c for c in L.WX if c in fc]])
    series = None
    if parts:
        ser = pd.concat(parts)
        series = L.weather_with_lags(ser[~ser.index.duplicated(keep="first")].sort_index())
    fpts = _forecast_points() if (sub["weather_source"] == "forecast").any() else None
    ph = model.points_history.set_index("hour") if model.points_history is not None else None

    rows, rows0 = [], []
    for idx, r in sub.iterrows():
        h = r["hour"]
        w = {k: (None if pd.isna(v) else float(v)) for k, v in wx.loc[idx].items()}
        typ = _typical_line(clim, h)
        src = r["weather_source"]
        cur = {**typ, **{k: v for k, v in w.items() if v is not None}}
        if src in ("observed", "forecast") and series is not None and h in series.index:
            for c in [c for c in ["cloud_pct"] + L.WX_LAGS if c in series]:
                v = series.at[h, c]
                if not pd.isna(v):
                    cur[c] = float(v)
        else:
            cur |= _derived_lags(cur)
        pts = None
        if src == "forecast" and fpts is not None and h in fpts.index:
            pts = fpts.loc[h].to_dict()
        elif src == "observed" and ph is not None and h in ph.index:
            pts = ph.loc[h].to_dict()
        cur |= pts if pts else _points_from_downtown(cur)
        base0 = typ | _points_from_downtown(typ)
        line = f"{r['mode']}:{r['route']}"
        rows.append({"hour": h, "mode": r["mode"], "line": line, **cur})
        rows0.append({"hour": h, "mode": r["mode"], "line": line, **base0})
    df, df0 = pd.DataFrame(rows, index=sub.index), pd.DataFrame(rows0, index=sub.index)
    ev = L.event_features(df["hour"], model.events)
    df, df0 = pd.concat([df, ev], axis=1), pd.concat([df0, ev], axis=1)
    mu, mu0 = model.predict_lines(df), model.predict_lines(df0)
    games = {i: int(ev.loc[i].sum() > 0) for i in sub.index}
    return (dict(zip(sub.index, map(float, mu))), dict(zip(sub.index, map(float, mu0))),
            {i: bool(g) for i, g in games.items()})


def _typical_line(clim, hour) -> dict:
    if clim is None:
        return dict(F.NEUTRAL_WEATHER) | {"cloud_pct": 60.0, "snowfall_cm_lag1_3": 0.0,
                                          "snowfall_cm_lag4_12": 0.0, "rain_mm_lag1_3": 0.0}
    row = clim.loc[(hour.month, hour.hour)].to_dict()
    return {k: float(v) for k, v in row.items()}


def predict(model: Model, items: list[dict], weather_history: pd.DataFrame | None = None,
            now: pd.Timestamp | None = None, clim: pd.DataFrame | None = None) -> list[dict]:
    """
    items: [{"mode": "bus", "route": "504" | None, "datetime": "...", "weather": {...} | None}]
    weather_history: observed hourly weather (columns as in core.weather()), used for past hours.
    """
    now = now or pd.Timestamp.now(tz=TZ).tz_localize(None)
    rows = []
    for i, it in enumerate(items):
        mode = str(it["mode"]).lower()
        if mode not in F.MODES:
            raise ValueError(f"item {i}: mode must be one of {list(F.MODES)}")
        ts = pd.Timestamp(it["datetime"])
        if ts.tzinfo is not None:
            ts = ts.tz_convert(TZ).tz_localize(None)
        rows.append({"i": i, "mode": mode, "route": normalize_route(mode, it.get("route")),
                     "hour": ts.floor("h"), "weather": it.get("weather") or None})
    req = pd.DataFrame(rows)

    # weather: supplied > observed history > forecast
    req["weather_source"] = np.where(req["weather"].notna(), "supplied", None)
    need = req["weather_source"].isna()
    wx = pd.DataFrame(index=req.index, columns=F.WEATHER_FEATURES, dtype=float)
    for idx in req.index[~need]:
        # fields left out are filled with the typical weather for that month and hour
        supplied = {k: v for k, v in req.at[idx, "weather"].items()
                    if k in F.WEATHER_FEATURES and v is not None}
        filled = _typical(clim, req.at[idx, "hour"]) | supplied
        if "snowfall_24h_cm" not in supplied and "snowfall_cm" in supplied:
            filled["snowfall_24h_cm"] = max(filled["snowfall_24h_cm"], supplied["snowfall_cm"])
        if "precip_24h_mm" not in supplied and "precip_mm" in supplied:
            filled["precip_24h_mm"] = max(filled["precip_24h_mm"], supplied["precip_mm"])
        for k, v in filled.items():
            wx.at[idx, k] = v
    fc = None
    if need.any() and weather_history is not None and len(weather_history):
        wh = weather_history.set_index("hour")
        hit = need & req["hour"].isin(wh.index)
        for c in F.WEATHER_FEATURES:
            if c in wh:
                wx.loc[hit, c] = wh.loc[req.loc[hit, "hour"], c].values
        req.loc[hit, "weather_source"] = "observed"
        need = need & ~hit
    if need.any():
        lo, hi = now - pd.Timedelta(days=FORECAST_DAYS_BACK), now + pd.Timedelta(days=FORECAST_DAYS_AHEAD)
        out_of_range = need & ~req["hour"].between(lo, hi)
        if out_of_range.any():
            bad = req.loc[out_of_range, "i"].tolist()
            raise LookupError(f"items {bad}: no weather available for that time; supply `weather` "
                              f"or pick a time between {lo:%Y-%m-%d} and {hi:%Y-%m-%d}")
        try:
            fc = forecast_weather(req.loc[need, "hour"], now)
        except Exception:  # noqa: BLE001  (network, rate limit, bad response)
            fc = pd.DataFrame(columns=F.WEATHER_FEATURES)
        hit = need & req["hour"].isin(fc.index)
        if hit.any():
            for c in F.WEATHER_FEATURES:
                if c in fc:
                    wx.loc[hit, c] = fc.loc[req.loc[hit, "hour"], c].astype(float).values
            req.loc[hit, "weather_source"] = "forecast"
        # forecast unavailable or incomplete: use the typical weather for that month and hour
        miss = need & ~hit
        for idx in req.index[miss]:
            for k, v in _typical(clim, req.at[idx, "hour"]).items():
                wx.at[idx, k] = v
        req.loc[miss, "weather_source"] = "typical"

    base = pd.concat([req[["mode", "hour"]], wx], axis=1)
    neutral = pd.concat([req[["mode", "hour"]],
                         pd.DataFrame([_typical(clim, h) for h in req["hour"]], index=req.index)], axis=1)
    p = model.predict_frame(base)
    p0 = model.predict_frame(neutral)

    # per-line model inputs for items whose route it covers
    line_ids = model.line_ids
    use_line = [isinstance(r, str) and (m, r) in line_ids for m, r in zip(req["mode"], req["route"])]
    mu_line, mu_line0 = {}, {}
    if any(use_line):
        mu_line, mu_line0, _line_events = _line_predictions(model, req[use_line], wx, clim, weather_history, fc)
    else:
        _line_events = {}

    routes = model.routes.set_index(["mode", "route"])
    ivals = {t: (model.meta.get("targets", {}).get(t, {}).get("interval_80")) for t in TARGETS}

    def interval(t, mode, v):
        iv = ivals.get(t)
        if not iv or mode not in iv.get("q", {}):
            return None
        half = iv["q"][mode] * max(v, 1e-3) ** iv["power"]
        return [round(max(0.0, v - half), 2), round(v + half, 2)]
    results = []
    for idx, r in req.iterrows():
        lam, mins = float(p.at[idx, "n_incidents"]), float(p.at[idx, "delay_min_total"])
        n_del = float(p.at[idx, "n_delays"]) if "n_delays" in p else None
        lam0, mins0 = float(p0.at[idx, "n_incidents"]), float(p0.at[idx, "delay_min_total"])
        ratio = mins / mins0 if mins0 > 0 else 1.0
        res = {
            "mode": r["mode"], "hour": r["hour"].isoformat(),
            "expected_incidents": round(lam, 3),
            "expected_delays": None if n_del is None else round(n_del, 3),
            "expected_delay_minutes": round(mins, 1),
            "typical_incidents": round(lam0, 3), "typical_delay_minutes": round(mins0, 1),
            "weather_impact_ratio": round(ratio, 3), "risk_level": risk_level(ratio),
            "weather_source": r["weather_source"],
            "intervals_80": {"incidents": interval("n_incidents", r["mode"], lam),
                             "delays": None if n_del is None else interval("n_delays", r["mode"], n_del),
                             "delay_minutes": interval("delay_min_total", r["mode"], mins)},
            "weather": {k: (None if pd.isna(v) else round(float(v), 2)) for k, v in wx.loc[idx].items()},
            "route": None,
        }
        if isinstance(r["route"], str) and idx in mu_line:
            key = (r["mode"], r["route"])
            info = line_ids[key]
            mu, mu0 = mu_line[idx], mu_line0[idx]
            lam_r = lam * float(routes.loc[key, "share_of_mode"]) if key in routes.index else None
            res["route"] = {
                "route": r["route"], "model": "line",
                "expected_incidents": None if lam_r is None else round(lam_r, 4),
                "expected_delays": round(mu, 4),
                "probability_of_delay": round(1 - math.exp(-mu), 4),
                "interval_80": poisson_interval(mu),
                "typical_expected_delays": round(mu0, 4),
                "weather_impact_ratio": round(mu / mu0, 3) if mu0 > 0 else 1.0,
                "typical_delay_if_delayed_min": info["median_delay_min"],
                "p90_delay_if_delayed_min": info["p90_delay_min"],
                "downtown_game_nearby": _line_events.get(idx),
                "active_alerts": active_alerts(r["mode"], r["route"])
                if abs((r["hour"] - now).total_seconds()) <= 2 * 3600 else None,
            }
        elif isinstance(r["route"], str):  # pandas turns a missing route into NaN in mixed batches
            key = (r["mode"], r["route"])
            if key not in routes.index:
                raise KeyError(f"item {r['i']}: route {r['route']!r} not found for {r['mode']} "
                               f"(see GET /routes?mode={r['mode']})")
            st = routes.loc[key]
            lam_r = lam * float(st["share_of_mode"])
            # chance of at least one incident that actually delayed service on this route
            if n_del is not None and "share_of_mode_delays" in st and not pd.isna(st["share_of_mode_delays"]):
                del_r = n_del * float(st["share_of_mode_delays"])
            else:
                del_r = lam_r
            res["route"] = {
                "route": r["route"], "model": "share_of_mode",
                "expected_incidents": round(lam_r, 4),
                "expected_delays": round(del_r, 4),
                "probability_of_delay": round(1 - math.exp(-del_r), 4),
                "typical_delay_if_delayed_min": float(st["median_delay_min"]),
                "p90_delay_if_delayed_min": float(st["p90_delay_min"]),
            }
        results.append(res)
    return results
