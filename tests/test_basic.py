import pandas as pd
from fastapi.testclient import TestClient

import ttc_weather.api as api
from ttc_weather.core import _subway_line, _hourly, _daily


def test_subway_line():
    assert _subway_line("YU") == "LINE 1"
    assert _subway_line("BD") == "LINE 2"
    assert _subway_line("YU / BD") == "MULTI"
    assert _subway_line("SHP") == "LINE 4"
    assert _subway_line("XYZ") == "OTHER"


def _fake():
    hours = pd.date_range("2026-01-01", periods=48, freq="h")
    w = pd.DataFrame({"hour": hours, "temp_c": -5.0, "precip_mm": 0.0, "rain_mm": 0.0,
                      "snowfall_cm": 0.5, "snow_depth_m": 0.1, "gust_kmh": 30.0, "wind_kmh": 10.0,
                      "freezing_rain": False})
    inc = pd.DataFrame({"mode": ["bus", "bus", "subway"], "hour": hours[[0, 0, 5]],
                        "datetime": hours[[0, 0, 5]], "date": hours[[0, 0, 5]].normalize(),
                        "min_delay": [10, 999, 4], "min_gap": [20, 0, 8],
                        "cause_weather": [True, False, False],
                        "is_delay": [True, True, True], "delay_outlier": [False, True, False]})
    h = _hourly(inc, w, ["subway", "bus", "streetcar"])
    return {"incidents": inc.merge(w, on="hour"), "hourly": h, "daily": _daily(h, w), "weather": w}


def test_old_time_formats():
    s = pd.Series(["02:15", "2:15:00", "1900-01-01 14:35:00", "14:35"])
    hm = s.str.extract(r"(\d{1,2}):(\d{2})")
    assert hm[0].tolist() == ["02", "2", "14", "14"] and hm[1].tolist() == ["15", "15", "35", "35"]


def test_panels_reconcile():
    t = _fake()
    h = t["hourly"]
    assert len(h) == 3 * 48
    assert h["n_incidents"].sum() + h["n_outliers_excluded"].sum() == 3
    assert t["daily"]["delay_min_total"].sum() == 14
    assert t["daily"]["n_weather_cause"].sum() == 1
    assert not t["daily"]["covid_period"].any()


def test_api(monkeypatch):
    monkeypatch.setattr(api, "tables", lambda force=False: _fake())
    c = TestClient(api.app)
    assert c.get("/years").json()["years"] == [2026]
    assert len(c.get("/hourly", params={"mode": "bus"}).json()) == 48
    assert len(c.get("/incidents").json()) == 3
    r = c.get("/daily", params={"mode": "bus"})
    assert r.status_code == 200 and len(r.json()) == 2
    assert c.get("/hourly", params={"mode": "train"}).status_code == 400
    assert c.get("/weather", params={"format": "csv"}).text.startswith("hour,")
