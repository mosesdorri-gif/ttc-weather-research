import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

import ttc_weather.api as api
from ttc_weather import features as F
from ttc_weather import predict as P


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """A small model trained on synthetic data where snow raises incidents."""
    rng = np.random.default_rng(0)
    hours = pd.date_range("2025-01-01", periods=24 * 120, freq="h")
    df = pd.DataFrame({"hour": np.tile(hours, 3), "mode": np.repeat(list(F.MODES), len(hours))})
    df["snowfall_cm"] = rng.choice([0, 0, 0, 1, 3], len(df)).astype(float)
    df["temp_c"] = rng.normal(0, 8, len(df))
    X = F.build(df)
    lam = np.exp(0.5 + 0.4 * df["snowfall_cm"] + 0.8 * (df["mode"] == "bus"))
    out = tmp_path_factory.mktemp("model")
    for t, y in {"n_incidents": rng.poisson(lam), "delay_min_total": rng.poisson(lam * 10)}.items():
        b = xgb.train({"objective": "count:poisson", "max_depth": 3}, xgb.DMatrix(X, label=y), 60)
        b.save_model(out / f"model_{t}.json")
    (out / "model_meta.json").write_text(json.dumps({"features": F.FEATURES, "test_year": 2025}))
    pd.DataFrame({"mode": ["bus", "subway"], "route": ["504", "LINE 1"], "incidents": [100, 50],
                  "median_delay_min": [10.0, 5.0], "p90_delay_min": [30.0, 12.0],
                  "share_of_mode": [0.05, 0.5]}).to_csv(out / "route_stats.csv", index=False)
    return P.Model.load(str(out))


def test_features_shape():
    df = pd.DataFrame({"hour": ["2025-12-25 08:00", "2025-07-02 17:00"], "mode": ["bus", "subway"],
                       "temp_c": [-5, 25], "rain_mm": [1, 0]})
    X = F.build(df)
    assert list(X.columns) == F.FEATURES
    assert X.loc[0, "is_holiday"] == 1 and X.loc[1, "is_holiday"] == 0
    assert X.loc[0, "icing"] == 1 and X.loc[0, "mode_bus"] == 1


def test_route_normalisation():
    assert P.normalize_route("subway", "1") == "LINE 1"
    assert P.normalize_route("subway", "Line 2") == "LINE 2"
    assert P.normalize_route("streetcar", "504 King") == "504"
    assert P.normalize_route("bus", None) is None


def test_snow_raises_risk(tiny_model):
    items = [{"mode": "bus", "route": "504", "datetime": "2025-02-03T08:00",
              "weather": {"snowfall_cm": 3, "temp_c": -5}},
             {"mode": "bus", "datetime": "2025-02-03T08:00", "weather": {"snowfall_cm": 0, "temp_c": -5}}]
    snow, dry = P.predict(tiny_model, items)
    assert snow["expected_incidents"] > dry["expected_incidents"]
    assert snow["route"]["probability_of_delay"] > 0 and dry["route"] is None
    assert snow["weather_source"] == "supplied"


def test_out_of_range_needs_weather(tiny_model):
    with pytest.raises(LookupError):
        P.predict(tiny_model, [{"mode": "bus", "datetime": "2035-01-01T08:00"}],
                  now=pd.Timestamp("2026-01-01"))


def test_forecast_used_when_weather_missing(tiny_model, monkeypatch):
    def fake_forecast(hours, now=None):
        idx = pd.date_range("2026-01-01", periods=48, freq="h")
        return pd.DataFrame({"temp_c": -2.0, "snowfall_cm": 1.0, "snowfall_24h_cm": 5.0}, index=idx)
    monkeypatch.setattr(P, "forecast_weather", fake_forecast)
    (r,) = P.predict(tiny_model, [{"mode": "subway", "route": "1", "datetime": "2026-01-01T09:30"}],
                     now=pd.Timestamp("2026-01-01T08:00"))
    assert r["weather_source"] == "forecast" and r["hour"] == "2026-01-01T09:00:00"
    assert r["route"]["route"] == "LINE 1"


def test_predict_endpoints(tiny_model, monkeypatch):
    hours = pd.date_range("2025-01-01", periods=24 * 60, freq="h")
    w = pd.DataFrame({"hour": hours, **{c: 0.0 for c in F.WEATHER_FEATURES}})
    monkeypatch.setattr(api, "tables", lambda force=False: {"weather": w, "daily": pd.DataFrame()})
    monkeypatch.setattr(api, "model", lambda: tiny_model)
    c = TestClient(api.app)
    r = c.post("/predict", json={"items": [
        {"mode": "bus", "route": "504", "datetime": "2025-01-10T08:00"},          # observed weather
        {"mode": "bus", "datetime": "2025-01-10T08:00", "weather": {"snowfall_cm": 3}}]})
    assert r.status_code == 200, r.text
    p = r.json()["predictions"]
    assert p[0]["weather_source"] == "observed" and p[1]["route"] is None
    assert p[1]["expected_incidents"] > p[0]["expected_incidents"]
    assert c.get("/predict", params={"mode": "bus", "route": "77777",
                                     "datetime": "2025-01-10T08:00"}).status_code == 404
    assert c.post("/predict", json={"items": [{"mode": "train", "datetime": "2025-01-10"}]}).status_code == 422
    assert len(c.get("/routes", params={"mode": "subway"}).json()) == 1
    assert "/predict" in c.get("/openapi.json").json()["paths"]


def test_forecast_file_is_used(tmp_path, monkeypatch):
    idx = pd.date_range("2026-01-01", periods=72, freq="h")
    f = pd.DataFrame({"hour": idx, "temp_c": -3.0, "snowfall_cm": 0.5,
                      "fetched_at": pd.Timestamp("2026-01-01T07:30")})
    f.to_parquet(tmp_path / "fc.parquet")
    monkeypatch.setattr(P, "FORECAST_FILE_URL", str(tmp_path / "fc.parquet"))
    P._forecast_cache.clear()
    fr = P.forecast_weather(pd.Series([pd.Timestamp("2026-01-01T10:00")]), now=pd.Timestamp("2026-01-01T08:00"))
    assert fr.loc[pd.Timestamp("2026-01-01T10:00"), "temp_c"] == -3.0
    assert P.forecast_status["source"] == "release file"
    P._forecast_cache.clear()


def test_forecast_failure_falls_back_to_typical(tiny_model, monkeypatch):
    def boom(hours, now=None):
        raise ConnectionError("rate limited")
    monkeypatch.setattr(P, "forecast_weather", boom)
    (r,) = P.predict(tiny_model, [{"mode": "bus", "datetime": "2026-01-01T09:00"}],
                     now=pd.Timestamp("2026-01-01T08:00"))
    assert r["weather_source"] == "typical" and r["weather_impact_ratio"] == 1.0


@pytest.fixture(scope="module")
def line_model(tmp_path_factory, tiny_model):
    """tiny_model plus a synthetic per-line model where snow raises delays on bus 52."""
    from ttc_weather import lines as L
    rng = np.random.default_rng(1)
    lines = ["subway:LINE 1", "bus:52"]
    hours = pd.date_range("2025-01-01", periods=24 * 60, freq="h")
    df = pd.DataFrame({"hour": np.tile(hours, 2), "line": np.repeat(lines, len(hours)),
                       "mode": np.repeat(["subway", "bus"], len(hours))})
    df["snowfall_cm"] = rng.choice([0, 0, 0, 2], len(df)).astype(float)
    df["snowfall_24h_cm"] = df["snowfall_cm"] * 4
    cols = L.FEATURE_SETS["calendar_weather"]
    X = L.build(df, lines)[cols]
    lam = np.exp(-1 + 0.5 * df["snowfall_cm"] * (df["mode"] == "bus"))
    b = xgb.train({"objective": "count:poisson", "max_depth": 3, "max_cat_to_onehot": 1},
                  xgb.DMatrix(X, label=rng.poisson(lam), enable_categorical=True), 60)
    out = tmp_path_factory.mktemp("lines")
    b.save_model(out / "model_lines.ubj")
    meta = {"lines": [{"line_id": "subway:LINE 1", "mode": "subway", "route": "LINE 1", "median_delay_min": 5.0,
                       "p90_delay_min": 12.0},
                      {"line_id": "bus:52", "mode": "bus", "route": "52", "median_delay_min": 20.0,
                       "p90_delay_min": 27.0}],
            "features": cols, "served_feature_set": "calendar_weather", "train_start": "2025-01-01",
            "data_through": "2025-03-01", "conformal_Q": {"subway": 1.5, "bus": 1.4, "streetcar": 1.4}}
    (out / "lines_meta.json").write_text(json.dumps(meta))
    pd.DataFrame({"start": ["2025-02-03 19:00"], "team": ["leafs"], "venue": ["scotiabank_arena"]}).assign(
        start=lambda d: pd.to_datetime(d["start"])).to_parquet(out / "events.parquet")
    m = P.Model(tiny_model.boosters, tiny_model.meta, tiny_model.routes)
    lb = xgb.Booster()
    lb.load_model(str(out / "model_lines.ubj"))
    m.line_booster, m.line_meta, m.events = lb, meta, pd.read_parquet(out / "events.parquet")
    return m


def test_line_model_route(line_model):
    items = [{"mode": "bus", "route": "52", "datetime": "2025-02-03T18:00",
              "weather": {"snowfall_cm": 2, "snowfall_24h_cm": 8, "temp_c": -5}},
             {"mode": "bus", "route": "52", "datetime": "2025-02-03T18:00", "weather": {"temp_c": -5}},
             {"mode": "bus", "route": "504", "datetime": "2025-02-03T18:00", "weather": {"temp_c": -5}}]
    snow, dry, other = P.predict(line_model, items)
    assert snow["route"]["model"] == "line" and other["route"]["model"] == "share_of_mode"
    assert snow["route"]["expected_delays"] > dry["route"]["expected_delays"]
    lo, hi = snow["route"]["interval_80"]
    assert 0 <= lo <= hi
    assert snow["route"]["downtown_game_nearby"] is True  # game at 19:00 starts within 2 h


def test_window_total_and_poisson_interval(line_model):
    items = [{"mode": "subway", "route": "1", "datetime": f"2025-02-04T{h:02d}:00", "weather": {"temp_c": 0}}
             for h in range(24)]
    res = P.predict(line_model, items)
    tot = P.window_total(line_model, res)
    assert tot["hours"] == 24 and tot["interval_80"][0] <= tot["expected_delays"] <= tot["interval_80"][1]
    assert P.poisson_interval(0.05) == [0, 0]
    assert P.poisson_interval(10.0) == [6, 14]
