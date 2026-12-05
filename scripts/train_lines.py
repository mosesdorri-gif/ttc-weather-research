"""
Train the per-line delay model behind the `route` section of /predict.

Target: incidents that delayed service (is_delay, outliers excluded) per line per hour, on the
full line x hour grid from 2022 (zero-filled). One pooled XGBoost Poisson model; the line is a
categorical feature. Splits: train 2022-01 .. 2025-06, validation 2025-07 .. 2025-12 (early
stopping, feature-set choice, interval calibration), test = the latest year (Jan .. latest month),
never used for any choice.

Ablation (all on the same split): calendar only; + weather and recent-hours weather; + downtown
home games; + weather at five Toronto points; + day-ahead delay lags; + next-hour delay lags.
Baselines: share-based estimate (the mode-level model times the line's share of the mode's
delays, i.e. what /predict served before) and the line x day type x hour historical mean.

80% intervals: line-hours are mostly 0 or 1 delays, so an hourly interval is nearly always [0, 1];
the useful hourly output is P(at least one delay). For totals over a day (or any window of hours),
we use split conformal prediction on |Y - P| / sqrt(P), calibrated per mode on validation days
and checked for coverage on test days.

Usage: python scripts/train_lines.py <data_dir_or_url> <out_dir>
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

from ttc_weather import features as F
from ttc_weather import lines as L

SRC = sys.argv[1] if len(sys.argv) > 1 else "dist"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "dist/model")
OUT.mkdir(parents=True, exist_ok=True)
START = "2022-01-01"
N_STREETCAR_MIN = 1000
N_BUS = 25
PARAMS = {"max_depth": 6, "learning_rate": 0.08, "min_child_weight": 20, "subsample": 0.8,
          "colsample_bytree": 0.8, "tree_method": "hist", "max_cat_to_onehot": 1, "nthread": 4,
          "seed": 0}
MAX_ROUNDS = 800
SERVABLE = ["calendar_weather", "plus_events", "plus_events_points"]
t0 = time.time()


def load(name, optional=False):
    try:
        return pd.read_parquet(f"{SRC}/{name}.parquet")
    except Exception as e:  # noqa: BLE001
        if optional:
            print(f"  {name}: not available ({type(e).__name__}); those features stay missing")
            return None
        raise


# ------------------------------------------------------------------ incidents and line choice
years = range(int(START[:4]), pd.Timestamp.now().year + 1)
inc = []
for y in years:
    try:
        inc.append(pd.read_parquet(f"{SRC}/incidents_weather_{y}.parquet",
                                   columns=["mode", "datetime", "route", "is_delay", "delay_outlier", "min_delay"]))
    except Exception:  # noqa: BLE001
        pass
inc = pd.concat(inc, ignore_index=True)
inc = inc[(inc["datetime"] >= START) & inc["is_delay"] & ~inc["delay_outlier"] & inc["route"].notna()]
inc["mode"], inc["route"] = inc["mode"].astype(str), inc["route"].astype(str)
end = inc["datetime"].max().floor("h")
test_year = end.year
fit_end = pd.Timestamp(f"{test_year}-01-01")  # line choice uses pre-test data only
counts = inc[inc["datetime"] < fit_end].groupby(["mode", "route"]).size()
chosen = [("subway", r) for r in ("LINE 1", "LINE 2", "LINE 4")]
sc = counts.loc["streetcar"].sort_values(ascending=False)
chosen += [("streetcar", r) for r in sc[sc >= N_STREETCAR_MIN].index]
chosen += [("bus", r) for r in counts.loc["bus"].sort_values(ascending=False).index[:N_BUS]]
LINES = [L.line_id(m, r) for m, r in chosen]
print(f"{len(LINES)} lines; data through {end}")

inc["line"] = inc["mode"] + ":" + inc["route"]
inc = inc[inc["line"].isin(LINES)]
inc["hour"] = inc["datetime"].dt.floor("h")
y_counts = inc.groupby(["line", "hour"]).size()

# line statistics for the response: typical delay length when delayed
lstats = inc[inc["datetime"] >= f"{test_year - 2}-01-01"].groupby("line")["min_delay"].agg(
    median_delay_min="median", p90_delay_min=lambda s: s.quantile(0.9), delays="size")

# ------------------------------------------------------------------ panel
hours = pd.date_range(START, end, freq="h")
mode_of = {L.line_id(m, r): m for m, r in chosen}
panel = pd.DataFrame({"line": np.repeat(LINES, len(hours)),
                      "hour": np.tile(hours, len(LINES))})
panel["mode"] = panel["line"].map(mode_of)
panel["y"] = y_counts.reindex(pd.MultiIndex.from_frame(panel[["line", "hour"]]), fill_value=0).values
print("panel", panel.shape, f"mean {panel['y'].mean():.3f}, share of hours with a delay "
      f"{(panel['y'] > 0).mean():.3f}")

w = load("weather_hourly").set_index("hour")
w = L.weather_with_lags(w[[c for c in L.WX if c in w]].copy())
panel = panel.join(w[L.WX + L.WX_LAGS], on="hour")

events = load("events", optional=True)
ev = L.event_features(pd.Series(hours), events)
ev.index = hours
panel = panel.join(ev, on="hour")

pts = load("weather_points", optional=True)
if pts is not None:
    panel = panel.join(pts.set_index("hour")[[c for c in L.POINTS if c in pts]], on="hour")

# delay lags (evaluation only)
panel = panel.sort_values(["line", "hour"]).reset_index(drop=True)
g = panel.groupby("line", sort=False)["y"]
for k in (1, 2, 3, 24, 168):
    panel[f"lag{k}"] = g.shift(k)
panel["sum1_3"] = panel["lag1"] + panel["lag2"] + panel["lag3"]
panel["roll24_lag1"] = g.transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())
panel["roll168_lag24"] = g.transform(lambda s: s.shift(24).rolling(168, min_periods=1).mean())

X = L.build(panel, LINES)
y = panel["y"].astype(float).values
hr = panel["hour"]
tr = (hr < "2025-07-01").values
va = ((hr >= "2025-07-01") & (hr < fit_end)).values
te = (hr >= fit_end).values
mode = panel["mode"].values
print(f"train {tr.sum():,}  val {va.sum():,}  test {te.sum():,}  ({time.time() - t0:.0f}s)")


def dm(mask, cols, label=True):
    return xgb.DMatrix(X.loc[mask, cols], label=y[mask] if label else None, enable_categorical=True)


def fit(cols, objective, extra=None, rounds=MAX_ROUNDS, train_mask=tr, early=True):
    p = {**PARAMS, **objective, **(extra or {})}
    evals = [(dm(va, cols), "val")] if early else []
    return xgb.train(p, dm(train_mask, cols), rounds, evals=evals,
                     early_stopping_rounds=50 if early else None, verbose_eval=False)


def scores(yt, p, m):
    p = np.clip(p, 1e-6, None)
    out = {"poisson_deviance": mean_poisson_deviance(yt, p), "mae": mean_absolute_error(yt, p),
           # probability of at least one delay vs whether one happened
           "brier_any_delay": float(np.mean(((1 - np.exp(-p)) - (yt > 0)) ** 2)),
           "bias": float(np.mean(p - yt))}
    out = {k: round(float(v), 5) for k, v in out.items()}
    out["by_mode"] = {md: {"poisson_deviance": round(float(mean_poisson_deviance(yt[m == md], p[m == md])), 5),
                           "mae": round(float(mean_absolute_error(yt[m == md], p[m == md])), 5)}
                      for md in ("subway", "streetcar", "bus")}
    return out


yte, mte = y[te], mode[te]
snow_te = (X.loc[te, "snowfall_24h_cm"] >= 5).values
results, boosters = {}, {}
for name, cols in L.FEATURE_SETS.items():
    b = fit(cols, {"objective": "count:poisson"})
    it = b.best_iteration + 1
    pv = b.predict(dm(va, cols), iteration_range=(0, it))
    pt = b.predict(dm(te, cols), iteration_range=(0, it))
    r = {"rounds": it, "val_poisson_deviance": round(float(mean_poisson_deviance(y[va], np.clip(pv, 1e-6, None))), 5),
         "test": scores(yte, pt, mte)}
    if snow_te.any():
        r["test_snow_days"] = scores(yte[snow_te], pt[snow_te], mte[snow_te])
    results[name], boosters[name] = r, (b, it, pt)
    print(f"{name:22s} rounds {it:4d}  val {r['val_poisson_deviance']:.4f}  test {r['test']['poisson_deviance']:.4f}"
          f"  brier {r['test']['brier_any_delay']:.4f}  ({time.time() - t0:.0f}s)")

# hours around downtown home games (arrival, in progress, exit): do event features help there?
ev_te = (X.loc[te, L.EVENTS].sum(axis=1) > 0).values
if ev_te.any():
    for name in results:
        results[name]["test_event_hours"] = scores(yte[ev_te], boosters[name][2][ev_te], mte[ev_te])
    print("event hours:", {n: results[n]["test_event_hours"]["poisson_deviance"] for n in results})

# ------------------------------------------------------------------ baselines
# line x day type x hour mean over the last 12 months before the test year
hist = panel[(hr >= f"{test_year - 1}-01-01") & (hr < fit_end)].assign(
    dt=X["daytype_id"], hod=X["hour_of_day"])
mean_tab = hist.groupby(["line", "dt", "hod"])["y"].mean()
p_hist = mean_tab.reindex(pd.MultiIndex.from_arrays(
    [panel.loc[te, "line"], X.loc[te, "daytype_id"], X.loc[te, "hour_of_day"]])).values
results["baseline_line_daytype_hour_mean"] = {"test": scores(yte, np.nan_to_num(p_hist), mte)}

# share-based: mode-level n_delays model (same features and parameters as the served one,
# trained before the test year) times the line's share of the mode's delays
hp = load("hourly_panel")
hp = hp[(hp["hour"] >= "2018-01-01")].reset_index(drop=True)
Xm = F.build(hp)
mtr = (hp["hour"] < fit_end).values
bm = xgb.train({"objective": "count:poisson", "max_depth": 8, "learning_rate": 0.05, "min_child_weight": 5,
                "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist", "nthread": 4, "seed": 0},
               xgb.DMatrix(Xm[mtr], label=hp.loc[mtr, "n_delays"].astype(float)), 300)
mode_pred = pd.Series(bm.predict(xgb.DMatrix(Xm[~mtr])),
                      index=pd.MultiIndex.from_arrays([hp.loc[~mtr, "mode"].astype(str), hp.loc[~mtr, "hour"]]))
shares_win = inc[(inc["datetime"] >= f"{test_year - 3}-01-01") & (inc["datetime"] < fit_end)]
all_mode = load("incidents_weather")[["mode", "datetime", "is_delay", "delay_outlier"]]
all_mode = all_mode[(all_mode["datetime"] >= f"{test_year - 3}-01-01") & (all_mode["datetime"] < fit_end)
                    & all_mode["is_delay"] & ~all_mode["delay_outlier"]]
mode_tot = all_mode["mode"].astype(str).value_counts()
share = shares_win.groupby("line").size() / shares_win.groupby("line")["mode"].first().map(mode_tot)
del all_mode
p_share = mode_pred.reindex(pd.MultiIndex.from_arrays([panel.loc[te, "mode"], panel.loc[te, "hour"]])).values \
    * panel.loc[te, "line"].map(share).values
results["baseline_share_of_mode_model"] = {"test": scores(yte, np.nan_to_num(p_share), mte)}
if snow_te.any():
    results["baseline_share_of_mode_model"]["test_snow_days"] = scores(
        yte[snow_te], np.nan_to_num(p_share)[snow_te], mte[snow_te])
for k in ("baseline_line_daytype_hour_mean", "baseline_share_of_mode_model"):
    print(f"{k:32s} test {results[k]['test']['poisson_deviance']:.4f}  brier {results[k]['test']['brier_any_delay']:.4f}")

# ------------------------------------------------------------------ served set and intervals
served = min(SERVABLE, key=lambda n: results[n]["val_poisson_deviance"])
cols = L.FEATURE_SETS[served]
print("served feature set (best validation deviance among servable sets):", served)
b_s, it_s, pt_s = boosters[served]
pv_s = b_s.predict(dm(va, cols), iteration_range=(0, it_s))
# (1) line-hour: Poisson 10th..90th percentile of the predicted rate. Most line-hours see 0 or 1
#     delays, so this is usually [0, 0] or [0, 1]; the useful hourly number is P(at least one).
from scipy.stats import poisson  # noqa: E402
lo_h, hi_h = poisson.ppf(0.1, pt_s), poisson.ppf(0.9, pt_s)
cov_h = (yte >= lo_h) & (yte <= hi_h)
# (2) line-day (and any multi-hour window): split conformal on |Y - P| / sqrt(P) of the window
#     total, per mode, calibrated on validation days, checked on test days.
def day_frame(mask, p):
    d = pd.DataFrame({"line": panel.loc[mask, "line"].values, "mode": mode[mask],
                      "day": panel.loc[mask, "hour"].dt.floor("D").values, "y": y[mask], "p": p})
    return d.groupby(["line", "mode", "day"], as_index=False)[["y", "p"]].sum()
dv, dt_ = day_frame(va, pv_s), day_frame(te, pt_s)
Q = {}
for md in ("subway", "streetcar", "bus"):
    d = dv[dv["mode"] == md]
    sc = np.abs(d["y"] - d["p"]) / np.sqrt(np.clip(d["p"], 1e-3, None))
    n = len(sc)
    Q[md] = round(float(np.quantile(sc, min(1.0, math.ceil((n + 1) * 0.8) / n))), 4)
qd = dt_["mode"].map(Q).values
lo_d = np.maximum(0, np.floor(dt_["p"] - qd * np.sqrt(dt_["p"])))
hi_d = np.ceil(dt_["p"] + qd * np.sqrt(dt_["p"]))
cov_d = (dt_["y"] >= lo_d) & (dt_["y"] <= hi_d)
coverage = {
    "line_hour_poisson_10_90": {"overall": round(float(cov_h.mean()), 4),
                                "share_of_intervals_0_0": round(float((hi_h == 0).mean()), 4)},
    "line_day_conformal_80": {"overall": round(float(cov_d.mean()), 4),
                              **{md: round(float(cov_d[dt_["mode"] == md].mean()), 4) for md in Q},
                              "mean_width": round(float((hi_d - lo_d).mean()), 2),
                              "mean_daily_delays": round(float(dt_["y"].mean()), 2)},
}
# calibration of the hourly probability of at least one delay (reliability by decile)
pr = 1 - np.exp(-pt_s)
bins = pd.qcut(pr, 10, duplicates="drop")
coverage["p_any_delay_calibration"] = [
    {"predicted": round(float(pr[bins == b].mean()), 4), "observed": round(float((yte[bins == b] > 0).mean()), 4)}
    for b in bins.categories]
print("intervals on test:", json.dumps(coverage, indent=1), "Q", Q)

# ------------------------------------------------------------------ final refit on everything
allm = np.ones(len(y), bool)
scale = allm.sum() / tr.sum()
final = fit(cols, {"objective": "count:poisson"}, rounds=int(it_s * scale), train_mask=allm, early=False)
final.save_model(OUT / "model_lines.ubj")
imp = final.get_score(importance_type="gain")
meta = {
    "lines": [{"line_id": L.line_id(m, r), "mode": m, "route": r,
               "median_delay_min": round(float(lstats.loc[L.line_id(m, r), "median_delay_min"]), 1),
               "p90_delay_min": round(float(lstats.loc[L.line_id(m, r), "p90_delay_min"]), 1)} for m, r in chosen],
    "served_feature_set": served, "features": cols, "params": PARAMS,
    "rounds": int(it_s * scale),
    "target": "incidents that delayed service (outliers excluded) per line per hour",
    "train_start": START, "data_through": str(end), "test_year": int(test_year),
    "splits": {"train": [START, "2025-06-30"], "validation": ["2025-07-01", f"{test_year - 1}-12-31"],
               "test": [f"{test_year}-01-01", str(end.date())]},
    "interval_method": "line-hour: Poisson 10-90th percentile; multi-hour/day totals: split conformal on |Y-P|/sqrt(P), per mode", "conformal_Q": Q, "interval_coverage_test": coverage,
    "ablation": results,
    "feature_importance_gain": {k: round(v, 2) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:25]},
    "sources": {"events": events is not None, "weather_points": pts is not None},
}
(OUT / "lines_meta.json").write_text(json.dumps(meta, indent=2))
print(f"saved to {OUT} ({time.time() - t0:.0f}s)")
