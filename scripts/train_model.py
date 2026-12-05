"""
Train the serving model behind /predict.

Three XGBoost models on the mode x hour panel:
  n_incidents      expected logged delay incidents in that hour        (Poisson)
  n_delays         expected incidents that actually caused a delay     (Poisson)
  delay_min_total  expected delay minutes in that hour                 (Tweedie, power 1.5)
Holdout: the latest calendar year (Jan to the last available month), never seen in tuning.

Hyperparameters:
  n_incidents, n_delays: taken from the modelling study (TTC_weather_modelling notebook), which
    tuned them, including the training start year, on a 2025 validation year. Fixed here.
  delay_min_total: small grid chosen by expanding-window time-series CV on the training years
    (it beat the modelling study's model on Poisson deviance and in snowy hours).
Then refit on everything from the target's start date and save the boosters (UBJSON) plus a
metadata file with the holdout metrics against calendar-only and seasonal-mean baselines.

Usage: python scripts/train_model.py <data_dir_or_url> <out_dir>
"""
import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

from ttc_weather import features as F

SRC = sys.argv[1] if len(sys.argv) > 1 else "dist"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "dist/model")
OUT.mkdir(parents=True, exist_ok=True)
TARGETS = {
    "n_incidents": {"start": "2014-01-01", "objective": {"objective": "count:poisson"},
                    "fixed": {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 5,
                              "n_rounds": 300}},
    "n_delays": {"start": "2018-01-01", "objective": {"objective": "count:poisson"},
                 "fixed": {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 5,
                           "n_rounds": 300}},
    "delay_min_total": {"start": "2022-01-01",
                        "objective": {"objective": "reg:tweedie", "tweedie_variance_power": 1.5}},
}
TRAIN_START = min(t["start"] for t in TARGETS.values())
GRID = {"max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1], "min_child_weight": [1, 10]}
CALENDAR_ONLY = F.CALENDAR_FEATURES + ["mode_subway", "mode_bus", "mode_streetcar"]


def load(name):
    return pd.read_parquet(f"{SRC}/{name}.parquet")


h = load("hourly_panel")
h = h[h["hour"] >= TRAIN_START].reset_index(drop=True)
X_all = F.build(h)
last_year = h["hour"].dt.year.max()
test = (h["hour"].dt.year == last_year).values
train = ~test
print(f"train {h.loc[train, 'hour'].min()} .. {h.loc[train, 'hour'].max()}  ({train.sum():,} rows)")
print(f"test  {h.loc[test, 'hour'].min()} .. {h.loc[test, 'hour'].max()}  ({test.sum():,} rows)")


def fit(X, y, params, n_rounds, Xv=None, yv=None):
    d = xgb.DMatrix(X, label=y)
    evals = [(xgb.DMatrix(Xv, label=yv), "val")] if Xv is not None else []
    return xgb.train({**params, "tree_method": "hist", "nthread": 4, "seed": 0}, d, n_rounds,
                     evals=evals, early_stopping_rounds=50 if evals else None, verbose_eval=False)


def metrics(y, p, event=None):
    p = np.clip(p, 1e-6, None)
    m = {"mae": mean_absolute_error(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))),
         "poisson_deviance": mean_poisson_deviance(y, p)}
    if event is not None and event.any():
        m["mae_snow_hours"] = mean_absolute_error(y[event], p[event])
        m["bias_snow_hours"] = float((p[event] - y[event]).mean())
    return {k: round(float(v), 4) for k, v in m.items()}


def seasonal_baseline(y_name, rows):
    """Historical mean for the same mode x weekday x hour over the last three training years
    (recent years only, since incident logging levels drift over time)."""
    key = ["mode", "dow", "hour_of_day"]
    hh = h.assign(dow=h["hour"].dt.dayofweek, hour_of_day=h["hour"].dt.hour)
    recent = rows & (h["hour"].dt.year >= last_year - 3).values
    tr, te = hh.loc[recent], hh.loc[test]
    means = tr.groupby(key, observed=True)[y_name].mean()
    return te.join(means.rename("p"), on=key)["p"].values


meta = {"features": F.FEATURES, "train_start": TRAIN_START, "target_train_start": {k: v["start"] for k, v in TARGETS.items()}, "data_through": str(h["hour"].max().date()),
        "test_year": int(last_year),
        "train_rows": int(train.sum()), "test_rows": int(test.sum()), "targets": {}}
event = (X_all.loc[test, "snowfall_24h_cm"] >= 5).values
for target, cfg in TARGETS.items():
    base_params = cfg["objective"]
    y = h[target].astype(float).values
    rows = train & (h["hour"] >= cfg["start"]).values
    Xtr, ytr = X_all[rows], y[rows]
    if "fixed" in cfg:
        f = cfg["fixed"]
        best = {**base_params, "max_depth": f["max_depth"], "learning_rate": f["learning_rate"],
                "min_child_weight": f["min_child_weight"], "subsample": 0.8, "colsample_bytree": 0.8}
        n_rounds, cv_score, n_grid = f["n_rounds"], None, 0
        print(target, "fixed params from the modelling study", best, n_rounds, "rounds")
    else:
        tscv = TimeSeriesSplit(n_splits=3)
        results = []
        for md, lr, mcw in product(*GRID.values()):
            params = {**base_params, "max_depth": md, "learning_rate": lr, "min_child_weight": mcw,
                      "subsample": 0.8, "colsample_bytree": 0.8}
            scores, rounds = [], []
            for tr_idx, va_idx in tscv.split(Xtr):
                b = fit(Xtr.iloc[tr_idx], ytr[tr_idx], params, 2000, Xtr.iloc[va_idx], ytr[va_idx])
                p = b.predict(xgb.DMatrix(Xtr.iloc[va_idx]), iteration_range=(0, b.best_iteration + 1))
                scores.append(mean_poisson_deviance(ytr[va_idx], np.clip(p, 1e-6, None)))
                rounds.append(b.best_iteration + 1)
            results.append((float(np.mean(scores)), params, int(np.mean(rounds))))
        results.sort(key=lambda r: r[0])
        cv_score, best, n_rounds = results[0]
        cv_score, n_grid = round(cv_score, 4), len(results)
        print(target, "best CV deviance", cv_score, best, n_rounds, "rounds")

    # holdout evaluation: weather model, calendar-only model (no weather), seasonal mean
    model = fit(Xtr, ytr, best, n_rounds)
    p_model = model.predict(xgb.DMatrix(X_all[test]))
    cal = fit(Xtr[CALENDAR_ONLY], ytr, best, n_rounds)
    p_cal = cal.predict(xgb.DMatrix(X_all.loc[test, CALENDAR_ONLY]))
    p_base = seasonal_baseline(target, rows)
    yte = y[test]
    by_mode = {m: metrics(yte[(h.loc[test, "mode"] == m).values],
                          p_model[(h.loc[test, "mode"] == m).values]) for m in F.MODES}
    # split-conformal 80% interval: score = |y - p| / p^k (k = 0.5 for counts, 0.75 for the
    # Tweedie minutes), per mode. Calibrated on the first half of the holdout year, coverage
    # checked on the second half, then the stored scale uses the whole holdout year.
    k = 0.75 if "tweedie" in base_params["objective"] else 0.5
    te_mode = h.loc[test, "mode"].astype(str).values
    te_month = h.loc[test, "hour"].dt.month.values
    score = np.abs(yte - p_model) / np.clip(p_model, 1e-3, None) ** k
    cal_mask = te_month <= np.median(te_month)
    conformal, cover = {"power": k, "q": {}}, {}
    for md in F.MODES:
        mm = te_mode == md
        s_cal = score[mm & cal_mask]
        n = len(s_cal)
        q_half = float(np.quantile(s_cal, min(1.0, math.ceil((n + 1) * 0.8) / n)))
        chk = mm & ~cal_mask
        lo = np.maximum(0, p_model[chk] - q_half * p_model[chk] ** k)
        hi = p_model[chk] + q_half * p_model[chk] ** k
        cover[md] = round(float(((yte[chk] >= lo) & (yte[chk] <= hi)).mean()), 4)
        s_all = score[mm]
        conformal["q"][md] = round(float(np.quantile(s_all, min(1.0, math.ceil((len(s_all) + 1) * 0.8) / len(s_all)))), 4)
    conformal["coverage_second_half"] = cover
    meta["targets"][target] = {
        "train_start": cfg["start"], "params": best, "n_rounds": n_rounds,
        "tuning": "fixed (modelling study, 2025 validation)" if "fixed" in cfg else "grid + time-series CV",
        "cv_poisson_deviance": cv_score, "grid_size": n_grid,
        "holdout": {"xgboost_weather": metrics(yte, p_model, event),
                    "xgboost_calendar_only": metrics(yte, p_cal, event),
                    "seasonal_mean": metrics(yte, p_base, event)},
        "holdout_by_mode": by_mode}
    meta["targets"][target]["interval_80"] = conformal
    print(json.dumps(meta["targets"][target]["holdout"], indent=1))

    # final model on everything from the target's start date
    all_rows = (h["hour"] >= cfg["start"]).values
    final = fit(X_all[all_rows], y[all_rows], best, n_rounds)
    final.save_model(OUT / f"model_{target}.ubj")
    imp = final.get_score(importance_type="gain")
    meta["targets"][target]["feature_importance_gain"] = {
        k: round(v, 2) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])}
    del model, cal, final

# route statistics for route-level answers: share of the mode's incidents and typical delay
inc = load("incidents_weather")
inc = inc[(inc["datetime"] >= f"{last_year - 2}-01-01") & ~inc["delay_outlier"]]
inc = inc[inc["route"].notna()]
g = inc.groupby(["mode", "route"], observed=True)
routes = pd.DataFrame({
    "incidents": g.size(),
    "delays": g["is_delay"].sum(),
    "median_delay_min": g["min_delay"].apply(lambda s: float(s[s > 0].median()) if (s > 0).any() else 0.0),
    "p90_delay_min": g["min_delay"].apply(lambda s: float(s[s > 0].quantile(0.9)) if (s > 0).any() else 0.0),
}).reset_index()
routes["share_of_mode"] = routes["incidents"] / routes.groupby("mode", observed=True)["incidents"].transform("sum")
routes["share_of_mode_delays"] = routes["delays"] / routes.groupby("mode", observed=True)["delays"].transform("sum")
routes = routes[routes["incidents"] >= 20]
routes["mode"] = routes["mode"].astype(str)
routes["route"] = routes["route"].astype(str)
routes.to_csv(OUT / "route_stats.csv", index=False)
meta["route_stats_window"] = [f"{last_year - 2}-01-01", str(inc["datetime"].max().date())]
meta["n_routes"] = int(len(routes))
(OUT / "model_meta.json").write_text(json.dumps(meta, indent=2))
print("saved to", OUT)
