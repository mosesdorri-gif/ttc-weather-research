# Predictive Performance Benchmarks

Reported values of Tian et al. (2024) are shown alongside ours where a matched design exists.

All numbers come from the executed notebooks. Lower is better for every error metric. Tian et al. values are copied from their Table 2 (labelled seconds) and Table S4.

## Table B1. Incident-level delay duration, subway 2014-2022, random 80/20 split (design of Tian et al.)

| System | Model | Our RMSE (min) | Our MAE (min) | Our RMSE (s) | Our MAE (s) | Tian RMSE (s) | Tian MAE (s) |
|---|---|---|---|---|---|---|---|
| SRT | Training mean | 25.10 | 6.44 | 1506 | 386 |  |  |
| SRT | Training median | 25.31 | 6.00 | 1519 | 360 |  |  |
| SRT | LSTM | 25.11 | 6.31 | 1507 | 379 | 409.2 | 47.6 |
| SRT | Decision tree | 25.43 | 6.76 | 1526 | 406 | 442.8 | 85.6 |
| SRT | Random forest | 25.06 | 6.68 | 1503 | 401 | 420.0 | 75.0 |
| SRT | SVR | 25.32 | 5.94 | 1519 | 356 | 421.8 | 49.1 |
| SUB | Training mean | 7.65 | 2.96 | 459 | 178 |  |  |
| SUB | Training median | 7.95 | 2.18 | 477 | 131 |  |  |
| SUB | LSTM | 7.65 | 3.03 | 459 | 182 | 1150.2 | 151.4 |
| SUB | Decision tree | 7.64 | 2.94 | 459 | 177 | 1163.4 | 151.6 |
| SUB | Random forest | 7.64 | 2.93 | 458 | 176 | 1162.8 | 152.8 |
| SUB | SVR | 7.73 | 2.55 | 464 | 153 | 1162.2 | 153.5 |

No model beats the constant training mean by more than 0.2% in RMSE. Tian et al. did not report this baseline. Absolute levels cannot be matched exactly because their Table 2 is labelled in seconds while their data summary (Table S2) is in minutes.

## Table B2. Incident-level delay duration, chronological 80/20 split

| System | Model | RMSE (min) | MAE (min) | RMSE vs training mean |
|---|---|---|---|---|
| SRT | Training mean | 23.90 | 7.01 | +0.00% |
| SRT | Training median | 24.04 | 6.04 | +0.57% |
| SRT | LSTM | 24.03 | 6.17 | +0.56% |
| SRT | Decision tree | 24.10 | 7.36 | +0.86% |
| SRT | Random forest | 23.91 | 7.16 | +0.05% |
| SRT | SVR | 23.98 | 6.10 | +0.31% |
| SUB | Training mean | 9.95 | 3.53 | +0.00% |
| SUB | Training median | 10.40 | 3.34 | +4.49% |
| SUB | LSTM | 9.95 | 3.53 | -0.05% |
| SUB | Decision tree | 9.95 | 3.51 | -0.02% |
| SUB | Random forest | 9.95 | 3.50 | -0.05% |
| SUB | SVR | 10.12 | 3.44 | +1.63% |

## Table B3. Snow density models (ridge regression and benchmarks), g/cm³

| Design | Model | Our MAE | Our RMSE | Tian MAE | Tian RMSE |
|---|---|---|---|---|---|
| out of sample | RRM (ridge) | 0.055 | 0.066 | 0.067 | 0.086 |
| out of sample | Linear regression | 0.056 | 0.067 | 0.068 | 0.087 |
| out of sample | Lasso regression | 0.055 | 0.066 | 0.070 | 0.088 |
| out of sample | Gradient boosting | 0.042 | 0.057 | 0.082 | 0.096 |
| out of time | RRM (ridge) | 0.067 | 0.082 | 0.058 | 0.075 |
| out of time | Linear regression | 0.067 | 0.084 | 0.058 | 0.076 |
| out of time | Lasso regression | 0.067 | 0.081 | 0.060 | 0.077 |
| out of time | Gradient boosting | 0.077 | 0.092 | 0.080 | 0.096 |

## Table B4. Incident-level delay duration, all modes, test period January-October 2026

| Mode | Model | RMSE (min) | MAE (min) | RMSE vs training mean |
|---|---|---|---|---|
| subway | Training mean | 13.22 | 3.32 | +0.00% |
| subway | Training median | 13.45 | 2.45 | +1.70% |
| subway | XGBoost, calendar only | 13.43 | 3.30 | +1.56% |
| subway | XGBoost, calendar + hourly weather | 13.29 | 3.49 | +0.52% |
| subway | LSTM, calendar + hourly weather | 13.20 | 3.33 | -0.15% |
| bus | Training mean | 59.56 | 18.43 | +0.00% |
| bus | Training median | 60.90 | 16.54 | +2.25% |
| bus | XGBoost, calendar only | 60.27 | 18.99 | +1.19% |
| bus | XGBoost, calendar + hourly weather | 66.42 | 21.08 | +11.51% |
| bus | LSTM, calendar + hourly weather | 59.68 | 19.57 | +0.20% |
| streetcar | Training mean | 39.96 | 14.69 | +0.00% |
| streetcar | Training median | 40.92 | 13.59 | +2.41% |
| streetcar | XGBoost, calendar only | 40.47 | 15.59 | +1.28% |
| streetcar | XGBoost, calendar + hourly weather | 40.20 | 15.84 | +0.62% |
| streetcar | LSTM, calendar + hourly weather | 39.94 | 15.00 | -0.04% |

## Table B5. Hourly delay counts by mode (Part II), training 2014-2025, test period January-October 2026

Here the target is the number of delays in each hour, which is predictable. Poisson deviance is the main metric for counts.

| Model | MAE, all hours | Poisson deviance, all hours | MAE, weather-event hours | Poisson deviance, weather-event hours |
|---|---|---|---|---|
| Same hour last week | 1.961 | 9.684 | 2.358 | 11.575 |
| Historical mean (mode x day type x hour) | 1.732 | 1.823 | 1.912 | 2.089 |
| Negative binomial + weather | 1.553 | 1.618 | 1.900 | 1.843 |
| XGBoost, no weather | 1.493 | 1.527 | 1.777 | 1.855 |
| XGBoost + weather | 1.441 | 1.480 | 1.722 | 1.650 |
| ANN (PyTorch) + weather | 1.434 | 1.473 | 1.750 | 1.690 |

Adding weather to XGBoost lowers test deviance by 0.047 [95% CI 0.023, 0.080] over all hours and by 0.206 [0.024, 0.478] in weather-event hours.

Daily totals (sum of hourly forecasts), mean absolute error in delays per day:

| Mode | Same hour last week | Historical mean (mode x day type x hour) | Negative binomial + weather | XGBoost, no weather | XGBoost + weather | ANN (PyTorch) + weather |
|---|---|---|---|---|---|---|
| subway | 7.49 | 8.36 | 5.83 | 5.60 | 5.36 | 5.63 |
| bus | 31.56 | 39.22 | 26.91 | 26.40 | 21.50 | 20.93 |
| streetcar | 8.15 | 8.63 | 6.72 | 6.07 | 5.96 | 5.78 |

## Table B6. Operational forecasting model (calendar and weather inputs only), test period January-October 2026

| Target | Model | MAE | RMSE | Poisson deviance |
|---|---|---|---|---|
| n_incidents | xgboost (calendar + weather) | 1.846 | 2.773 | 1.580 |
| n_incidents | xgboost (calendar only) | 1.892 | 2.901 | 1.671 |
| n_incidents | historical mean (mode x weekend x hour, 2023-25) | 1.853 | 2.850 | 1.642 |
| n_delays | xgboost (calendar + weather) | 1.470 | 2.395 | 1.499 |
| n_delays | xgboost (calendar only) | 1.504 | 2.502 | 1.572 |
| n_delays | historical mean (mode x weekend x hour, 2023-25) | 1.486 | 2.458 | 1.552 |
| delay_min_total | xgboost (calendar + weather) | 42.354 | 109.780 | nan |
| delay_min_total | xgboost (calendar only) | 45.326 | 111.115 | nan |
| delay_min_total | historical mean (mode x weekend x hour, 2023-25) | 43.188 | 108.716 | nan |

Note on the served API (as of 2026-12-05): the live `/predict` endpoint uses these settings for n_incidents and n_delays, retrained daily. For delay_min_total it keeps the data pipeline's own grid-searched Tweedie model, which had lower Poisson deviance in 2026 (61.7 vs 67.1) and smaller errors in snowy hours, and is lighter to serve. Served holdout metrics: GET /model or docs/API_GUIDE.md in the ttc-weather repository.

## References
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785-794). https://doi.org/10.1145/2939672.2939785
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735-1780. https://doi.org/10.1162/neco.1997.9.8.1735
- Tian, X., Lu, C., Song, Z., An, C., Wan, S., Peng, H., Feng, Q., & Chen, Z. (2024). Quantifying weather-induced unreliable public transportation service in cold regions under future climate model scenarios. *Sustainable Cities and Society, 113*, 105660. https://doi.org/10.1016/j.scs.2024.105660
