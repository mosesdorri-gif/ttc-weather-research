# Weather and TTC Service Reliability: Analysis Notebooks

Sample: TTC delay records, January 2014 to October 2026 (1.26 million incidents), merged with hourly Open-Meteo historical weather (ERA5 and ERA5-Land reanalysis, with the ECMWF IFS analysis from 2017). Test period throughout: January to October 2026, untouched during model development.

## Contents

| Folder | Notebook | Content |
|---|---|---|
| `part_I_incident_level_reproducibility/` | `TTC_partI_incident_level_reproducibility.ipynb` | **Part I. Incident-Level Delay Prediction and Climate Trends: A Reproducibility Assessment.** Reproduces the historical analysis of Tian et al. (2024): Mann-Kendall trends, snow density ridge regression, LSTM/DT/RF/SVR on individual delays. Adds training-mean baselines, a chronological split and a 2026 extension. |
| `part_II_weather_transit_reliability/` | `TTC_partII_weather_transit_reliability.ipynb` | **Part II. Weather and Transit Reliability: Evidence from Toronto Transit Commission Delay Records.** Negative binomial inference, thresholds, XGBoost grid search, PyTorch ANN with regularisation study, weather regimes, route clusters, GIS maps, spatio-temporal CNN, spatial weather regression. |
| `appendix_high_delay_classification/` | `TTC_appendix_high_delay_classification.ipynb` | **Appendix. Classification of High-Delay Hours and Days.** Next-hour and day-ahead classifiers with lagged features. |
| (this folder) | `predictive_performance_benchmarks.md` | Tables B1 to B6: predictive performance of all models, with the reported values of Tian et al. where a matched design exists. |

Each folder holds one notebook, saved with all outputs (figures included) so it reads on GitHub and still runs top to bottom, and the `tables/` it exports; running a notebook also writes its `figures/`. The deployed forecasting model is trained by `../scripts/train_model.py` and `../scripts/train_lines.py`.

## Running in Colab

1. Open the notebook in Colab (File > Open notebook > GitHub, `mosesdorri-gif/ttc-weather-research`) or upload it and choose Runtime > Change runtime type > T4 GPU. PyTorch and XGBoost use the GPU automatically; the notebooks also run on CPU.
2. Run all. Data are fetched from the `ttc_weather` module or the live API (`DATA_SOURCE` in Section 0).
3. For a fast check, set `QUICK_RUN = True` in Section 0 (smaller grids, fewer seeds and epochs).

Approximate run times: Part II about 30 minutes on 4 CPU cores (expect 15 to 20 minutes on a Colab T4, about 8 with `QUICK_RUN`); Part I about 13 minutes; Appendix about 10 minutes.

