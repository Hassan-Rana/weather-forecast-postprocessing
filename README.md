# 🌡️ Post-processing 2 m temperature forecasts with neural networks

Raw weather-model forecasts have systematic errors, especially in the Alps, where the model's
smoothed terrain differs from the real height of a station. This project trains small **Keras**
networks that learn to correct the forecasts for four Austrian stations. First they predict a single
corrected temperature; then they predict a full **probability distribution**, so the forecast also
says how uncertain it is.

* **Data:** EUPPBench, ECMWF high-resolution forecast (HRES) and 51-member ensemble, lead times up to
  5 days, stations **Bregenz, Feldkirch, Warth and Galtür**
* **Training year:** 2017 · **Test year:** 2018 (never used for model selection)
* **Notebook:** [`weather_postprocessing.ipynb`](weather_postprocessing.ipynb), with all outputs and figures

## Results (test year 2018)

| Station | MSE raw HRES | MSE raw ensemble mean | **MSE network** | CRPS raw ensemble | **CRPS DRN** |
|---|---:|---:|---:|---:|---:|
| Bregenz   |  6.95 | 11.87 | **5.12** | 2.40 | **1.25** |
| Feldkirch | 19.86 | 27.81 | **6.47** | 4.23 | **1.42** |
| Warth     | 14.54 | 17.48 | **5.11** | 3.01 | **1.25** |
| Galtür    | 31.49 | 27.01 | **5.66** | 4.07 | **1.35** |

MSE in K², CRPS in K (lower is better for both).

* The corrected forecast has **26–82 % lower squared error** than the raw HRES forecast. The gain is
  largest at the mountain stations Galtür and Feldkirch, where raw forecasts are most biased.
* The distributional network (DRN) halves to thirds the CRPS of the raw 51-member ensemble
  (**−48 % to −67 %**), so its probability forecasts are much sharper and better calibrated.
* A DRN retrained every month on a rolling window works best with a full year of history:
  mean CRPS 2.97 K (60 days) → 2.21 K (120) → 1.53 K (240) → **1.16 K (365 days)**.

## What the notebook does

| Part | Content |
|---|---|
| Week 1 | Load the data, look at raw HRES / control / ensemble-mean errors, 2017/2018 split, MSE |
| Week 2 | Keras network that corrects the forecast: inputs scaled on 2017 only, 15 % validation split, lead time as a learned **embedding**, EarlyStopping + ModelCheckpoint, 8 experiments chosen by **validation** loss |
| Week 3 | Extra predictors (total cloud cover, 10 m wind) for Bregenz, saved predictions, rank histogram |
| Week 4 | **CRPS**, and a **distributional regression network (DRN)** that outputs the mean and spread of a normal distribution, trained directly on the CRPS |
| Week 5 | Evaluating the predictive distribution (CRPS by lead time, quantile bands of the DRN vs the raw ensemble, interval coverage), DRN with a **rolling training window** (60 / 120 / 240 / 365 days) |
| All stations | The same pipeline for Bregenz, Feldkirch, Warth and Galtür |

Bregenz experiments (test MSE; the raw HRES MSE is 6.95):

| # | Inputs | Hidden layers | Test MSE |
|---|---|---|---:|
| 1 | HRES only | 16 | 5.10 |
| 2 | HRES + lead-time embedding | 16 | 4.66 |
| 3 | base features + lead time | 32-16 | **4.14** |
| 4 | + day of year | 32-16 | 4.45 |
| 5 | + all 51 members, dropout | 64-32 | 4.36 |
| 6 | bigger net | 64-64-32 | 4.52 |
| 7 | + cloud cover and wind | 32-16 | 4.46 |
| 8 | + cloud cover and wind, bigger net | 64-64-32 | 4.31 |

The final model is chosen by validation loss, not by test MSE, so the test year stays unseen.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook weather_postprocessing.ipynb
```

The notebook finds the data in `data/` automatically. The rolling-window experiment trains 48 small
networks (a few minutes on a CPU); set `RUN_ROLLING = False` to skip it.

## Repository layout

```
weather_postprocessing.ipynb   the full project, weeks 1–5 + all stations
data/
  t2_station1-4.pickle         2 m temperature: observation, HRES, 51 ensemble members per station
  tcc_hres_station1.pickle     total cloud cover (Bregenz)
  wind10_hres_station1.pickle  10 m wind (Bregenz)
  ens_all.pickle               station metadata
outputs/
  *.weights.h5                 trained networks (experiments, DRNs, rolling model)
  all_stations_summary.csv     results table above
  predictions_bregenz_2018.csv, ensemble_crps_bregenz_2018.csv, rolling_drn_*days.csv
  experiment_notes.txt
```

## Data

EUPPBench, the European Post-Processing Benchmark dataset (Demaeyer et al., 2023, *Earth System
Science Data*, 15, 2635–2653), built from ECMWF forecasts and station observations.

Neural networks course project, MSc Data Science, University of Debrecen · Muhammad Hassan Rana
