# Probabilistic %CFE forecasting
## Install

Python 3.12 or newer (the pinned numpy needs it).

```bash
pip install -r requirements.txt
```
On macOS, XGBoost also needs the OpenMP runtime: `brew install libomp`.

## Data collection

`src/data_collection.py` downloads, for one or many regions:

- **electricity**: hourly generation per source from EIA (US), ENTSO-E (Europe) and
  Open Electricity (Australia), plus carbon intensity and emissions files;
- **weather**: NOAA GFS 0.25° forecasts from the public AWS bucket (no account needed),
  averaged over each region's bounding box, with a **168 h** horizon.

CarbonCast (https://github.com/carbonfirst/CarbonCast) was used as a reference while writing this code, and parts of it are adapted from CarbonCast. CarbonCast itself is not needed to run it. All times are UTC.

### Configure

To download the data create a `config.env` file in the repository folder, next to `config_template.env` (or set the same names as environment variables):

```
EIA_API_KEY=...                 # US regions (https://www.eia.gov/opendata/)
ENTSOE_API_KEY=...              # European regions (ENTSO-E Transparency Platform)
OPENELECTRICITY_API_KEY=...     # Australian regions (https://platform.openelectricity.org.au)
DOWNLOADED_REGIONS=CISO,DE,PL   # comma separated; empty = all 22 regions
START=2026-01-01                # first day
END=2026-01-31                  # last day
OUT_DIR=data                    # default: data, in the repository folder (the forecast scripts read data/)
GFS_RESOLUTION=0p25             # 0p25, 0p50 or 1p00
```

Weather needs no key, while electricity needs only the key of the providers your regions use.

Regions available: CISO, PJM, ERCO, ISNE, NYISO, FPL, BPAT, MISO, SWPP, SOCO, DE, NL, ES, SE, PL, FR, BE, FI, DK-DK2,
AUS_QLD, AUS_NSW, AUS_SA.

Created `config.env` is for the data downloading purpose only.

### Run

```bash
python src/data_collection.py electricity
python src/data_collection.py weather
```

Failed requests are retried, and finished days are cached, so after an interruption run the same command.

## Forecasting code

Every model is run through one entry point, `src/main.py`:

```bash
python src/main.py baseline                  # naive baselines, XGBoost, XGBoost + weather, LightGBM, LightGBM quantile
python src/main.py tft train                 # Temporal Fusion Transformer: train | evaluate | forecast
python src/main.py carboncast train          # two-tier CarbonCast: train | evaluate | forecast | retrain-tier2
python src/main.py -h                        # the models; python src/main.py MODEL -h for a model's options
```

It finds `data/`, `configs/` and `results/` in the repository folder wherever it is run from (`data_collection.py`, also in `src/`, finds `config.env` the same way). [`src/README.md`](src/README.md) describes the code and how to add a model. The code is split so that each model's file holds only that model:
- `src/cfe_7day_baseline.py`, `src/cfe_7day_tft.py`, `src/cfe_7day_carboncast.py`: the models, their features, training and forecasts;
- `src/main.py`: the command line; it runs the chosen model and passes its forecasts to the report. It imports only that model's file (on macOS, XGBoost and LightGBM must not be loaded together with torch);
- `src/report.py`: the output of a run, the same for every model: the tables in the terminal, the CSVs and the figures in `results/cfe_7day_<model>/`;
- `src/plots.py`: every figure, the figure style and one fixed colour per model;
- `src/utils.py`: what the models share: the settings every model uses (forecast horizon, test and validation months, quantiles, `SPECIAL_REGION`), loading the %CFE series, the generation and the GFS weather (with the repairs below), the forecast windows, the naive baselines, the scores, loading the settings files, and the command-line and output helpers.

**Settings files.** The hyperparameters of each model are in `configs/<model>.json` (in `baseline.json`, XGBoost and XGBoost + weather share one set of XGBoost parameters, so the two stay identical apart from the weather). Every key must be there; `--config other.json` runs a model with another file, e.g. a copy with one value changed. The settings shared by every model stay at the top of `src/utils.py`.

## 7-day baseline

`src/cfe_7day_baseline.py` sets the bar for 7-day forecasts of the carbon-free energy share (%CFE). It reads the `<REGION>_lifecycle_emissions.csv` files that `data_collection.py electricity` writes to `data/`, and scores every region it finds.

Models, all trained on historical lags; XGBoost + weather also on the GFS forecasts:
 
- **last day** and **7-day mean**: naive baselines that repeat yesterday, or the average of the last 7 days, hour by hour;
- **XGBoost**: predicts the correction to the 7-day mean, with one model for day 1 and one for days 2-7;
- **XGBoost + weather**: the same XGBoost with 11 weather inputs added (see below);
- **LightGBM**: predicts %CFE directly, with one model for all 7 days;
- **LightGBM quantile**: predicts the 10th, 50th and 90th percentiles of %CFE directly. The median is its point forecast, and the 10th-90th range is an 80% interval.


The last 6 months of the data are the test period and the 6 months before are for validation (early stopping), so each region needs well over a year of data.

### Run
```bash
python src/main.py baseline
```

**Settings.** Command-line options:
- `--regions CISO DE ...`: regions to score (default: every region in `data/`).
- `--start 2023-01-01`, `--end 2025-06-30`: the period of data to use (default: all available).
- `--models xgboost xgboost-weather lightgbm lightgbm-quantile`: the learned models to run (default: all four). With `xgboost-weather`, only regions with weather data are scored.
- `--save-forecasts`: also save every forecast to `forecasts/<REGION>_forecasts.csv`.
- `--by-region`: also chart every region's error by hour ahead and by hour of day (see below).
- `--config FILE`: settings file (default `configs/baseline.json`: the XGBoost and LightGBM parameters, the most trees and the early-stopping patience).

The forecast horizon, the test and validation months, the quantiles and `SPECIAL_REGION` are constants at the top of `src/utils.py`, shared by every model.

**Output:** tables in the terminal. In `results/cfe_7day_baseline/`:
- `scores_by_day.csv`: MAE, RMSE and bias for each region, model and forecast day;
- `forecasts/<REGION>_forecasts.csv`, only with `--save-forecasts`: every test forecast, one row per forecast start and hour ahead, with the actual %CFE and one column per model (plus the LightGBM 10th and 90th percentiles);
- `quantile_scores_by_day.csv`: for LightGBM quantile, the pinball loss of each quantile and the coverage and width of the 80% interval;
- three figures: an example forecast and the error by hour ahead for one region (`SPECIAL_REGION` in `src/utils.py`, if it is among those scored), and the error of every region;
- with XGBoost + weather, for `SPECIAL_REGION`, `<REGION>_weather_importance.csv`: each weather feature's share of the total gain; with XGBoost too, the terminal tables compare the two directly;
- with `--by-region`:
  - in `by_region/`, for every region, `<REGION>_error_by_hour.png` (error by hour ahead, with the target's time of day in UTC and local time under the axis) and `<REGION>_error_by_hour_of_day.png` (error by the local hour of day of the target, all 7 forecast days together);
  - `all_regions_error_by_hour_of_day.png` (one panel per region) and `mae_by_hour_of_day.csv` (every region and model). Time zones are those in `data_collection.py`, except MISO, which is shown in Central time.

### XGBoost + weather

It adds the GFS forecasts that `data_collection.py weather` writes to the baseline's XGBoost. It keeps the same target, the same two models, parameters, training windows and early stopping, and adds 11 inputs on top of the 46 lag features:

- **weather at the target hour** (5): forecast wind speed, temperature, dew point, solar radiation and precipitation;
- **weather against the last 7 days** (5): each of those minus its mean at the same hour of day over the 7 days of history. For the history it uses each day's own run at leads 0-23;
- **forecast lead** (1): hours from the run to the target time.

**Which run each forecast uses.** It follows CarbonCast's convention: a forecast starting on day D uses the 00 UTC GFS run of day D, whose leads 0-167 cover the 7 days exactly. That run is published about 4-5 hours after 00 UTC, so the scores are slightly optimistic compared with a forecast issued at 00 UTC in real time. Training forecasts start at every hour, so their last hours fall past lead 167 and have no weather (missing values, which XGBoost handles).

**Repairs, done when loading** (by `utils.load_weather`, for every model that uses the weather). The data files are not changed.
- Solar radiation and precipitation come from GFS as alternating 3- and 6-hour averages (totals). The 6-hour values are turned into 3-hour ones.
- A run missing from the download, which `data_collection.py` fills with the previous day's run (24 h off), is treated as missing.

It reads `weather_data/<REGION>_aggregated_weather_data.csv`, whose timestamps are the times the forecasts are for. `<REGION>_weather_forecast.csv` holds the same numbers labelled one day early, in CarbonCast's model-input format.

```bash
python src/main.py baseline --models xgboost xgboost-weather --by-region   # XGBoost with and without the weather, error charts of every region
```

## 7-day Temporal Fusion Transformer

`src/cfe_7day_tft.py` forecasts the same 168 h of %CFE with a Temporal Fusion Transformer (Lim et al., 2021), on the same test and validation periods and with the same scores as the scripts above.

**Inputs**, as in CarbonCast:
- the **past 168 h of generation**: the share of each source (coal, gas, oil, nuclear, hydro, solar, wind, geothermal, biomass, other) in total generation, and %CFE;
- the **GFS weather forecast for the next 168 h**: wind speed, temperature, dew point, solar radiation and precipitation, from `utils.load_weather` (with its repairs);
- the calendar of every hour (hour of day, day of week, day of year), and the region. One model is trained for all regions together.

**Output**: for each of the next 168 hours, the 10th, 50th and 90th percentiles of %CFE. The 50th is the forecast and the 10th-90th range an 80% interval. The network predicts the change from the 7-day mean (the mean of the same hour over the past 7 days, also one of its inputs), as XGBoost does, so it follows the recent level of %CFE rather than the levels of earlier years; the forecast is the 7-day mean plus that change. The quantiles are clipped to 0-100 and sorted so they do not cross.

**Training**: pinball (quantile) loss, on windows starting at 00, 06, 12 and 18 UTC. Early stopping on the validation period, then a refit on training + validation with the best number of epochs (as for XGBoost and LightGBM). The model is written out in plain PyTorch inside the script (variable selection networks, gated residual networks, LSTM encoder-decoder, static enrichment, interpretable multi-head attention).

**Weather.** The same run as XGBoost + weather: a forecast starting on day D uses the 00 UTC run of day D (`"weather_delay_hours": 6` in the settings file uses only runs issued at least 6 h before the forecast start, i.e. what an operational forecast issued at 00 UTC would have). Training windows starting after 00 UTC run past lead 167; their last hours repeat the run's values from 24 h earlier. A network needs a value everywhere, so a run missing from the download is replaced by the previous day's run, 24 h further ahead.

### Run
Three commands: `train` (the default), `evaluate` and `forecast`.
```bash
python src/main.py tft train                      # train, save the model, score it
python src/main.py tft evaluate                   # score the saved model again, without training
python src/main.py tft forecast DE                # the next 168 h after the last hour of data
python src/main.py tft forecast DE --at "2026-03-01 00:00"
```
A GPU is used when available. On a CPU one epoch over all regions takes several minutes; use `--regions` to try it on a few.

**Settings.**
- `train`: `--regions`, `--start`, `--end`, `--save-forecasts` as in the baseline (regions without weather data, or with too little data, are skipped); `--config FILE` (default `configs/tft.json`); `--no-evaluate` to only train and save.
- `evaluate`: `--regions` (default: all regions of the model), `--save-forecasts`. It uses the same data period as in training, so the test period is the one the model never saw, and stops if the data files no longer cover it.
- `forecast REGION`: `--at TIME`, any whole hour with 168 h of data before it and its GFS run in the weather file (default: the hour after the last hour of data); `--out CSV`. The CSV has the forecast (median), the 10th and 90th percentiles and, where the data already has it, the actual %CFE.
- All commands: `--model PATH` (default `results/cfe_7day_tft/tft_model.pt`), `--device cpu|cuda|mps`.

`configs/tft.json`: `weather_delay_hours` (see above), `train_start_hours` (the UTC hours at which training windows start; `[0, 1, ..., 23]` matches the other models but costs more computation), the network size (`d_model`, `n_heads`, `lstm_layers`, `dropout`), `learning_rate`, `batch_size`, `max_epochs`, `patience` (early stopping), `grad_clip`, `refit` (train again on training + validation; `false` takes about half the time) and `seed`. The saved model keeps the settings it was trained with, so `evaluate` and `forecast` don't depend on the file.

**From Python** (with `src/` on the path):
```python
import cfe_7day_tft as tft
m = tft.train_model(tft.Config.load(), ["DE", "PL"])     # or: m = tft.load_model("results/cfe_7day_tft/tft_model.pt")
tft.save_model(m, "my_tft.pt")
test, importance = tft.test_forecasts(m)                # the test-period forecasts of each region
fc = tft.forecast(m, "DE")                              # one row per hour of the next 168 h
```

**Output** of `train` and `evaluate`: tables in the terminal, with the last results of the baseline and CarbonCast models for comparison if they exist. In `results/cfe_7day_tft/`:
- `tft_model.pt`: the trained model (weights, regions, weather scaling, data period);
- `scores_by_day.csv` and `quantile_scores_by_day.csv`, in the same format as the baseline's;
- `variable_importance.csv` and `variable_importance.png`: the TFT's mean variable selection weights over the test forecasts;
- `forecasts/<REGION>_forecasts.csv`, only with `--save-forecasts`; `forecast` writes `forecasts/<REGION>_forecast_<START>.csv`;
- `all_regions_mae.png` and, for `SPECIAL_REGION`, `<REGION>_example_forecast.png` (with the 80% interval) and `<REGION>_error_by_hour.png`.

## 7-day two-tier CarbonCast

`src/cfe_7day_carboncast.py` is a PyTorch port of [CarbonCast](https://github.com/carbonfirst/CarbonCast)'s two-tier model (`firstTierForecasts.py`, `secondTierForecasts.py`), with a 168 h horizon and %CFE instead of carbon intensity as the target. Test and validation periods and scores are those of the other scripts; the weather is the TFT's.

- **Tier 1, generation of each source** (one model per region and source): a small neural network (Dense 50 → 34 → 24). It takes the last 24 h of the source's generation and date features; solar, wind and hydro also get the GFS forecast for the 24 h being predicted. It predicts the next 24 h, then is rolled forward 7 times on its own forecasts to cover 168 h.
- **Tier 2, %CFE** (one model per region): a CNN-LSTM. It takes the last 24 h of %CFE and date features, plus, for the 24 h being predicted, the weather forecast and the tier-1 forecast of every source. Rolled forward 7 times like tier 1.
- **Tier 2 learns from real tier-1 forecasts.** As in CarbonCast, tier 1 is retrained every 6 months on all earlier data and forecasts only the 6 months that follow, so every tier-1 forecast tier 2 trains, validates and is tested on was made without seeing the actual generation. Tier 1 needs 12 months of data before its first forecasts, and tier 2 needs 6 months of those forecasts before the validation period: with 6 months of validation and 6 of test, a region needs at least 30 months of data. Shorter regions are skipped.

The script scores two models: **CarbonCast** (both tiers) and **CarbonCast tier 1**, %CFE computed directly from the tier-1 source forecasts (carbon-free sources / all sources).

Differences from CarbonCast: the 168 h horizon; batch sizes of 64 (tier 1) and 32 (tier 2) instead of 10, several times faster (set `batch_size` of `tier1` and `tier2` in `configs/carboncast.json` to 10 to match exactly); no day-ahead solar/wind forecasts for day 1; one training run per model instead of 3.

### Run
Four commands: `train` (the default), `evaluate`, `forecast` and `retrain-tier2`.
```bash
python src/main.py carboncast train --regions DE PL   # train both tiers, save the models, score them
python src/main.py carboncast evaluate                # score the saved models again, without training
python src/main.py carboncast forecast DE             # the 168 h from the last 00 UTC with data before it
python src/main.py carboncast forecast DE --at 2026-03-01
python src/main.py carboncast retrain-tier2           # new tier 2 on the saved tier-1 forecasts, then score
```
The networks are small and run on the CPU by default (`--device cuda` to change). Tier 1 trains one network per source for every 6-month block, so a region with 5 years of data trains about 80, and all regions together can take a few hours. Only training is slow: the saved file keeps the tier-1 forecasts of every block, so `evaluate` and `retrain-tier2` don't retrain tier 1.

**Settings.**
- `train`: `--regions`, `--start`, `--end`, `--save-forecasts`, `--config FILE` (default `configs/carboncast.json`), `--no-evaluate`.
- `evaluate`, `retrain-tier2`: `--regions` (default: all saved regions), `--save-forecasts`. `retrain-tier2` takes the `tier2` settings and `seed` of `--config FILE` (default `configs/carboncast.json`) and keeps everything else of the saved models; `--out PATH` saves the new models elsewhere (default: overwrite). Both use the data period of training and stop if the data files no longer cover it.
- `forecast REGION`: `--at DAY`, 00 UTC of a day with 24 h of data before it and its GFS run in the weather file; `--out CSV`. It uses the tier-1 networks of the last block, trained on all data before the test period. The CSV has the two-tier forecast, %CFE from tier 1 alone, the tier-1 forecast of every source (MW) and, where the data already has it, the actual %CFE.
- All commands: `--model PATH` (default `results/cfe_7day_carboncast/carboncast_models.pt`), `--device`.

`configs/carboncast.json`: `weather_delay_hours`, the tier-1 blocks (`tier1_block_months`, `min_tier1_train_months`, `min_tier2_train_months`, `tier1_val_days`), the `weather_sources` that tier 1 gives the weather, the `tier1` and `tier2` network and training settings (CarbonCast's, except the batch sizes) and `seed`. The saved models keep the settings they were trained with.

**From Python** (with `src/` on the path):
```python
import cfe_7day_carboncast as cc
cfg = cc.Config.load()
models = cc.train_model(cfg, ["DE", "PL"])    # or: models = cc.load_model("results/cfe_7day_carboncast/carboncast_models.pt")
cc.save_model(models, "my_carboncast.pt")
test = cc.test_forecasts(models["DE"])
fc = cc.forecast(models["DE"], "2026-03-01")
models["DE"] = cc.retrain_tier2(models["DE"], cfg)
```

**Output** of `train`, `evaluate` and `retrain-tier2`: tables in the terminal, with the last results of the baseline and TFT models for comparison if they exist. In `results/cfe_7day_carboncast/`:
- `carboncast_models.pt`: the trained models of every region (tier-1 networks, tier-1 forecasts of every block, tier-2 network, scaling, data period);
- `scores_by_day.csv`, in the same format as the baseline's, and `tier1_scores_by_day.csv`: error of the tier-1 source forecasts, in MW and relative to the source's mean generation;
- `forecasts/<REGION>_forecasts.csv` and `forecasts/<REGION>_tier1_forecasts.csv`, only with `--save-forecasts`; `forecast` writes `forecasts/<REGION>_forecast_<DAY>.csv`;
- `all_regions_mae.png` and, for `SPECIAL_REGION`, `<REGION>_example_forecast.png` and `<REGION>_error_by_hour.png`.

