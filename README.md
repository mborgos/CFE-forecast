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

The scripts, `data_collection.py` included, are in `src/`, run as `python src/<script>.py`. They find `config.env`, `data/` and `results/` in the repository folder wherever they are run from. Each forecasting script keeps its own models; what they share is in two modules:
- `src/utils.py`: the settings every script uses (forecast horizon, test and validation months, quantiles, `SPECIAL_REGION`), loading the %CFE series and the GFS weather (with the repairs below), the forecast windows, the naive baselines, the scores, and the command-line and output helpers;
- `src/plots.py`: the figure style, one fixed colour per model, and the charts the scripts share.

## 7-day baseline

`src/cfe_7day_baseline.py` sets the bar for 7-day forecasts of the carbon-free energy share (%CFE). It reads the `<REGION>_lifecycle_emissions.csv` files that `data_collection.py electricity` writes to `data/`, and scores every region it finds. It does not use the weather.

Models, all trained on historical lags only:
 
- **last day** and **7-day mean**: naive baselines that repeat yesterday, or the average of the last 7 days, hour by hour;
- **XGBoost**: predicts the correction to the 7-day mean, with one model for day 1 and one for days 2-7;
- **LightGBM**: predicts %CFE directly, with one model for all 7 days;
- **LightGBM quantile**: predicts the 10th, 50th and 90th percentiles of %CFE directly. The median is its point forecast, and the 10th-90th range is an 80% interval.


The last 6 months of the data are the test period and the 6 months before are for validation (early stopping), so each region needs well over a year of data.

### Run
```bash
python src/cfe_7day_baseline.py
```

**Settings.** Command-line options:
- `--regions CISO DE ...`: regions to score (default: every region in `data/`).
- `--start 2023-01-01`, `--end 2025-06-30`: the period of data to use (default: all available).
- `--models xgboost lightgbm lightgbm-quantile`: the learned models to run (default: all three). 
- `--save-forecasts`: also save every forecast to `forecasts/<REGION>_forecasts.csv`.

The forecast horizon, the test and validation months, the quantiles and `SPECIAL_REGION` are constants at the top of `src/utils.py`, shared by every script; the model parameters are at the top of `src/cfe_7day_baseline.py`.

**Output:** tables in the terminal. In `results/cfe_7day_baseline/`:
- `scores_by_day.csv`: MAE, RMSE and bias for each region, model and forecast day;
- `forecasts/<REGION>_forecasts.csv`, only with `--save-forecasts`: every test forecast, one row per forecast start and hour ahead, with the actual %CFE and one column per model (plus the LightGBM 10th and 90th percentiles);
- `quantile_scores_by_day.csv`: for LightGBM quantile, the pinball loss of each quantile and the coverage and width of the 80% interval;
- three figures: an example forecast and the error by hour ahead for one region (`SPECIAL_REGION` in `src/utils.py`, if it is among those scored), and the error of every region.

## 7-day XGBoost with weather

`src/cfe_7day_weather.py` adds the GFS forecasts that `data_collection.py weather` writes to the baseline's XGBoost. It keeps the same target, the same two models, parameters, training windows and early stopping, and adds 11 inputs on top of the 46 lag features:

- **weather at the target hour** (5): forecast wind speed, temperature, dew point, solar radiation and precipitation;
- **weather against the last 7 days** (5): each of those minus its mean at the same hour of day over the 7 days of history. For the history it uses each day's own run at leads 0-23;
- **forecast lead** (1): hours from the run to the target time.

It fits the lag-only XGBoost again in the same run and scores both, with the two naive baselines, on the same test windows.

**Which run each forecast uses.** It follows CarbonCast's convention: a forecast starting on day D uses the 00 UTC GFS run of day D, whose leads 0-167 cover the 7 days exactly. That run is published about 4-5 hours after 00 UTC, so the scores are slightly optimistic compared with a forecast issued at 00 UTC in real time. Training forecasts start at every hour, so their last hours fall past lead 167 and have no weather (missing values, which XGBoost handles).

**Repairs, done when loading** (by `utils.load_weather`, for every script that uses the weather). The data files are not changed.
- Solar radiation and precipitation come from GFS as alternating 3- and 6-hour averages (totals). The 6-hour values are turned into 3-hour ones.
- A run missing from the download, which `data_collection.py` fills with the previous day's run (24 h off), is treated as missing.

It reads `weather_data/<REGION>_aggregated_weather_data.csv`, whose timestamps are the times the forecasts are for. `<REGION>_weather_forecast.csv` holds the same numbers labelled one day early, in CarbonCast's model-input format.

```bash
python src/cfe_7day_weather.py                       # every region with electricity and weather data
python src/cfe_7day_weather.py --regions CISO DE     # --start, --end and --save-forecasts as in the baseline
```

**Output:** tables in the terminal. In `results/cfe_7day_weather/`:
- `scores_by_day.csv`;
- `all_regions_mae.png` and, for `SPECIAL_REGION`, `<REGION>_example_forecast.png` (on the region's local time), as in the baseline;
- in `by_region/`, for every region:
  - `<REGION>_error_by_hour.png`: error by hour ahead, with the target's time of day in UTC and local time under the axis;
  - `<REGION>_error_by_hour_of_day.png`: error by the local hour of day of the target, all 7 forecast days together;
- `all_regions_error_by_hour_of_day.png` (one panel per region: 7-day mean and both XGBoost models) and `mae_by_hour_of_day.csv` (every region and model). Time zones are those in `data_collection.py`, except MISO, which is shown in Central time;
- for `SPECIAL_REGION`, `<REGION>_weather_importance.csv`: each weather feature's share of the total gain.

## 7-day Chronos-2

`cfe_7day_chronos.py` forecasts the same 168 hours from the same test windows with [Chronos-2](https://github.com/amazon-science/chronos-forecasting), a pretrained time-series model, used zero-shot: it is not trained or tuned on this data. Like the baseline, it is given the %CFE series alone, with no calendar and no weather. Three variants:

- **Chronos-2** (`amazon/chronos-2`, 120M parameters) and **Chronos-2 small** (`autogluon/chronos-2-small`, 28M): given up to 8192 hours (~341 days) of %CFE before the forecast start;
- **Chronos-2 (7 days)**: the base model given only the 168 hours of history that the baseline models see, which shows how much of its score comes from the longer history.

Each forecasts the 10th, 50th and 90th percentiles. The median is its point forecast and the 10th-90th range an 80% interval, scored like LightGBM quantile. Chronos-2 was released on 20 Oct 2025, so test periods after that date cannot have been in its training data.

It computes the naive baselines itself and reads the learned baselines' test forecasts from `results/cfe_7day_baseline/forecasts/`, after checking that they are for the same test windows. They are not refitted in the same run: on macOS, torch and LightGBM/XGBoost bring two different OpenMP runtimes, and a process that uses both crashes. Run the baseline first, with the same `--regions`, `--start` and `--end`; without its forecasts, Chronos is compared with the naive baselines only.

```bash
python src/cfe_7day_baseline.py --save-forecasts
python cfe_7day_chronos.py                       # --regions, --start, --end and --save-forecasts as in the baseline
```

The weights (about 0.6 GB for both sizes) are downloaded from Hugging Face on the first run. It runs on a CUDA GPU or Apple's MPS when there is one, on the CPU otherwise: about 20 s per region on an Apple M4.

**Output:** tables in the terminal: every model's scores, each Chronos model against the best naive baseline, each learned model and the best baseline of each region (by region, by forecast day, and the mean over regions with the number of regions where Chronos is better), and the quantile scores. In `results/cfe_7day_chronos/`:
- `scores_by_day.csv` and `quantile_scores_by_day.csv` (pinball loss, coverage and width for the Chronos models and LightGBM quantile);
- the same three figures as the baseline, with the Chronos-2 80% interval in the example forecast.

## 7-day Chronos-2 with weather

`cfe_7day_chronos_weather.py` gives Chronos-2 the five GFS variables that `cfe_7day_weather.py` uses (wind speed, temperature, dew point, solar radiation, precipitation) as covariates, still zero-shot:

- **past covariates**: each variable over the hours of the context, from each day's own run at leads 0-23;
- **future covariates**: each variable for the 168 hours ahead, from the 00 UTC run of the start day.

Chronos-2 is not told how %CFE depends on the weather: it infers that from the context, where it sees both. The weather is loaded with the same repairs and the same run convention as in `cfe_7day_weather.py`, so the scores are slightly optimistic in the same way.

It runs Chronos-2 with and without the weather on the same test windows and reads XGBoost and XGBoost + weather from the forecasts that `cfe_7day_weather.py --save-forecasts` saves:

```bash
python src/cfe_7day_weather.py --save-forecasts
python cfe_7day_chronos_weather.py               # --regions, --start, --end and --save-forecasts as in the baseline
```

With the five covariates, each forecast is six series of up to 8192 hours: about 80 s per region on an Apple M4, so about 30 minutes for the 22 regions. Avoid running it next to the XGBoost scripts: together they run out of memory and slow down many times over.

**Output:** tables in the terminal: every model's scores, and the MAE of Chronos-2 + weather against Chronos-2, of XGBoost + weather against XGBoost, and of Chronos-2 + weather against XGBoost + weather and the best naive baseline. In `results/cfe_7day_chronos_weather/`: `scores_by_day.csv`, `quantile_scores_by_day.csv` and the same three figures as the baseline.


