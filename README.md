# Probabilistic %CFE forecasting
## Install

Python 3.12 or newer.

```bash
pip install -r requirements.txt
```
On macOS, XGBoost and LightGBM also needs the OpenMP runtime: `brew install libomp`.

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
OUT_DIR=data                    # default: data, in the repository folder (local forecasts read only data/)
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

Every baseline is run with `src/main.py`:

```bash
python src/main.py <baseline> [options]
```

| `<baseline>` | models | needs weather forecast | compared with the saved forecasts of |
|---|---|---|---|
| `baseline` | XGBoost, LightGBM, LightGBM quantile | no | |
| `weather` | XGBoost, XGBoost + weather | yes | |
| `chronos` | Chronos-2, Chronos-2 small, Chronos-2 (7 days) | no | `baseline` |
| `chronos_weather` | Chronos-2, Chronos-2 + weather | yes | `weather` |

All of them are also scored against the two naive baselines. Options:
- `--regions CISO DE ...`: regions to score (default: every region with the data the baseline needs).
- `--start 2023-01-01`, `--end 2025-06-30`: the period of data to use (default: all available).
- `--save-forecasts`: also save every forecast to `forecasts/<REGION>_forecasts.csv`.
- `--data auto|local|hf`: where the data comes from, see below (default: `auto`).
- `--models xgboost lightgbm lightgbm-quantile`: the learned models to run (default: all three). Only for `baseline`.

**Data.** With `--data auto`, a run reads `data/` if it holds what the run needs: electricity data, and weather for the baselines that use it, for every region in `--regions`, or for at least one region without `--regions`. Otherwise it uses the Hugging Face dataset `borgos/cfe-forecast`, which is downloaded once and cached. The two are never mixed in one run, and the first lines of the output say which one is used. `--data local` and `--data hf` force one of them.

**Hyperparameters** are in `configs/`, one file per model family: `xgboost.json` (used by `baseline` and `weather`), `lightgbm.json` and `chronos.json` (used by `chronos` and `chronos_weather`). The forecast horizon, the test and validation months, the quantiles and `SPECIAL_REGION` are shared by every baseline, at the top of `src/utils/settings.py`.

The code in `src/`:
- `main.py`: the command line, the list of baselines and their settings (`BASELINES`), and the run itself;
- `cfe_7day_baseline.py`: the XGBoost and LightGBM models, for `baseline` and `weather`;
- `cfe_7day_chronos.py`: Chronos-2, for `chronos` and `chronos_weather`. Like `cfe_7day_baseline.py`, it has a `predict` and a `predict_weather` function, which take the data of one region and return its test forecasts;
- `utils/`, the code the baselines share. Use it with `import utils` (e.g. `utils.load_region`), without knowing which file something is in:
  - `settings.py`: the shared settings, the names of the models, and small helpers for local times, messages and tables;
  - `cfe_data.py`: choosing the data folder, loading the %CFE series, and the train, validation and test periods and forecast windows;
  - `weather_data.py`: loading the GFS weather (with the repairs below) and lining it up with the forecast windows;
  - `forecasting.py`: what a baseline is given and returns, the naive baselines, and saving and reading back forecasts;
  - `scoring.py`: the scores;
- `reports.py`: the tables printed in the terminal and the CSV files;
- `plots.py`: the figures, and which of them each baseline gets (`FIGURES`);
- `data_collection.py`: downloads the data, see above.

To add a baseline, write a `predict` function for it in a `cfe_7day_*.py`, then add it to `BASELINES` in `main.py`, `REPORTS` in `reports.py` and `FIGURES` in `plots.py`, with a colour for each new model in `COLORS` and its name in `utils/settings.py`.

### Experiment tracking (Weights & Biases)

Every forecasting script (`src/cfe_7day_*.py`) takes `--wandb`, which logs the run to the team project [`MIMUW_TEAMPROJECT/cfe-forecast`](https://forge.coreweave.com/wandb/MIMUW_TEAMPROJECT/cfe-forecast). Once per machine, after `pip install -r requirements.txt`, run `wandb login` and paste the API key it asks for. Then, for example:

```bash
python src/cfe_7day_baseline.py --regions CISO DE --wandb --wandb-name "LightGBM num_leaves 31" --wandb-notes "fewer leaves against overfitting"
```

A run holds:
- **setup** (Overview tab, config): the command-line settings, the shared constants of `src/utils.py`, the model parameters, the Hugging Face dataset revision and the git commit (commit before a run you want to keep, so the commit says what code produced it);
- **data size:** the `data/regions` table, with for each region the hours in the training, validation and test periods, the number of test forecasts and the trees early stopping chose (the weather script adds the missing GFS runs and the % of test hours without weather), and its totals in the config (`data.train_hours` etc., also columns of the project's runs table);
- **figures:** the PNGs at the top of the script's results folder, under `figures/` in the run's Charts tab: for the baseline `all_regions_mae`, `<SPECIAL_REGION>_example_forecast` and `<SPECIAL_REGION>_error_by_hour`; for the weather script `all_regions_mae`, `all_regions_error_by_hour_of_day` and `<SPECIAL_REGION>_example_forecast` (not the per-region charts in `by_region/`); for the Chronos scripts the same kind of overview charts and the `<SPECIAL_REGION>` example and error by hour.

The scores themselves stay in the terminal and `results/`.

To try things without filling the team project, set `WANDB_PROJECT=<your-own-project>`. Details are in `src/tracking.py`.

## 7-day baseline

`src/cfe_7day_baseline.py` sets the bar for 7-day forecasts of the carbon-free energy share (%CFE). It reads the `<REGION>_lifecycle_emissions.csv` files that `data_collection.py electricity` writes, and scores every region it finds. It does not use the weather.

Models, all trained on historical lags only:
 
- **last day** and **7-day mean**: naive baselines that repeat yesterday, or the average of the last 7 days, hour by hour;
- **XGBoost**: predicts the correction to the 7-day mean, with one model for day 1 and one for days 2-7;
- **LightGBM**: predicts %CFE directly, with one model for all 7 days;
- **LightGBM quantile**: predicts the 10th, 50th and 90th percentiles of %CFE directly. The median is its point forecast, and the 10th-90th range is an 80% interval.


The last 6 months of the data are the test period and the 6 months before are for validation (early stopping), so each region needs well over a year of data.

### Run
```bash
python src/main.py baseline
```

**Output:** tables in the terminal. In `results/cfe_7day_baseline/`:
- `scores_by_day.csv`: MAE, RMSE and bias for each region, model and forecast day;
- `forecasts/<REGION>_forecasts.csv`, only with `--save-forecasts`: every test forecast, one row per forecast start and hour ahead, with the actual %CFE and one column per model (plus the LightGBM 10th and 90th percentiles);
- `quantile_scores_by_day.csv`: for LightGBM quantile, the pinball loss of each quantile and the coverage and width of the 80% interval;
- three figures: an example forecast and the error by hour ahead for one region (`SPECIAL_REGION` in `src/utils/settings.py`, if it is among those scored), and the error of every region.

## 7-day XGBoost with weather

`weather`, also in `src/cfe_7day_baseline.py`, adds the GFS forecasts that `data_collection.py weather` writes to the baseline's XGBoost. It keeps the same target, the same two models, parameters, training windows and early stopping, and adds 11 inputs on top of the 46 lag features:

- **weather at the target hour** (5): forecast wind speed, temperature, dew point, solar radiation and precipitation;
- **weather against the last 7 days** (5): each of those minus its mean at the same hour of day over the 7 days of history. For the history it uses each day's own run at leads 0-23;
- **forecast lead** (1): hours from the run to the target time.

It fits the lag-only XGBoost again in the same run and scores both, with the two naive baselines, on the same test windows.

**Repairs, done when loading** (by `utils.load_weather`, for every baseline that uses the weather). The data files are not changed.
- Solar radiation and precipitation come from GFS as alternating 3- and 6-hour averages (totals). The 6-hour values are turned into 3-hour ones.
- A run missing from the download, which `data_collection.py` fills with the previous day's run (24 h off), is treated as missing.

It reads `weather_data/<REGION>_aggregated_weather_data.csv`, whose timestamps are the times the forecasts are for. `<REGION>_weather_forecast.csv` holds the same numbers labelled one day early, in CarbonCast's model-input format.

```bash
python src/main.py weather                       # every region with electricity and weather data
python src/main.py weather --regions CISO DE
```

**Output:** tables in the terminal. In `results/cfe_7day_weather/`:
- `scores_by_day.csv`;
- `all_regions_mae.png` and, for `SPECIAL_REGION`, `<REGION>_example_forecast.png` (on the region's local time), as in the baseline;
- in `by_region/`, for every region:
  - `<REGION>_error_by_hour.png`: error by hour ahead, with the target's time of day in UTC and local time under the axis;
  - `<REGION>_error_by_hour_of_day.png`: error by the local hour of day of the target, all 7 forecast days together;
- `all_regions_error_by_hour_of_day.png` (one panel per region: 7-day mean and both XGBoost models) and `mae_by_hour_of_day.csv` (every region and model). Time zones are those in `data_collection.py`, except MISO, which is shown in Central time;
- for `SPECIAL_REGION`, `<REGION>_weather_importance.csv`: each weather feature's share of the total gain.

## 7-day Chronos-2 (zero-shot)

`src/cfe_7day_chronos.py` forecasts the same test windows with Chronos-2 (https://github.com/amazon-science/chronos-forecasting), a pretrained time-series model used zero-shot: it is not trained or tuned on this data. In one pass it gives the 10th, 50th and 90th percentiles of every hour ahead; the median is its point forecast and the 10th-90th range an 80% interval.

- **Chronos-2** and **Chronos-2 small** (120M and 28M parameters): given the last 8192 hours (~341 days) of %CFE before the forecast start, and nothing else;
- **Chronos-2 (7 days)**: the base model given only the 168 hours of history that the other models see, to show how much of its score comes from the longer history.

Chronos-2 was released on 20 Oct 2025, so a test period after that date cannot have been in its training data.

`chronos_weather`, in the same file, gives Chronos-2 the five GFS variables of `weather` as covariates: over the context, each day's own run at leads 0-23; for the 168 hours ahead, the 00 UTC run of the start day (the same run as XGBoost + weather). It scores Chronos-2 with and without the weather against XGBoost with and without it.

**Calibrated intervals.** In the context Chronos-2 sees how %CFE follows near-observed weather, and it trusts the forecasts for days 5-7 as much, so with the weather its 80% interval gets too narrow as the lead grows. `chronos_weather` therefore also forecasts every day of the validation period and, separately for each forecast day, shifts the 10th and 90th percentiles so that 10% and 90% of the validation actuals fall below them (`calibrate_quantiles`). The median, and so the MAE, is unchanged. Both are scored: "Chronos-2 + weather" and "Chronos-2 + weather (calibrated)", and the same for Chronos-2 without weather.

```bash
python src/main.py baseline --save-forecasts
python src/main.py chronos

python src/main.py weather --save-forecasts
python src/main.py chronos_weather
```

The model weights are downloaded from Hugging Face on the first run. The models run on the GPU when there is one (CUDA, or MPS on Apple silicon). The context length and batch size are in `configs/chronos.json`.

**Output:** tables in the terminal. In `results/cfe_7day_chronos/` and `results/cfe_7day_chronos_weather/`:
- `scores_by_day.csv`, and `quantile_scores_by_day.csv` for every model with quantiles (pinball loss, coverage and width of the 80% interval);
- `all_regions_mae.png` and, for `SPECIAL_REGION`, `<REGION>_example_forecast.png` and `<REGION>_error_by_hour.png`;
- `forecasts/<REGION>_forecasts.csv`, only with `--save-forecasts`.
