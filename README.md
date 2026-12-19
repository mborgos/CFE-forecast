# Probabilistic %CFE forecasting
## Install

Python 3.12 or newer.

```bash
pip install -r requirements.txt
```
On macOS, XGBoost and LightGBM also need the OpenMP runtime: `brew install libomp`.

## Data collection

`src/data_collection` downloads, for one or many regions:

- **electricity**: hourly generation per source from EIA (US), ENTSO-E (Europe) and
  AEMO (Australia), plus carbon intensity and emissions files;
- **interchange**: hourly imports and exports between each region and its neighbours, from the same providers;
- **weather**: NOAA GFS 0.25° forecasts from the public AWS bucket (no account needed),
  averaged over each region's bounding box, with a **168 h** horizon.

CarbonCast (https://github.com/carbonfirst/CarbonCast) was used as a reference while writing this code, and parts of it are adapted from CarbonCast. CarbonCast itself is not needed to run it. All times are UTC.

### Configure

To download the data create a `config.env` file in the repository folder, next to `config_template.env` (or set the same names as environment variables):

```
EIA_API_KEY=...                 # US regions (https://www.eia.gov/opendata/)
ENTSOE_API_KEY=...              # European regions (ENTSO-E Transparency Platform)
DOWNLOADED_REGIONS=CISO,DE,PL   # comma separated; empty = all 22 regions
START=2026-01-01                # first day
END=2026-01-31                  # last day
OUT_DIR=data                    # default: data, in the repository folder (local forecasts read only data/)
GFS_RESOLUTION=0p25             # 0p25, 0p50 or 1p00
```

Weather and the Australian regions need no key, while electricity for the US and Europe needs only the key of the providers your regions use.

Regions available: CISO, PJM, ERCO, ISNE, NYISO, FPL, BPAT, MISO, SWPP, SOCO, DE, NL, ES, SE, PL, FR, BE, FI, DK-DK2,
AUS_QLD, AUS_NSW, AUS_SA.

Created `config.env` is for the data downloading purpose only.

### Run

```bash
python src/data_collection electricity
python src/data_collection interchange
python src/data_collection weather
```

Failed requests are retried, and finished days are cached, so after an interruption run the same command.

## Forecasting code

Two scripts run the models. Every forecast they score is made in that run: neither reads the results of an earlier one.

- `src/main.py <group>` trains and scores **one group** of models;
- `src/benchmark.py` trains **every group** and compares all the models with each other.

### One group: `main.py`

```bash
python src/main.py <group> [options]
```

| `<group>` | models by default, with weather data | models with `--no-weather` option |
|---|---|---|
| `xgboost` | XGBoost + weather | XGBoost |
| `lightgbm` | LightGBM + weather and LightGBM quantile + weather | LightGBM and LightGBM quantile |
| `chronos` | Chronos-2 + weather | Chronos-2, Chronos-2 small, Chronos-2 (7 days) |
| `tft` | TFT + weather and TFT quantile + weather | TFT and TFT quantile |
| `svm` | SVR + weather | SVR |

The models of the group are scored against the two naive baselines, last day and 7-day mean.

```bash
python src/main.py xgboost                  # with weather
python src/main.py xgboost --no-weather     # on electricity data alone
```

### All models: `benchmark.py`

```bash
python src/benchmark.py                               # every model with weather
python src/benchmark.py --no-weather                  # every model, on electricity data alone
python src/benchmark.py --groups xgboost lightgbm     # the models of these groups only
python src/benchmark.py --from-wandb xgboost tft:v3   # these groups' forecasts from W&B, the others trained
```

It trains the groups one after another on the same regions and test windows, keeps their forecasts in memory, and then scores all the models together. It prints the tables of a group run for all of them, then two rankings: every model by its MAE (mean over regions, against the best naive baseline, and the number of regions where it beats that baseline and where it is the best model), and the models with quantiles by their pinball loss.

It takes as long as the group runs together: `--groups` and `--regions` make it shorter. Each group runs in a process of its own, because on macOS XGBoost and LightGBM crash when loaded together with the torch that Chronos-2 and TFT use.

### Options

Both scripts take:
- `--no-weather`: run only the models without weather, which need only electricity data. By default, the models with the GFS weather forecasts are run.
- `--regions CISO DE ...`: regions to score (default: every region with electricity and weather data, or with `--no-weather` every region with electricity data).
- `--start 2023-01-01`, `--end 2025-06-30`: the period of data to use (default: all available).
- `--save-forecasts`: also save every forecast to `forecasts/<REGION>_forecasts.csv`.
- `--data auto|local|hf`: where the data comes from, see below (default: `auto`).
- `--wandb`: log the run to Weights & Biases (see [Experiment tracking](#experiment-tracking-weights--biases)), with `--wandb-name "..."` to name it (default: the group, regions, period and models, e.g. `xgboost_weather · CISO, DE · XGBoost + XGBoost + weather`; for the benchmark, its groups in place of the models) and `--wandb-notes "what this run tries"`.

The results are saved in `results/cfe_7day_<group>_weather/`, or `results/cfe_7day_<group>/` with `--no-weather`; those of the benchmark in `results/cfe_7day_benchmark_weather/` and `results/cfe_7day_benchmark/`. They are an output only: no script reads them, and `results/` is not in git (it is in `.gitignore`). With `--wandb`, a run's tables and main figures are also kept on W&B.

**Data.** With `--data auto`, a run reads `data/` if it holds what the run needs: electricity data, and weather unless you use `--no-weather`, for every region in `--regions`, or for at least one region without `--regions`. Otherwise it uses the Hugging Face dataset `borgos/cfe-forecast`, which is downloaded once and cached. The two are never mixed in one run, and the first lines of the output say which one is used. `--data local` and `--data hf` force one of them.

**Hyperparameters** are in `configs/`, one file per model family: `xgboost.json`, `lightgbm.json`, `chronos.json`, `tft.json` and `svm.json`. The forecast horizon, the test and validation months, the quantiles and `SPECIAL_REGION` are shared by every model, at the top of `src/utils/settings.py`.

To add a model, write a file for it in `models/` with a function `predict(inputs, models)`, which takes the data of one region and the names of the models to run, and returns a `Prediction` (see `utils/forecasting.py`). Put the model's name in `utils/settings.py` and its colour in `COLORS` in `plots.py`. Then add it to a group in `MODEL_GROUPS` in `main.py`, or make a new group there, which also needs an entry in `FIGURES` in `plots.py` for its run with and without weather. The benchmark runs every group in `MODEL_GROUPS`; the models its figures show are in `BENCHMARK` and `BENCHMARK_WX` in `plots.py`.

The last 6 months of the data are the test period and the 6 months before are for validation, so each region needs well over a year of data.

### Experiment tracking (Weights & Biases)

Both scripts take `--wandb`, which logs the run to the team project [`MIMUW_TEAMPROJECT/cfe-forecast`](https://forge.coreweave.com/wandb/MIMUW_TEAMPROJECT/cfe-forecast). Once per machine, after `pip install -r requirements.txt`, run `wandb login` and paste the API key it asks for. Then, for example:

```bash
python src/main.py lightgbm --regions CISO DE --wandb --wandb-name "LightGBM num_leaves 31" --wandb-notes "fewer leaves against overfitting"
```

A run holds:
- **setup** (Overview tab, config): the command-line settings (`--data` as `data_source`), the shared constants of `src/utils/settings.py`, the hyperparameters of the group, or of every group of the benchmark, from `configs/`, the Hugging Face dataset revision and the git commit (commit before a run you want to keep, so the commit says what code produced it);
- **data size:** the `data/regions` table, with for each region the hours in the training, validation and test periods, the number of test forecasts and the model's note from the progress line (e.g. the trees early stopping chose), plus the missing GFS runs and the % of test hours without weather when the weather is used; and its totals in the config (`data.train_hours` etc., also columns of the project's runs table);
- **figures:** the PNGs at the top of the run's results folder, under `figures/` in the run's Charts tab;
- **scores:** the CSV tables at the top of the run's results folder (`scores_by_day.csv` and the others in [Output](#output)), as files in `results/` in the run's Files tab. They get no charts.
- **forecasts** (`main.py` only): the test forecasts of every region, as a new version of the artifact `forecasts-<group>_weather` (or `forecasts-<group>` with `--no-weather`), in the same tables as `--save-forecasts`.

`benchmark.py --from-wandb GROUP[:VERSION]` takes a group's forecasts from that artifact instead of training it: the latest version, or `VERSION`, such as `v3` or an alias added on W&B. Given more than once, a group is compared with itself, e.g. `python src/benchmark.py --groups chronos --from-wandb chronos:v1 chronos:v2`: its models are named after the version (`v1: Chronos-2`, `v2: Chronos-2`) in the tables and shown in every figure, each in a colour of its own. `GROUP/no-weather` takes the models of the group's `--no-weather` run instead (`GROUP/weather` the models with weather, in a `--no-weather` benchmark), so that a group can be compared with and without weather, e.g. `python src/benchmark.py --groups xgboost --from-wandb xgboost xgboost/no-weather`; the table of each model with the weather against the same model without it comes back. The upload must cover every region of the benchmark: a weather upload has only the regions with weather data, so a `--no-weather` benchmark that loads one needs `--regions`. It stops if they are for other test windows (other data, `--start` or `--end`) or lack a region. It needs `wandb login`, but not `--wandb`; with `--wandb`, the benchmark run records which versions it used. The downloaded forecasts are kept in `results/wandb_forecasts/<artifact>-<version>/`.

The per-region charts in `by_region/` are not uploaded: they are only in the results folder.

To try things without filling the team project, set `WANDB_PROJECT=<your-own-project>`. Details are in `src/tracking.py`.

## Naive baselines

**last day** and **7-day mean** repeat yesterday, or the average of the last 7 days, hour by hour. They are in `src/models/naive.py` and are part of every run.

## XGBoost and LightGBM (`xgboost` and `lightgbm`)

Both are trained on the history of %CFE, with the same 46 features (`src/models/tree_features.py`), and use the validation period for early stopping:

- **XGBoost**: predicts the difference to the 7-day mean, with one model for day 1 and one for days 2-7;
- **LightGBM**: predicts %CFE, with one model for all 7 days;
- **LightGBM quantile**: predicts the 10th, 50th and 90th percentiles of %CFE. The median is its point forecast, and the 10th-90th range is an 80% interval.

The LightGBM models predict %CFE directly by default. With `"predict_difference": true` in `configs/lightgbm.json` they predict the difference to the 7-day mean instead, like XGBoost. Both settings write to the same results folder, so copy it before running the other one if you want to compare them.

### With weather

By default, each model is run twice on the same test windows: on the history alone, and with 11 more features from the GFS forecasts that `data_collection weather` writes. Everything else stays the same. The new features are:

- **weather at the target hour** (5): forecast wind speed, temperature, dew point, solar radiation and precipitation;
- **weather against the last 7 days** (5): each of those minus its mean at the same hour of day over the 7 days of history. For the history it uses each day's own run at leads 0-23;
- **forecast lead** (1): hours from the run to the target time.

**Repairs, done when loading** (by `utils.load_weather`, for every model that uses the weather). The data files are not changed.
- Solar radiation and precipitation come from GFS as alternating 3- and 6-hour averages (totals). The 6-hour values are turned into 3-hour ones.
- A run missing from the download, which `data_collection` fills with the previous day's run (24 h off), is treated as missing.

The weather is read from `weather_data/<REGION>_aggregated_weather_data.csv`, whose timestamps are the times the forecasts are for. `<REGION>_weather_forecast.csv` holds the same numbers labelled one day early, in CarbonCast's model-input format.

## Chronos-2, zero-shot (`chronos`)

`src/models/chronos_model.py` forecasts the same test windows with Chronos-2 (https://github.com/amazon-science/chronos-forecasting), a pretrained time-series model used zero-shot: it is not trained or tuned on this data. In one pass it gives the 10th, 50th and 90th percentiles of every hour ahead; the median is its point forecast and the 10th-90th range an 80% interval.

- **Chronos-2** and **Chronos-2 small** (120M and 28M parameters): given the last 8192 hours (~341 days) of %CFE before the forecast start, and nothing else;
- **Chronos-2 (7 days)**: the base model given only the 168 hours of history that the other models see, to show how much of its score comes from the longer history.

Chronos-2 was released on 20 Oct 2025, so a test period after that date cannot have been in its training data.

**Calibrated intervals.** In the context Chronos-2 sees how %CFE follows near-observed weather, and it trusts the forecasts for days 5-7 as much, so with the weather its 80% interval gets too narrow as the lead grows. The run therefore also forecasts every day of the validation period and, separately for each forecast day, shifts the 10th and 90th percentiles so that 10% and 90% of the validation actuals fall below them (`calibrate_quantiles`). The median, and so the MAE, is unchanged. Both are scored: "Chronos-2 + weather" and "Chronos-2 + weather (calibrated)", and the same for Chronos-2 without weather.

The model weights are downloaded from Hugging Face on the first run. The models run on the GPU when there is one (CUDA, or MPS on Apple silicon). The context length and batch size are in `configs/chronos.json`.

## Temporal Fusion Transformer (`tft`)

`src/models/tft_model.py` trains a small Temporal Fusion Transformer (https://arxiv.org/abs/1912.09363) for each region, written in plain PyTorch. From the 168 hours of history and the calendar it predicts the difference to the 7-day mean for all 168 hours ahead at once. Early stopping on the validation period picks the number of epochs, then the model is trained again on everything before the test period.

- **TFT**: trained on the median only, a point forecast;
- **TFT quantile**: the same network trained on the 10th, 50th and 90th percentiles together. The median is its point forecast, and the 10th-90th range is an 80% interval.

With the weather, the network is also given the five GFS variables for the history (each day's own run at leads 0-23) and for the hours ahead (the 00 UTC run of the start day), and whether they are missing.

It runs on the GPU when there is one, and is slow without. In `configs/tft.json`, a larger `window_step_hours` (hours between the starts of training windows) or a smaller `hidden_size` makes it faster.

## Support vector regression (`svm`)

`src/models/svm_model.py` fits a support vector regression (SVR), which predicts the difference to the 7-day mean. Its loss ignores errors smaller than `epsilon` (in pp) and counts larger ones by their absolute size. It is a point forecast, without quantiles.

An SVR with a kernel needs memory and time that grow with the square of the number of training rows, far too much for the roughly millions of rows here. So with `"kernel": "rbf"` the RBF kernel is approximated with the Nystroem method: each row is mapped to `n_components` features whose dot products approximate the kernel, and a linear SVR is fitted on those. `"kernel": "linear"` fits the linear SVR on the features themselves.

- **Features**: the 46 features of XGBoost and LightGBM (and their 11 weather features with the weather), with hour of day, day of week and the forecast day one-hot encoded, every column standardised on the training rows. With `"relative_inputs": true`, the features that are levels of %CFE are taken relative to the mean of the window's history and the day of year is left out, as in TFT.
- **Training**: on forecasts starting every `window_step_hours` hours, at most `max_train_rows` rows drawn at random. Each `C` in `c_grid` is fitted on the training windows and the one with the lowest validation MAE is refitted on everything before the test period. A larger `C` fits the training data more closely.
- **`gamma`** sets the width of the RBF kernel: larger values make the model more local. With about 100 standardised features, 0.01 is about 1 / (number of features).

## Output

Every run prints its tables in the terminal and saves in its results folder:
- `scores_by_day.csv`: MAE, RMSE and bias for each region, model and forecast day;
- `quantile_scores_by_day.csv`, if a model has quantiles: the pinball loss of each quantile and the coverage and width of the 80% interval;
- `all_regions_mae.png`: the error of every region;
- for one region (`SPECIAL_REGION` in `src/utils/settings.py`, if it is among those scored): `<REGION>_example_forecast.png`, an example forecast on the region's local time, and `<REGION>_error_by_hour.png`, the error by hour ahead;
- `forecasts/<REGION>_forecasts.csv`, only with `--save-forecasts`: every test forecast, one row per forecast start and hour ahead, with the actual %CFE and one column per model, plus the 10th and 90th percentiles of the models with quantiles;
- for the benchmark, `model_ranking.csv` and, if a model has quantiles, `quantile_ranking.csv`: the two rankings. Its figures show one model of each group, the one with the weather unless you use `--no-weather`; its tables hold every model.

Unless you use `--no-weather`, also:
- `mae_by_hour_of_day.csv` and `all_regions_error_by_hour_of_day.png`: the error by the local hour of day of the target, all 7 forecast days together. Time zones are those in `data_collection`, except MISO, which is shown in Central time;
- for the groups `xgboost` and `lightgbm`, `<REGION>_weather_importance.csv` for `SPECIAL_REGION`: each weather feature's share of the total gain;
- for the groups `xgboost` and `lightgbm`, in `by_region/`: `<REGION>_error_by_hour.png` and `<REGION>_error_by_hour_of_day.png` for every region, instead of the one `<REGION>_error_by_hour.png` above.
