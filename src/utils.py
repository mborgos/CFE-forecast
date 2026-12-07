from collections.abc import Sequence
from functools import cache
import json
from pathlib import Path
from typing import Any, NamedTuple, cast
import warnings
import numpy as np
import pandas as pd


# --- Settings ---------------------------------------------------------------------------------

# Region for which more detailed tables and figures are saved.
# It is ignored if it is not in the list of regions selected for evaluation (look --regions parameter)
SPECIAL_REGION = "CISO"

INCLUDE_BIOMASS_AS_CFE = False      # definitions differ; keep it explicit
CFE_SOURCES = ["nuclear", "hydro", "solar", "wind", "geothermal"] + (["biomass"] if INCLUDE_BIOMASS_AS_CFE else [])

HORIZON_DAYS = 7                    # forecast window in days
START_HOUR = 0                      # UTC hour at which each forecast window starts (one forecast per day)
TEST_MONTHS = 6                     # the last months of the data are the test period
VAL_MONTHS = 6                      # the months before the test period: the learned models pick their number of trees on them
QUANTILES = [0.1, 0.5, 0.9]         # quantile forecasts: the median is the point forecast, 0.1-0.9 the 80% interval

HORIZON_HOURS = 24 * HORIZON_DAYS # hours to predict

HISTORY_DAYS = 7
HISTORY_HOURS = 24 * HISTORY_DAYS # hours of history each forecast is given
DAY_LABELS = [f"day {k}" for k in range(1, HORIZON_DAYS + 1)] + ["all"]
INTERVAL = round((QUANTILES[-1] - QUANTILES[0]) * 100)    # % of actuals the lowest-to-highest quantile interval should hold

ROOT = Path(__file__).resolve().parents[1]     # the repository
CONFIG_DIR = ROOT / "configs"       # hyperparameters, one JSON file per model family
RESULTS_DIR = ROOT / "results"      # each baseline writes to its own folder here

# Names of the learned models, in every table, figure and saved forecast
XGB, XGB_WX = "XGBoost", "XGBoost + weather"
LGB, LGB_Q = "LightGBM", "LightGBM quantile"
CHRONOS, CHRONOS_SMALL, CHRONOS_7D = "Chronos-2", "Chronos-2 small", "Chronos-2 (7 days)"
CHRONOS_WX = "Chronos-2 + weather"
CALIBRATED = " (calibrated)"        # suffix for a model's calibrated intervals

def load_config(name: str) -> dict[str, Any]:
    """The hyperparameters in configs/<name>.json."""
    return json.loads((CONFIG_DIR / f"{name}.json").read_text(encoding="utf-8"))

def results_dir(baseline: str) -> Path:
    """Where main.py writes the results of a baseline, e.g. results/cfe_7day_weather."""
    return RESULTS_DIR / f"cfe_7day_{baseline}"


# --- Where the data is ------------------------------------------------------------------------
# Either data/ in the repository, where data_collection.py writes, or the Hugging Face dataset, which is downloaded
# once and cached. A run reads everything from one of the two and never mixes them.

LOCAL_DATA_DIR = ROOT / "data"
HF_DATASET = "borgos/cfe-forecast"
_data_dir: Path | None = None       # set by use_data

def electricity_file(folder: Path, region: str) -> Path:
    return folder / region / f"{region}_lifecycle_emissions.csv"

def weather_file(folder: Path, region: str) -> Path:
    return folder / region / "weather_data" / f"{region}_aggregated_weather_data.csv"

def regions_in(folder: Path, weather: bool = False) -> list[str]:
    """The regions with electricity data in folder, and with weather=True also GFS weather. None if there is no folder."""
    if not folder.is_dir():
        return []
    return sorted(f.name for f in folder.iterdir() if electricity_file(folder, f.name).exists()
                  and (not weather or weather_file(folder, f.name).exists()))

@cache
def hf_data_dir() -> Path:
    import huggingface_hub              # only needed without local data
    return Path(huggingface_hub.snapshot_download(HF_DATASET, repo_type="dataset"))

def use_data(source: str = "auto", regions: Sequence[str] | None = None, weather: bool = False) -> Path:
    """Choose the data folder that the loaders below read. source: "local" (data/), "hf" (the Hugging Face dataset),
    or "auto": data/ if it holds what the run needs, otherwise the Hugging Face dataset. The run needs electricity
    data, and with weather=True GFS weather, for every one of regions, or for at least one region if none are given."""
    global _data_dir
    if source == "auto":
        local = regions_in(LOCAL_DATA_DIR, weather)
        unknown = sorted(set(regions or []) - set(REGION_TZ) - set(regions_in(LOCAL_DATA_DIR)))
        if unknown:                     # a typo should not start a download
            raise SystemExit(f"Unknown region {', '.join(unknown)}. Choose from: {', '.join(sorted(REGION_TZ))}")
        source = "local" if (set(regions) <= set(local) if regions else local) else "hf"
        if source == "hf" and regions_in(LOCAL_DATA_DIR):
            print(f"{shown_path(LOCAL_DATA_DIR)}/ does not have the {'electricity and weather' if weather else 'electricity'} "
                  "data this run needs")
    _data_dir = LOCAL_DATA_DIR if source == "local" else hf_data_dir()
    print(f"data: {shown_path(_data_dir)}" + (f" (Hugging Face dataset {HF_DATASET})" if source == "hf" else ""))
    return _data_dir

def GET_DATA_DIR() -> Path:
    """The folder chosen with use_data; without a choice, as in the notebooks, use_data("auto")."""
    return _data_dir or use_data()


# --- The %CFE series --------------------------------------------------------------------------
def load_cfe(region: str, cfe_sources: list[str] = CFE_SOURCES, start: str | None = None, end: str | None = None):
    """Hourly %CFE of a region, from the <region>_lifecycle_emissions.csv that data_collection.py writes:
    every hour present, no gaps and no negative generation. An hour with no generation at all takes the
    previous hour's value. start and end (dates such as "2024-01-01", end included) keep only that period."""
    df = pd.read_csv(electricity_file(GET_DATA_DIR(), region), index_col=0, parse_dates=["UTC time"])
    gen = df.set_index("UTC time").drop(columns="carbon_intensity")
    total = gen.sum(axis=1).replace(0, np.nan)
    cfe = gen[[c for c in gen.columns if c in cfe_sources]].sum(axis=1) / total * 100
    return cfe.ffill().rename("cfe").loc[start:end]

def load_region(region: str, start: str | None = None, end: str | None = None) -> pd.Series:
    """load_cfe, stopping with a clear message if the period is empty or too short to train on."""
    cfe = load_cfe(region, start=start, end=end)
    if cfe.empty:
        raise SystemExit(f"{region}: no data between {start or 'the start'} and {end or 'the end'}.")
    val_start, _, _ = split_dates(cast(pd.DatetimeIndex, cfe.index))
    if cfe.index[0] + pd.Timedelta(hours=HISTORY_HOURS + HORIZON_HOURS) > val_start: # no room for a single training window
        raise SystemExit(
            f"{region}: the data covers {cfe.index[0]:%Y-%m-%d} to {cfe.index[-1]:%Y-%m-%d}, which is too short. "
            f"The last {TEST_MONTHS} months are the test period and the {VAL_MONTHS} months before are for validation, "
            f"so each region needs well over {TEST_MONTHS + VAL_MONTHS} months of data. "
            "Choose a longer period with --start/--end, download more data with `python src/data_collection.py electricity`, "
            "or use the Hugging Face dataset with --data hf.")
    return cfe

def find_regions(target_regions: Sequence[str] | None = None, weather: bool = False) -> list[str]:
    """The regions with electricity data in the data folder, or target_regions after checking they have it.
    weather=True also requires the GFS weather: a region without it stops the run if it was asked for,
    and is skipped otherwise."""
    regions = regions_in(GET_DATA_DIR())
    if target_regions:
        missing = sorted(set(target_regions) - set(regions))
        if missing:
            raise SystemExit(f"No data for {', '.join(missing)} in {GET_DATA_DIR()}. Regions with data: {', '.join(regions) or 'none'}.")
        regions = sorted(target_regions)
    if not regions:
        raise SystemExit(f"No <REGION>/<REGION>_lifecycle_emissions.csv in {GET_DATA_DIR()}. "
                         "Download the data with `python src/data_collection.py electricity` first, or use --data hf.")
    if weather:
        no_weather = [r for r in regions if not weather_path(r).exists()]
        if target_regions and no_weather:
            raise SystemExit(f"No weather for {', '.join(no_weather)}: run `python src/data_collection.py weather` first, or use --data hf.")
        if no_weather:
            print(f"skipped, no weather data: {', '.join(no_weather)}")
        regions = [r for r in regions if r not in no_weather]
        if not regions:
            raise SystemExit("No region has both electricity and weather data.")
    return regions


# --- Train, validation and test periods -------------------------------------------------------
def split_dates(index: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """(val_start, test_start, test_end) of a series. The test period is its last TEST_MONTHS months,
    validation the VAL_MONTHS months before that, and training everything earlier. Test forecasts
    start from test_start, and every target hour is before test_end."""
    test_end = (index[-1] + pd.Timedelta(hours=1)).floor("D")
    test_start = test_end - pd.DateOffset(months=TEST_MONTHS)
    val_start = test_start - pd.DateOffset(months=VAL_MONTHS)
    return val_start, test_start, test_end


# --- Forecast windows -------------------------------------------------------------------------
def make_windows(cfe: pd.Series, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
                 start_hour: int | None = START_HOUR) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """One row per forecast: its start time, the HISTORY_HOURS hours before it (history) and the HORIZON_HOURS hours to
    predict (actual). Every forecast is built from history alone. Without start and end, the windows
    of the test period. Scoring uses forecasts starting at START_HOUR; start_hour=None returns a
    window for every hour, which XGBoost and LightGBM use for training."""
    _, test_start, test_end = split_dates(cast(pd.DatetimeIndex, cfe.index))
    start = test_start if start is None else start
    end = test_end if end is None else end
    assert type(cfe.index) is pd.DatetimeIndex
    y, idx = cfe.to_numpy(), cfe.index
    allowed_forecast_start = (idx >= start) & (idx + pd.Timedelta(hours=HORIZON_HOURS) <= end)
    if start_hour is not None:
        allowed_forecast_start &= idx.hour == start_hour
    candidate_rows = np.flatnonzero(allowed_forecast_start)
    start_rows = candidate_rows[(candidate_rows >= HISTORY_HOURS) & (candidate_rows + HORIZON_HOURS <= len(y))]
    history = y[start_rows[:, None] + np.arange(-HISTORY_HOURS, 0)]
    actual = y[start_rows[:, None] + np.arange(HORIZON_HOURS)]
    return idx[start_rows], history, actual


# --- The two naive baselines ------------------------------------------------------------------
# For a target hour t on forecast day k:
#   last day:    forecast(t) = y(t - 24k)
#   7-day mean:  forecast(t) = mean of y(t - 24(k + d)) for d = 0..6

def last_day(history: np.ndarray) -> np.ndarray:
    return np.tile(history[:, -24:], HORIZON_DAYS)

def mean_7d(history: np.ndarray) -> np.ndarray:
    profile = history.reshape(len(history), HISTORY_DAYS, 24).mean(axis=1)
    return np.tile(profile, HORIZON_DAYS)

NAIVE = {"last day": last_day, "7-day mean": mean_7d}


# --- GFS weather forecasts --------------------------------------------------------------------
# - The files: `data_collection.py weather` writes, per region, one 168-hour block per daily 00 UTC
#   GFS run to weather_data/<REGION>_aggregated_weather_data.csv. Row h of the run of day D is the
#   forecast for D 00:00 + h hours (row 0 is the previous run's 24-hour forecast). The variables are
#   averages over the region's bounding box. <REGION>_weather_forecast.csv holds the same blocks
#   labelled one day early (CarbonCast's model-input format); load_weather reads the aggregated file,
#   whose timestamps are the times the forecasts are for.
# - Two repairs, made when loading and not in the data files:
#   * GFS gives solar radiation as averages, and precipitation as totals, over 0-3 h, 0-6 h, 6-9 h,
#     6-12 h, ... The files repeat each 6-hour value over the second 3 hours of its bucket; it is
#     turned into the 3-hour value, 2 avg(0-6) - avg(0-3) and acc(0-6) - acc(0-3).
#   * A run missing from the download is filled by data_collection.py with the previous day's run,
#     which puts it 24 hours off. Such runs are treated as missing.

WEATHER_COLUMNS = {"wind speed": "forecast_avg_wind_speed_wMean", "temperature": "forecast_avg_temperature_wMean",
                   "dew point": "forecast_avg_dewpoint_wMean", "solar radiation": "forecast_avg_dswrf_wMean",
                   "precipitation": "forecast_avg_precipitation_wMean"}
BUCKETED = {"solar radiation": "avg", "precipitation": "acc"}      # given over 3- and 6-hour buckets
RUN_HOURS = 168                                                    # rows per run in the files: leads 0-167

class Weather(NamedTuple):
    first_run: pd.Timestamp     # 00 UTC of the first run's day; runs are consecutive days
    runs: np.ndarray            # (run, lead 0..RUN_HOURS-1, variable), float32, NaN where missing
    missing_runs: list[str]     # days whose run was a copy of the previous one

def weather_path(region: str) -> Path:
    return weather_file(GET_DATA_DIR(), region)

def three_hour_values(block: np.ndarray, kind: str) -> np.ndarray:
    """block: (run, lead) of a variable given over the buckets 0-3, 0-6, 6-9, 6-12, ... h, where rows
    lead-2..lead hold the bucket ending at that lead. Each 6-hour bucket becomes its second 3 hours.
    Clipped at 0: rounding in the files can leave tiny negatives."""
    out = block.copy()
    for lead in range(6, RUN_HOURS + 1, 6):
        rows = np.arange(lead - 2, min(lead + 1, RUN_HOURS))
        first_half = block[:, [lead - 3]]
        out[:, rows] = 2 * block[:, rows] - first_half if kind == "avg" else block[:, rows] - first_half
    return np.maximum(out, 0)

def load_weather(region: str) -> Weather:
    """Every GFS run of a region, with the two repairs above."""
    df = pd.read_csv(weather_path(region), parse_dates=["datetime"])
    n = len(df) // RUN_HOURS
    times = df["datetime"].to_numpy()
    first_run = pd.Timestamp(times[0])
    expected = first_run + (24 * np.arange(n)[:, None] + np.arange(RUN_HOURS)).ravel().astype("timedelta64[h]")
    if len(df) % RUN_HOURS or first_run != first_run.normalize() or not (times == expected).all():
        raise SystemExit(f"{weather_path(region)}: expected consecutive daily runs of {RUN_HOURS} hourly rows from 00 UTC.")
    raw = df[list(WEATHER_COLUMNS.values())].to_numpy(np.float64).reshape(n, RUN_HOURS, len(WEATHER_COLUMNS))
    copied = np.r_[False, (raw[1:, 1:] == raw[:-1, 1:]).all(axis=(1, 2))]
    runs = raw.copy()
    for name, kind in BUCKETED.items():
        v = list(WEATHER_COLUMNS).index(name)
        runs[:, :, v] = three_hour_values(raw[:, :, v], kind)
    runs[copied] = np.nan
    runs[1:, 0] = runs[:-1, 24]                         # row 0: the previous run's forecast for 00 UTC, as in the files
    runs[0, 0] = runs[0, 1]
    days = pd.date_range(first_run, periods=n, freq="D")
    return Weather(first_run, runs.astype(np.float32), [f"{d:%Y-%m-%d}" for d in days[copied]])

def take(values: np.ndarray, *index: np.ndarray) -> np.ndarray:
    """values[index], NaN wherever an index is out of range."""
    ok = np.ones(np.broadcast_shapes(*(i.shape for i in index)), dtype=bool)
    clipped = []
    for axis, i in enumerate(index):
        ok &= (i >= 0) & (i < values.shape[axis])
        clipped.append(np.clip(i, 0, values.shape[axis] - 1))
    out = values[tuple(clipped)]
    out[~ok] = np.nan
    return out

# Which run a forecast uses (CarbonCast's convention): a forecast starting on day D uses the 00 UTC run of
# day D, published about 4-5 hours later, so slightly before it could be had for a forecast issued at 00 UTC.

def forecast_leads(starts: pd.DatetimeIndex) -> np.ndarray:
    """(forecast, hour ahead): hours from the 00 UTC run of each start's day to each target time."""
    return starts.hour.to_numpy()[:, None] + np.arange(HORIZON_HOURS)

def forecast_weather(weather: Weather, starts: pd.DatetimeIndex) -> np.ndarray:
    """(forecast, hour ahead, variable): the forecast for each target time from the 00 UTC run of the start's
    day; NaN where that run is missing or ends before the target (a start after 00 UTC)."""
    run = ((starts.normalize() - weather.first_run) // pd.Timedelta(days=1)).to_numpy()
    return take(weather.runs, run[:, None], forecast_leads(starts))

def past_weather(weather: Weather, starts: pd.DatetimeIndex, hours: int) -> np.ndarray:
    """(forecast, hour, variable): the weather over the `hours` hours before each start, from each day's own
    run at leads 0-23, the closest thing to observed weather in the files; NaN where there is none."""
    own_run = weather.runs[:, :24].reshape(-1, weather.runs.shape[-1])     # row h: hour h after the first run
    start_hour = ((starts - weather.first_run) // pd.Timedelta(hours=1)).to_numpy()
    return take(own_run, start_hour[:, None] + np.arange(-hours, 0))

def share_without_weather(weather: Weather, starts: pd.DatetimeIndex) -> float:
    """Share (%) of the forecast hours with no weather forecast."""
    return float(np.isnan(forecast_weather(weather, starts)[..., 0]).mean() * 100)

def weather_anomalies(weather: Weather, starts: pd.DatetimeIndex) -> np.ndarray:
    """(forecast, hour ahead, variable): forecast_weather minus the variable's mean at the same hour of day over the
    7 days of history (past_weather); NaN where missing."""
    past = past_weather(weather, starts, HISTORY_HOURS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                         # all 7 days missing -> NaN
        profile = np.nanmean(past.reshape(len(starts), HISTORY_DAYS, 24, -1), axis=1)     # 7-day mean by hour of day
    return forecast_weather(weather, starts) - profile[:, np.arange(HORIZON_HOURS) % 24]


# --- Local time -------------------------------------------------------------------------------
# Time zone of each region's clock, for the local times in tables and figures: the zones data_collection.py
# lists, except MISO, which EIA reports in Eastern time although most of its footprint keeps Central time.

REGION_TZ = {"CISO": "US/Pacific", "BPAT": "US/Pacific", "ERCO": "US/Central", "MISO": "US/Central", "SWPP": "US/Central",
             "SOCO": "US/Central", "PJM": "US/Eastern", "ISNE": "US/Eastern", "NYISO": "US/Eastern", "FPL": "US/Eastern",
             "DE": "CET", "NL": "CET", "ES": "CET", "SE": "CET", "PL": "CET", "FR": "CET", "BE": "CET", "DK-DK2": "CET",
             "FI": "EET", "AUS_QLD": "Australia/Brisbane", "AUS_NSW": "Australia/Sydney", "AUS_SA": "Australia/Adelaide"}

def to_local(region: str, times) -> pd.DatetimeIndex:
    """UTC times, tz-naive as in the data, on the region's clock (UTC for a region not in REGION_TZ)."""
    return pd.DatetimeIndex(times).tz_localize("UTC").tz_convert(REGION_TZ.get(region, "UTC"))


# --- What a baseline is given and returns -----------------------------------------------------
# main.py calls one function per baseline for each region, predict or predict_weather of a cfe_7day_*.py: it takes
# RegionInputs and returns a Prediction.

class RegionInputs(NamedTuple):
    region: str
    cfe: pd.Series              # the whole hourly series; a model may train only on what is before the test period
    weather: Weather | None     # None for the baselines without weather
    starts: pd.DatetimeIndex    # the test windows, from make_windows
    history: np.ndarray
    actual: np.ndarray          # for scoring only

class Prediction(NamedTuple):
    forecasts: dict[str, np.ndarray]            # model -> (forecast, hour ahead)
    quantiles: dict[str, np.ndarray] = {}       # model -> (forecast, hour ahead, quantile), for the models that have them
    note: str = ""                              # for the progress line, e.g. the number of trees
    details: pd.DataFrame | None = None         # a table describing the fitted model, e.g. its feature importance

class Run(NamedTuple):
    """The test forecasts of one region: the naive ones, the baseline's and the saved ones it is compared with."""
    starts: pd.DatetimeIndex
    history: np.ndarray
    actual: np.ndarray
    forecasts: dict[str, np.ndarray]
    quantiles: dict[str, np.ndarray]


# --- Scores -----------------------------------------------------------------------------------

def score(actual: np.ndarray, forecast: np.ndarray) -> pd.DataFrame:
    """MAE, RMSE and bias of each forecast day and of the whole window, in percentage points."""
    errors = (forecast - actual).reshape(len(actual), HORIZON_DAYS, 24)
    per_day = lambda f: [f(errors[:, k]) for k in range(HORIZON_DAYS)] + [f(errors)]
    return pd.DataFrame({"MAE": per_day(lambda x: np.abs(x).mean()),
                         "RMSE": per_day(lambda x: np.sqrt((x ** 2).mean())),
                         "bias": per_day(np.mean)}, index=DAY_LABELS).T

def score_quantiles(actual: np.ndarray, quantiles: np.ndarray) -> pd.DataFrame:
    """Pinball loss of each quantile, and coverage (%) and width (pp) of the lowest-to-highest
    interval, for each forecast day and the whole window."""
    a = actual.reshape(len(actual), HORIZON_DAYS, 24)
    q = quantiles.reshape(len(actual), HORIZON_DAYS, 24, len(QUANTILES))
    per_day = lambda x: [x[:, k].mean() for k in range(HORIZON_DAYS)] + [x.mean()]
    rows = {}
    for j, alpha in enumerate(QUANTILES):
        diff = a - q[..., j]
        rows[f"pinball q{alpha:g}"] = per_day(np.maximum(alpha * diff, (alpha - 1) * diff))
    lo, hi = q[..., 0], q[..., -1]
    rows[f"{INTERVAL}% coverage (%)"] = per_day(((a >= lo) & (a <= hi)) * 100.0)
    rows[f"{INTERVAL}% width"] = per_day(hi - lo)
    return pd.DataFrame(rows, index=DAY_LABELS).T

def score_runs(runs: dict[str, Run], models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Point scores of each model, and quantile scores of each model with quantiles (None if there is none), both
    by (region, model, metric)."""
    point = {r: pd.concat({m: score(run.actual, run.forecasts[m]) for m in models}, names=["model", "metric"])
             for r, run in runs.items()}
    quantile = {r: pd.concat({m: score_quantiles(run.actual, q) for m, q in run.quantiles.items()}, names=["model", "metric"])
                for r, run in runs.items() if run.quantiles}
    return pd.concat(point, names=["region"]), pd.concat(quantile, names=["region"]) if quantile else None

def quantile_summary(all_q: pd.DataFrame) -> pd.DataFrame:
    """all_q: score_quantiles by (region, model, metric). One row per region and their mean: for each model,
    over the 7-day window, the mean pinball loss of its quantiles and the coverage and width of its interval."""
    q = all_q["all"].unstack(["model", "metric"])
    models = list(all_q.index.get_level_values("model").unique())
    pinball = [f"pinball q{alpha:g}" for alpha in QUANTILES]
    table = pd.concat({"mean pinball (pp)": pd.DataFrame({m: q[m][pinball].mean(axis=1) for m in models}),
                       f"{INTERVAL}% coverage (%)": pd.DataFrame({m: q[(m, f"{INTERVAL}% coverage (%)")] for m in models}),
                       f"{INTERVAL}% width (pp)": pd.DataFrame({m: q[(m, f"{INTERVAL}% width")] for m in models})}, axis=1)
    table.loc["mean over regions"] = table.mean()
    return table

def calibrate_quantiles(cal_actual: np.ndarray, cal_quantiles: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """quantiles (forecast, hour ahead, quantile) calibrated on the same model's forecasts of an earlier period
    (cal_actual, cal_quantiles). For each forecast day, each quantile alpha except the median is shifted by the
    alpha-quantile of actual - q over that day's calibration hours, so that a share alpha of them falls below
    it. The median, the point forecast, is unchanged, and no quantile crosses it."""
    errors = (cal_actual[..., None] - cal_quantiles).reshape(len(cal_actual), HORIZON_DAYS, 24, len(QUANTILES))
    shift = np.array([[0.0 if alpha == 0.5 else np.quantile(errors[:, k, :, j], alpha) for j, alpha in enumerate(QUANTILES)]
                      for k in range(HORIZON_DAYS)])                         # (forecast day, quantile)
    shifted = np.clip(quantiles + np.repeat(shift, 24, axis=0), 0, 100)
    mid = QUANTILES.index(0.5)
    median = quantiles[..., mid:mid + 1]
    return np.concatenate([np.sort(np.minimum(shifted[..., :mid], median), axis=-1), median,
                           np.sort(np.maximum(shifted[..., mid + 1:], median), axis=-1)], axis=-1)

def error_by_hour_of_day(region: str, starts: pd.DatetimeIndex, actual: np.ndarray, forecasts: dict[str, np.ndarray]) -> pd.DataFrame:
    """MAE (pp) by model (rows) and local hour of day of the target time, 0-23 (columns): every test
    forecast hour, all 7 forecast days together, on the region's clock (REGION_TZ)."""
    target = starts.values[:, None] + np.arange(HORIZON_HOURS).astype("timedelta64[h]")
    hour = np.asarray(to_local(region, target.ravel()).hour)
    table = pd.DataFrame({name: pd.Series(np.abs(f - actual).ravel()).groupby(hour).mean() for name, f in forecasts.items()}).T
    return table.rename_axis(index="model", columns="local hour")

def best_naive(all_mae: pd.DataFrame) -> pd.DataFrame:
    """MAE of the better naive baseline of each region and forecast day, from MAE by (region, model) and
    forecast day; "all" is the mean over the days, so the baseline can differ from day to day."""
    best = all_mae[all_mae.index.get_level_values("model").isin(list(NAIVE))].groupby(level="region").min()
    best["all"] = best[DAY_LABELS[:-1]].mean(axis=1)
    return best

def summary_table(all_mae: pd.DataFrame, models: list[str], learned: list[str], mean_cfe: dict[str, float]) -> pd.DataFrame:
    """One row per region: its mean %CFE, the MAE over the 7-day window of each model and of the best
    naive baseline, and each learned model against that baseline (%)."""
    summary = all_mae["all"].unstack("model")[models].rename_axis(columns=None)
    summary.insert(0, "mean %CFE", pd.Series(mean_cfe))
    summary["best naive"] = best_naive(all_mae)["all"]
    for name in learned:
        summary[f"{name} against best naive (%)"] = (summary[name] / summary["best naive"] - 1) * 100
    return summary


# --- Output -----------------------------------------------------------------------------------
def show(title: str, table: pd.DataFrame, decimals: int = 2):
    print(f"\n{title}\n{table.round(decimals).to_string()}")

def shown_path(path: Path) -> Path:
    """path relative to the repository, for messages, when it is inside it."""
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path

def save_table(table: pd.DataFrame, path: Path, **to_csv):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, **to_csv)
    print("saved", shown_path(path))

TABLE_KEYS = ["forecast start", "target time", "hours ahead", "actual"]     # the columns of a forecast table before the models'

def quantile_column(model: str, alpha: float) -> str:
    """The column of a forecast table that holds a model's quantile alpha: the model's own column for the median."""
    return model if alpha == 0.5 else f"{model} q{alpha:g}"

def forecast_table(starts: pd.DatetimeIndex, actual: np.ndarray, forecasts: dict[str, np.ndarray],
                   quantiles: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Every forecast, one row per forecast start and hour ahead: the actual %CFE and one column per model.
    quantiles: optional {model: (n, HORIZON_HOURS, len(QUANTILES))}, whose quantiles other than the median
    are added as "<model> q0.1", ..."""
    table = pd.DataFrame({"forecast start": np.repeat(starts, HORIZON_HOURS),
                          "target time": (starts.values[:, None] + np.arange(HORIZON_HOURS).astype("timedelta64[h]")).ravel(),
                          "hours ahead": np.tile(np.arange(1, HORIZON_HOURS + 1), len(starts)),
                          "actual": actual.ravel()})
    for name, forecast in forecasts.items():
        table[name] = forecast.ravel()
    for model, q in (quantiles or {}).items():
        for j, alpha in enumerate(QUANTILES):
            if alpha != 0.5:
                table[quantile_column(model, alpha)] = q[..., j].ravel()
    return table

def load_saved_forecasts(baseline: str, region: str, starts: pd.DatetimeIndex,
                         actual: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The test forecasts that `python src/main.py <baseline> --save-forecasts` saved for the region (a forecast_table
    in results_dir(baseline)/forecasts): every model's as (forecast, hour ahead), and, for the models saved with all
    their quantiles, those as (forecast, hour ahead, quantile). Nothing when the file is missing. Stops when the
    file is for other test windows than starts and actual (another --start or --end, or other data)."""
    path = results_dir(baseline) / "forecasts" / f"{region}_forecasts.csv"
    if not path.exists():
        return {}, {}
    table = pd.read_csv(path, parse_dates=["forecast start"])
    n = len(starts)
    same = (len(table) == n * HORIZON_HOURS
            and (table["forecast start"].to_numpy()[::HORIZON_HOURS] == starts.to_numpy()).all()
            and np.allclose(table["actual"].to_numpy().reshape(n, HORIZON_HOURS), actual, atol=1e-3, equal_nan=True))
    if not same:
        raise SystemExit(f"{shown_path(path)} is for other test windows than these. Run "
                         f"`python src/main.py {baseline} --save-forecasts` again with the same data, --start and --end.")
    column = lambda c: table[c].to_numpy().reshape(n, HORIZON_HOURS)
    suffixes = tuple(quantile_column("", alpha) for alpha in QUANTILES if alpha != 0.5)      # " q0.1", " q0.9"
    forecasts = {c: column(c) for c in table.columns if c not in TABLE_KEYS and not c.endswith(suffixes)}
    quantiles = {m: np.stack([column(quantile_column(m, alpha)) for alpha in QUANTILES], axis=-1)
                 for m in forecasts if all(quantile_column(m, alpha) in table.columns for alpha in QUANTILES)}
    return forecasts, quantiles
