from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, NamedTuple, get_type_hints
import argparse
import json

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
HISTORY_HOURS = 24 * 7 # hours of history each forecast is given
DAY_LABELS = [f"day {k}" for k in range(1, HORIZON_DAYS + 1)] + ["all"]

ROOT = Path(__file__).resolve().parents[1]     # the repository
DATA_DIR = ROOT / "data"            # where data_collection.py writes
RESULTS_DIR = ROOT / "results"      # each script writes to its own folder here
CONFIG_DIR = ROOT / "configs"       # the hyperparameters of each model, <model>.json


# --- The %CFE series --------------------------------------------------------------------------
def load_cfe(region: str, cfe_sources: list[str] = CFE_SOURCES, start: str | None = None, end: str | None = None):
    """Hourly %CFE of a region, from the <region>_lifecycle_emissions.csv that data_collection.py writes:
    every hour present, no gaps and no negative generation. An hour with no generation at all takes the
    previous hour's value. start and end (dates such as "2024-01-01", end included) keep only that period."""
    df = pd.read_csv(DATA_DIR / region / f"{region}_lifecycle_emissions.csv", index_col=0, parse_dates=["UTC time"])
    gen = df.set_index("UTC time").drop(columns="carbon_intensity")
    total = gen.sum(axis=1).replace(0, np.nan)
    cfe = gen[[c for c in gen.columns if c in cfe_sources]].sum(axis=1) / total * 100
    return cfe.ffill().rename("cfe").loc[start:end]

def load_region(region: str, start: str | None = None, end: str | None = None) -> pd.Series:
    """load_cfe, stopping with a clear message if the period is empty or too short to train on."""
    cfe = load_cfe(region, start=start, end=end)
    if cfe.empty:
        raise SystemExit(f"{region}: no data between {start or 'the start'} and {end or 'the end'}.")
    val_start, _, _ = split_dates(cfe)
    if cfe.index[0] + pd.Timedelta(hours=HISTORY_HOURS + HORIZON_HOURS) > val_start: # no room for a single training window
        raise SystemExit(
            f"{region}: the data covers {cfe.index[0]:%Y-%m-%d} to {cfe.index[-1]:%Y-%m-%d}, which is too short. "
            f"The last {TEST_MONTHS} months are the test period and the {VAL_MONTHS} months before are for validation, "
            f"so each region needs well over {TEST_MONTHS + VAL_MONTHS} months of data. "
            "Choose a longer period with --start/--end, or download more data with `python src/data_collection.py electricity`.")
    return cfe

def find_regions(target_regions: Sequence[str] | None = None, weather: bool = False) -> list[str]:
    """The regions with electricity data in DATA_DIR, or target_regions after checking they have it.
    weather=True also requires the GFS weather: a region without it stops the run if it was asked for,
    and is skipped otherwise."""
    regions = sorted(region_folder.name for region_folder in DATA_DIR.glob("*") if (region_folder / f"{region_folder.name}_lifecycle_emissions.csv").exists())
    if target_regions:
        missing = sorted(set(target_regions) - set(regions))
        if missing:
            raise SystemExit(f"No data for {', '.join(missing)} in {DATA_DIR}. Regions with data: {', '.join(regions) or 'none'}.")
        regions = sorted(target_regions)
    if not regions:
        raise SystemExit(f"No <REGION>/<REGION>_lifecycle_emissions.csv in {DATA_DIR}. "
                         "Download the data with `python src/data_collection.py electricity` first.")
    if weather:
        no_weather = [r for r in regions if not weather_path(r).exists()]
        if target_regions and no_weather:
            raise SystemExit(f"No weather for {', '.join(no_weather)}: run `python src/data_collection.py weather` first.")
        if no_weather:
            print(f"skipped, no weather data: {', '.join(no_weather)}")
        regions = [r for r in regions if r not in no_weather]
        if not regions:
            raise SystemExit("No region has both electricity and weather data.")
    return regions


# --- Train, validation and test periods -------------------------------------------------------
def split_dates(cfe: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """(val_start, test_start, test_end) of a series. The test period is its last TEST_MONTHS months,
    validation the VAL_MONTHS months before that, and training everything earlier. Test forecasts
    start from test_start, and every target hour is before test_end."""
    test_end = (cfe.index[-1] + pd.Timedelta(hours=1)).floor("D")
    test_start = test_end - pd.DateOffset(months=TEST_MONTHS)
    val_start = test_start - pd.DateOffset(months=VAL_MONTHS)
    return val_start, test_start, test_end

# --- Forecast windows -------------------------------------------------------------------------
def make_windows(cfe: pd.Series, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
                 start_hour: int | None = START_HOUR) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """One row per forecast: its start time, the 168 hours before it (history) and the 168 hours to
    predict (actual). Every forecast is built from history alone. Without start and end, the windows
    of the test period. Scoring uses forecasts starting at START_HOUR; start_hour=None returns a
    window for every hour, which XGBoost and LightGBM use for training."""
    _, test_start, test_end = split_dates(cfe)
    start = test_start if start is None else start
    end = test_end if end is None else end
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
    profile = history.reshape(len(history), 7, 24).mean(axis=1)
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
    return DATA_DIR / region / "weather_data" / f"{region}_aggregated_weather_data.csv"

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
    level = round((QUANTILES[-1] - QUANTILES[0]) * 100)
    rows[f"{level}% coverage (%)"] = per_day(((a >= lo) & (a <= hi)) * 100.0)
    rows[f"{level}% width"] = per_day(hi - lo)
    return pd.DataFrame(rows, index=DAY_LABELS).T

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

# --- Command line and output ------------------------------------------------------------------
def date(text: str) -> str:
    """argparse type of a date or time option: fails on anything that is not one."""
    pd.Timestamp(text)
    return text

def add_data_options(p: argparse.ArgumentParser, regions: str = "every region in the data folder"):
    """The options of every training run: --regions, --start, --end and --save-forecasts. regions: the
    default of --regions, for the help. check_dates checks them once parsed."""
    p.add_argument("--regions", nargs="+", metavar="REGION", help=f"regions to score (default: {regions})")
    p.add_argument("--start", type=date, metavar="DATE", help="first day of electricity data to use, e.g. 2023-01-01 (default: the first day available)")
    p.add_argument("--end", type=date, metavar="DATE", help="last day of electricity data to use, included (default: the last day available)")
    add_save_forecasts(p)

def add_save_forecasts(p: argparse.ArgumentParser):
    p.add_argument("--save-forecasts", action="store_true", help="save every forecast to forecasts/<REGION>_forecasts.csv in the results folder")

def check_dates(parser: argparse.ArgumentParser, s: argparse.Namespace):
    if getattr(s, "start", None) and getattr(s, "end", None) and pd.Timestamp(s.start) > pd.Timestamp(s.end):
        parser.error("--start must not be after --end")

def show(title: str, table: pd.DataFrame, decimals: int = 2):
    print(f"\n{title}\n{table.round(decimals).to_string()}")

def shown_path(path: Path) -> Path:
    """path relative to the repository, for messages, when it is inside it."""
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path

def save_table(table: pd.DataFrame, path: Path, **to_csv):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, **to_csv)
    print("saved", shown_path(path))

def forecast_table(starts: pd.DatetimeIndex, actual: np.ndarray, forecasts: dict[str, np.ndarray],
                   quantiles: np.ndarray | None = None, quantile_model: str = "LightGBM quantile") -> pd.DataFrame:
    """Every forecast, one row per forecast start and hour ahead: the actual %CFE and one column per model.
    quantiles: optional (n, HORIZON_HOURS, len(QUANTILES)) forecasts of quantile_model, whose quantiles other
    than the median are added as "<quantile_model> q0.1", ..."""
    table = pd.DataFrame({"forecast start": np.repeat(starts, HORIZON_HOURS),
                          "target time": (starts.values[:, None] + np.arange(HORIZON_HOURS).astype("timedelta64[h]")).ravel(),
                          "hours ahead": np.tile(np.arange(1, HORIZON_HOURS + 1), len(starts)),
                          "actual": actual.ravel()})
    for name, forecast in forecasts.items():
        table[name] = forecast.ravel()
    if quantiles is not None:
        for j, alpha in enumerate(QUANTILES):
            if alpha != 0.5:
                table[f"{quantile_model} q{alpha:g}"] = quantiles[..., j].ravel()
    return table

# --- Model settings (configs/<model>.json) ----------------------------------------------------
def load_config(name: str, path: str | Path | None = None) -> dict[str, Any]:
    """The hyperparameters of a model: configs/<name>.json, or the JSON file at path."""
    file = Path(path) if path else CONFIG_DIR / f"{name}.json"
    if not file.exists():
        raise SystemExit(f"No settings file {shown_path(file)}.")
    return json.loads(file.read_text())

def config_from_dict(cls: Any, values: dict[str, Any], where: str = "") -> Any:
    """An instance of the dataclass cls from a JSON object: every field must be given and no other key,
    nested dataclasses are built from nested objects, and lists become tuples where the field is a tuple."""
    where = where or cls.__name__
    names = {f.name for f in fields(cls)}
    unknown, missing = sorted(set(values) - names), sorted(names - set(values))
    if unknown or missing:
        raise SystemExit(f"Settings {where}: " + "; ".join(
            ([f"unknown {', '.join(unknown)}"] if unknown else []) + ([f"missing {', '.join(missing)}"] if missing else [])))
    hints = get_type_hints(cls)
    out = {}
    for name, value in values.items():
        kind = hints[name]
        if is_dataclass(kind):
            value = config_from_dict(kind, value, f"{where}.{name}")
        elif getattr(kind, "__origin__", None) is tuple:
            value = tuple(value)
        out[name] = value
    return cls(**out)

# --- Shared by the models that use generation per source and the weather (TFT, CarbonCast) --------
def hours_since_epoch(times) -> np.ndarray:
    """Hours since 1970-01-01 of tz-naive UTC times (a Timestamp, an index or an array)."""
    return np.asarray(times, dtype="datetime64[h]").astype(np.int64)

def load_generation(region: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Generation (MW) of every source with any generation, on index. Like load_cfe, an hour with no
    generation at all takes the previous hour's values."""
    df = pd.read_csv(DATA_DIR / region / f"{region}_lifecycle_emissions.csv", index_col=0, parse_dates=["UTC time"])
    gen = df.set_index("UTC time").drop(columns="carbon_intensity").clip(lower=0).astype(np.float64)
    gen = gen.loc[:, gen.sum() > 0]
    gen[gen.sum(axis=1) == 0] = np.nan
    return gen.ffill().fillna(0).reindex(index).ffill().fillna(0)

@dataclass
class WeatherRuns:
    """GFS 00 UTC runs of one region as a network takes them: one per day, no gaps, no missing values."""
    first_day: int                  # day of the first run, in days since 1970-01-01
    table: np.ndarray               # (run, lead 0..RUN_HOURS-1, variable), float64

def fill_missing_runs(runs: np.ndarray) -> np.ndarray:
    """runs (run, lead, variable) with NaN where load_weather found a run missing: each missing value
    takes the previous run's forecast for the same time (lead + 24; past the last lead, 24 h earlier),
    and anything still missing (e.g. a missing first run) the variable's mean."""
    table = np.asarray(runs, dtype=np.float64).copy()
    for k in range(1, len(table)):
        prev = table[k - 1]
        shifted = np.concatenate([prev[24:], prev[RUN_HOURS - 24:]])     # leads 0-143: +24 h; 144-167: same lead
        table[k] = np.where(np.isnan(table[k]), shifted, table[k])
    means = np.nanmean(table, axis=(0, 1))
    return np.where(np.isnan(table), means, table)

def load_weather_runs(region: str) -> WeatherRuns | None:
    """load_weather for a neural network: missing runs filled (fill_missing_runs), temperatures in °C
    and precipitation as log(1 + mm). None if the region has no weather data."""
    if not weather_path(region).exists():
        return None
    w = load_weather(region)
    if w.missing_runs:
        print(f"{region}: GFS run missing from the download, replaced by the previous day's run: {', '.join(w.missing_runs)}")
    table = fill_missing_runs(w.runs)
    names = list(WEATHER_COLUMNS)
    for v in ("temperature", "dew point"):
        table[..., names.index(v)] -= 273.15                                # K -> °C
    p = names.index("precipitation")
    table[..., p] = np.log1p(np.clip(table[..., p], 0, None))               # heavily skewed
    return WeatherRuns(int(hours_since_epoch(w.first_run)) // 24, table)

def score_sources(actual: np.ndarray, forecast: np.ndarray, sources: list[str]) -> pd.DataFrame:
    """MAE (MW) and MAE relative to the mean generation (%) of every source, by forecast day, from
    (forecast, hour ahead, source) arrays."""
    err = np.abs(forecast - actual).reshape(len(actual), HORIZON_DAYS, 24, len(sources))
    mean = np.maximum(actual.mean(axis=(0, 1)), 1e-9)
    rows = {}
    for k, s in enumerate(sources):
        mae = [err[:, d, :, k].mean() for d in range(HORIZON_DAYS)] + [err[..., k].mean()]
        rows[(s, "MAE (MW)")] = mae
        rows[(s, "MAE / mean generation (%)")] = list(np.array(mae) / mean[k] * 100)
    return pd.DataFrame(rows, index=DAY_LABELS).T.rename_axis(["source", "metric"])

def other_results(results_folders: Sequence[str], exclude: Sequence[str] = ()) -> tuple[pd.DataFrame, list[str]]:
    """MAE over the 7-day window of the learned models in the last results of other models
    (results/<folder>/scores_by_day.csv), if any, and a note on where each came from."""
    found: list[pd.DataFrame] = []
    sources: list[str] = []
    for folder in results_folders:
        path = RESULTS_DIR / folder / "scores_by_day.csv"
        if path.exists():
            mae = pd.read_csv(path, index_col=[0, 1, 2]).xs("MAE", level="metric")["all"].unstack("model")
            seen = set(NAIVE) | set(exclude) | {c for f in found for c in f.columns}
            mae = mae[[c for c in mae.columns if c not in seen]]        # e.g. XGBoost is in both baseline and weather results
            if len(mae.columns):
                found.append(mae)
                sources.append(f"{', '.join(mae.columns)} from {shown_path(path)}")
    return (pd.concat(found, axis=1) if found else pd.DataFrame()), sources

