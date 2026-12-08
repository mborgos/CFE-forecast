"""What a baseline is given and returns, the two naive baselines, and saving and reading back forecasts."""
from pathlib import Path
from typing import NamedTuple
import numpy as np
import pandas as pd
from utils import cfe_data
from utils.settings import (HISTORY_DAYS, HORIZON_DAYS, HORIZON_HOURS, LAST_DAY, MEAN_7D, QUANTILES, results_dir, save_table,
                            shown_path)
from utils.weather_data import Weather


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
    inputs: RegionInputs
    forecasts: dict[str, np.ndarray]
    quantiles: dict[str, np.ndarray]


# --- The two naive baselines ------------------------------------------------------------------
# For a target hour t on forecast day k:
#   last day:    forecast(t) = y(t - 24k)
#   7-day mean:  forecast(t) = mean of y(t - 24(k + d)) for d = 0..6

def last_day(history: np.ndarray) -> np.ndarray:
    return np.tile(history[:, -24:], HORIZON_DAYS)

def mean_7d(history: np.ndarray) -> np.ndarray:
    profile = history.reshape(len(history), HISTORY_DAYS, 24).mean(axis=1)
    return np.tile(profile, HORIZON_DAYS)

NAIVE = {LAST_DAY: last_day, MEAN_7D: mean_7d}


# --- Saved forecasts --------------------------------------------------------------------------
# `python src/main.py <baseline> --save-forecasts` saves one table per region, with one row per forecast start and hour
# ahead: TABLE_KEYS, one column per model and, for the models with quantiles, "<model> q0.1" and "<model> q0.9". The
# median is the model's own column.

TABLE_KEYS = ["forecast start", "target time", "hours ahead", "actual"]

def forecasts_path(baseline: str, region: str) -> Path:
    return results_dir(baseline) / "forecasts" / f"{region}_forecasts.csv"

def quantile_column(model: str, alpha: float) -> str:
    return model if alpha == 0.5 else f"{model} q{alpha:g}"

def save_forecasts(baseline: str, run: Run):
    starts = run.inputs.starts
    table = pd.DataFrame({"forecast start": np.repeat(starts, HORIZON_HOURS),
                          "target time": cfe_data.target_times(starts),
                          "hours ahead": np.tile(np.arange(1, HORIZON_HOURS + 1), len(starts)),
                          "actual": run.inputs.actual.ravel()})
    for model, forecast in run.forecasts.items():
        table[model] = forecast.ravel()
    for model, q in run.quantiles.items():
        for j, alpha in enumerate(QUANTILES):
            if alpha != 0.5:
                table[quantile_column(model, alpha)] = q[..., j].ravel()
    save_table(table, forecasts_path(baseline, run.inputs.region), index=False, float_format="%.3f")

def saved_models(baseline: str, region: str) -> list[str]:
    """The models in the region's saved forecasts."""
    columns = pd.read_csv(forecasts_path(baseline, region), nrows=0).columns
    suffixes = tuple(quantile_column("", alpha) for alpha in QUANTILES if alpha != 0.5)      # " q0.1", " q0.9"
    return [c for c in columns if c not in TABLE_KEYS and not c.endswith(suffixes)]

def load_saved_forecasts(baseline: str, inputs: RegionInputs, models: list[str]) -> Prediction:
    """The region's saved forecasts of models, with quantiles for the models that have them. Stops when they are for
    other test windows than those of inputs (another --start or --end, or other data)."""
    path = forecasts_path(baseline, inputs.region)
    table = pd.read_csv(path, parse_dates=["forecast start"])
    shape = inputs.actual.shape                                                 # (forecast, hour ahead)
    same = (len(table) == inputs.actual.size
            and (table["forecast start"].to_numpy()[::HORIZON_HOURS] == inputs.starts.to_numpy()).all()
            and np.allclose(table["actual"].to_numpy().reshape(shape), inputs.actual, atol=1e-3, equal_nan=True))
    if not same:
        raise SystemExit(f"{shown_path(path)} is for other test windows than these. Run "
                         f"`python src/main.py {baseline} --save-forecasts` again with the same data, --start and --end.")
    forecasts = {m: table[m].to_numpy().reshape(shape) for m in models}
    quantiles = {}
    for m in models:
        columns = [quantile_column(m, alpha) for alpha in QUANTILES]
        if set(columns) <= set(table.columns):
            quantiles[m] = table[columns].to_numpy().reshape(*shape, len(QUANTILES))
    return Prediction(forecasts, quantiles)
