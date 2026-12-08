from pathlib import Path
from typing import NamedTuple
import numpy as np
import pandas as pd
from utils import cfe_data
from utils.settings import HORIZON_HOURS, QUANTILES, results_dir, save_table, shown_path
from utils.weather_data import Weather


# --- What a model is given and returns --------------------------------------------------------
# For each region, main.py calls the predict function of the model group's file, such as models/xgboost_model.py. It takes
# RegionInputs and the names of the models to run, and returns a Prediction.

class RegionInputs(NamedTuple):
    region: str
    cfe: pd.Series              # the whole hourly series; a model may train only on what is before the test period
    weather: Weather | None     # None with --no-weather
    starts: pd.DatetimeIndex    # the test windows, from make_windows
    history: np.ndarray
    actual: np.ndarray          # for scoring only

class Prediction(NamedTuple):
    forecasts: dict[str, np.ndarray]            # model -> (forecast, hour ahead)
    quantiles: dict[str, np.ndarray] = {}       # model -> (forecast, hour ahead, quantile), for the models that have them
    note: str = ""                              # for the progress line, e.g. the number of trees
    details: pd.DataFrame | None = None         # a table describing the fitted model, e.g. its feature importance

class Run(NamedTuple):
    """The test forecasts of one region: the naive ones, the new ones and the saved ones they are compared with."""
    inputs: RegionInputs
    forecasts: dict[str, np.ndarray]
    quantiles: dict[str, np.ndarray]


# --- Saved forecasts --------------------------------------------------------------------------
# `python src/main.py <group> --save-forecasts` saves one table per region, with one row per forecast start and hour
# ahead: TABLE_KEYS, one column per model and, for the models with quantiles, "<model> q0.1" and "<model> q0.9". The
# median is the model's own column.

TABLE_KEYS = ["forecast start", "target time", "hours ahead", "actual"]

def forecasts_path(run_name: str, region: str) -> Path:
    return results_dir(run_name) / "forecasts" / f"{region}_forecasts.csv"

def save_command(run_name: str) -> str:
    """The command that saves the forecasts of a run."""
    group, option = run_name.removesuffix("_weather"), "" if run_name.endswith("_weather") else " --no-weather"
    return f"python src/main.py {group}{option} --save-forecasts"

def quantile_column(model: str, alpha: float) -> str:
    return model if alpha == 0.5 else f"{model} q{alpha:g}"

def save_forecasts(run_name: str, run: Run):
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
    save_table(table, forecasts_path(run_name, run.inputs.region), index=False, float_format="%.3f")

def saved_models(run_name: str, region: str) -> list[str]:
    """The models in the region's saved forecasts."""
    columns = pd.read_csv(forecasts_path(run_name, region), nrows=0).columns
    suffixes = tuple(quantile_column("", alpha) for alpha in QUANTILES if alpha != 0.5)      # " q0.1", " q0.9"
    return [c for c in columns if c not in TABLE_KEYS and not c.endswith(suffixes)]

def load_saved_forecasts(run_name: str, inputs: RegionInputs, models: list[str]) -> Prediction:
    """The region's saved forecasts of models, with quantiles for the models that have them. Stops when they are for
    other test windows than those of inputs (another --start or --end, or other data)."""
    path = forecasts_path(run_name, inputs.region)
    table = pd.read_csv(path, parse_dates=["forecast start"])
    shape = inputs.actual.shape                                                 # (forecast, hour ahead)
    same = (len(table) == inputs.actual.size
            and (table["forecast start"].to_numpy()[::HORIZON_HOURS] == inputs.starts.to_numpy()).all()
            and np.allclose(table["actual"].to_numpy().reshape(shape), inputs.actual, atol=1e-3, equal_nan=True))
    if not same:
        raise SystemExit(f"{shown_path(path)} is for other test windows than these. Run "
                         f"`{save_command(run_name)}` again with the same data, --start and --end.")
    forecasts = {m: table[m].to_numpy().reshape(shape) for m in models}
    quantiles = {}
    for m in models:
        columns = [quantile_column(m, alpha) for alpha in QUANTILES]
        if set(columns) <= set(table.columns):
            quantiles[m] = table[columns].to_numpy().reshape(*shape, len(QUANTILES))
    return Prediction(forecasts, quantiles)
