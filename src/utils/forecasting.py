from pathlib import Path
from typing import NamedTuple
import numpy as np
import pandas as pd
from utils import cfe_data
from utils.settings import HORIZON_HOURS, QUANTILES, results_dir, save_table
from utils.weather_data import Weather


# --- What a model is given and returns --------------------------------------------------------
# For each region, main.py and benchmark.py call the predict function of a model group's file, such as
# models/xgboost_model.py. It takes RegionInputs and the names of the models to run, and returns a Prediction.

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
    """The test forecasts of one region: the naive ones and those of the models that were run."""
    inputs: RegionInputs
    forecasts: dict[str, np.ndarray]
    quantiles: dict[str, np.ndarray]


# --- Saved forecasts --------------------------------------------------------------------------
# With --save-forecasts, main.py and benchmark.py save one table per region, with one row per forecast start and hour
# ahead: the forecast start, target time, hours ahead and actual %CFE, then one column per model and, for the models
# with quantiles, "<model> q0.1" and "<model> q0.9". The median is the model's own column. With --wandb, main.py also
# uploads them to W&B, where benchmark.py --from-wandb reads them with load_forecasts.

def forecasts_path(run_name: str, region: str) -> Path:
    return results_dir(run_name) / "forecasts" / f"{region}_forecasts.csv"

def quantile_column(model: str, alpha: float) -> str:
    return model if alpha == 0.5 else f"{model} q{alpha:g}"

def save_forecasts(run_name: str, run: Run, path: Path | None = None):
    """Save the forecasts of run to path (default: forecasts_path)."""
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
    save_table(table, path or forecasts_path(run_name, run.inputs.region), index=False, float_format="%.3f")

def load_forecasts(path: Path, inputs: RegionInputs, models: list[str]) -> Prediction:
    """The forecasts of models in a table of save_forecasts, with quantiles for the models that have them. Stops when the
    table is missing, lacks a model or is for other test windows than those of inputs (another --start or --end, or
    other data)."""
    if not path.exists():
        raise SystemExit(f"No forecasts for {inputs.region}: {path} is missing.")
    table = pd.read_csv(path, parse_dates=["forecast start"])
    if missing := [m for m in models if m not in table.columns]:
        raise SystemExit(f"{path} has no forecasts of {', '.join(missing)}.")
    shape = inputs.actual.shape                                                 # (forecast, hour ahead)
    same = (len(table) == inputs.actual.size
            and (table["forecast start"].to_numpy()[::HORIZON_HOURS] == inputs.starts.to_numpy()).all()
            and np.allclose(table["actual"].to_numpy().reshape(shape), inputs.actual, atol=1e-3, equal_nan=True))
    if not same:
        raise SystemExit(f"{path} is for other test windows than these: other data, --start or --end.")
    forecasts = {m: table[m].to_numpy().reshape(shape) for m in models}
    quantiles = {}
    for m in models:
        columns = [quantile_column(m, alpha) for alpha in QUANTILES]
        if set(columns) <= set(table.columns):
            quantiles[m] = table[columns].to_numpy().reshape(*shape, len(QUANTILES))
    return Prediction(forecasts, quantiles)
