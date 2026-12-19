"""
Train and score one group of models: `python src/main.py <group>`. To train every group and compare all the models with
each other, run benchmark.py.

The models are in models/, their hyperparameters in configs/, the tables in reports.py and the figures in plots.py.
"""
import argparse
from dataclasses import dataclass
import importlib
import time
from typing import cast
import pandas as pd
import plots
import reports
import tracking
import utils
from models import naive
from utils import (CHRONOS, CHRONOS_7D, CHRONOS_SMALL, CHRONOS_WX, LGB, LGB_Q, LGB_Q_WX, LGB_WX, LOGIT, LOGIT_WX, NAIVE, SPECIAL_REGION, TFT,
                   TFT_Q, TFT_Q_WX, TFT_WX, XGB, XGB_WX, Prediction, RegionInputs, Run, results_dir)


# --- The model groups ---------------------------------------------------------------------------
# Each group is a set of models that are run and scored together: `python src/main.py <group>`. The models are run with the
# GFS weather forecasts, or with --no-weather without them.

@dataclass(frozen=True)
class ModelGroup:
    description: str
    file: str                           # the file in models/ whose predict function forecasts a region
    models: list[str]                   # the models to run with --no-weather
    weather_models: list[str]           # the models to run by default: with the weather

MODEL_GROUPS = {
    "xgboost": ModelGroup("XGBoost", "xgboost_model", [XGB], weather_models=[XGB_WX]),
    "lightgbm": ModelGroup("LightGBM, point and quantile forecasts", "lightgbm_model", [LGB, LGB_Q],
                           weather_models=[LGB_WX, LGB_Q_WX]),
    "chronos": ModelGroup("Chronos-2, zero-shot", "chronos_model", [CHRONOS, CHRONOS_SMALL, CHRONOS_7D],
                          weather_models=[CHRONOS_WX]),
    "tft": ModelGroup("Temporal Fusion Transformer, point and quantile forecasts", "tft_model", [TFT, TFT_Q],
                      weather_models=[TFT_WX, TFT_Q_WX]),
    "logistic": ModelGroup("Logistic regression on %CFE as the share of carbon-free energy", "logistic_model", [LOGIT],
                           weather_models=[LOGIT_WX]),
}

def models_of(group: str, weather: bool) -> list[str]:
    """The models of a group that a run trains."""
    return MODEL_GROUPS[group].weather_models if weather else MODEL_GROUPS[group].models

def predict(group: str, inputs: RegionInputs, models: list[str]) -> Prediction:
    """The forecasts of a group's models for one region.

    Only the file of this group is imported: on macOS, XGBoost and LightGBM crash when loaded together with the torch that
    Chronos-2 and TFT use. So a process calls it for one group only; benchmark.py starts a process for each group."""
    return importlib.import_module(f"models.{MODEL_GROUPS[group].file}").predict(inputs, models)


# --- Command line -------------------------------------------------------------------------------
def add_options(parser: argparse.ArgumentParser):
    """The options of every group, which benchmark.py takes too."""
    def date(text):
        pd.Timestamp(text)                      # fails on anything that is not a date
        return text
    parser.add_argument("--regions", nargs="+", metavar="REGION",
                        help="regions to score (default: every region with the data the run needs)")
    parser.add_argument("--no-weather", dest="weather", action="store_false",
                        help="run only models without weather, on electricity data alone (default: the models with the GFS weather)")
    parser.add_argument("--start", type=date, metavar="DATE",
                        help="first day of electricity data to use, e.g. 2023-01-01 (default: the first day available)")
    parser.add_argument("--end", type=date, metavar="DATE",
                        help="last day of electricity data to use, included (default: the last day available)")
    parser.add_argument("--save-forecasts", action="store_true",
                        help="save every forecast to forecasts/<REGION>_forecasts.csv in the results folder")
    parser.add_argument("--data", choices=["auto", "local", "hf"], default="auto",
                        help="local: the data/ folder; hf: the Hugging Face dataset; "
                             "auto (default): data/ if it has what the run needs, otherwise hf")
    tracking.add_options(parser)

def parse(parser: argparse.ArgumentParser, argv=None) -> argparse.Namespace:
    settings = parser.parse_args(argv)
    if settings.start and settings.end and pd.Timestamp(settings.start) > pd.Timestamp(settings.end):
        parser.error("--start must not be after --end")
    return settings

def parse_settings(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and score a group of 7-day %CFE forecast models.")
    commands = parser.add_subparsers(dest="group", required=True, metavar="GROUP")
    for name, group in MODEL_GROUPS.items():
        add_options(commands.add_parser(name, help=group.description, description=group.description))
    return parse(parser, argv)


# --- Run ----------------------------------------------------------------------------------------
def load_inputs(region: str, settings: argparse.Namespace) -> RegionInputs:
    cfe = utils.load_region(region, settings.start, settings.end)
    gfs = utils.load_weather(region) if settings.weather else None
    if gfs is not None and gfs.missing_runs:
        print(f"GFS run missing from the download, treated as missing: {', '.join(gfs.missing_runs)}")
    return RegionInputs(region, cfe, gfs, *utils.make_windows(cfe))

def make_run(inputs: RegionInputs, predictions: list[Prediction]) -> Run:
    """The test forecasts of a region: the naive ones, then those of predictions."""
    run = Run(inputs, forecasts={}, quantiles={})
    for prediction in [naive.predict(inputs, NAIVE), *predictions]:
        run.forecasts.update(prediction.forecasts)
        run.quantiles.update(prediction.quantiles)
    return run

def progress_line(inputs: RegionInputs, note: str = "") -> str:
    """The test period of a region and its forecasts, then note, the Prediction.note of a model group."""
    _, test_start, test_end = utils.split_dates(cast(pd.DatetimeIndex, inputs.cfe.index))
    parts = [f"test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}", f"{len(inputs.starts)} forecasts"]
    if inputs.weather is not None and (uncovered := utils.share_without_weather(inputs.weather, inputs.starts)):
        parts.append(f"no weather for {uncovered:.1f}% of test hours")
    return ", ".join(parts + ([note] if note else []))

def track_region(tracker: tracking.Tracker, inputs: RegionInputs, note: str, seconds: float):
    """Tells the tracker how much data a region had, with note and the time its models took."""
    weather = {} if inputs.weather is None else dict(
        missing_gfs_runs=len(inputs.weather.missing_runs),
        test_hours_without_weather_pct=round(utils.share_without_weather(inputs.weather, inputs.starts), 2))
    tracker.region(inputs.region, inputs.cfe, len(inputs.starts), note=note, **weather, seconds=round(seconds))

def forecast_regions(settings: argparse.Namespace, run_name: str, regions: list[str], models: list[str],
                     tracker: tracking.Tracker) -> tuple[dict[str, Run], pd.DataFrame | None]:
    """The forecasts of every region, and Prediction.details of SPECIAL_REGION."""
    runs, details, run_start = {}, None, time.time()
    for number, region in enumerate(regions, 1):
        region_start = time.time()
        print(f"[{number}/{len(regions)}] {region}", flush=True)
        inputs = load_inputs(region, settings)
        prediction = predict(settings.group, inputs, models)
        runs[region] = make_run(inputs, [prediction])
        if region == SPECIAL_REGION:
            details = prediction.details
        if settings.save_forecasts:                     # now, so that an interrupted run keeps the regions it finished
            utils.save_forecasts(run_name, runs[region])
        track_region(tracker, inputs, prediction.note, time.time() - region_start)
        elapsed = time.time() - run_start
        print(f"    {progress_line(inputs, prediction.note)}, {time.time() - region_start:.0f}s | total {elapsed / 60:.1f} min, "
              f"~{elapsed / number * (len(regions) - number) / 60:.1f} min left", flush=True)
    return runs, details

def report_runs(run_name: str, weather: bool, runs: dict[str, Run], models: list[str],
                details: pd.DataFrame | None = None) -> reports.Results:
    """Score the forecasts of models and of the naive models, print the tables, and save the tables and figures."""
    all_models = NAIVE + models
    scores, quantile_scores = utils.score_runs(runs, all_models)
    mean_cfe = {region: run.inputs.actual.mean() for region, run in runs.items()}
    results = reports.Results(models, scores, quantile_scores, mean_cfe, details)
    by_hour = {region: utils.error_by_hour_of_day(run, all_models) for region, run in runs.items()} if weather else {}
    reports.report(results)
    reports.save_tables(results, by_hour, results_dir(run_name))
    plots.save_figures(run_name, runs, all_models, results.summary([]), by_hour, results_dir(run_name))
    return results

def main(argv=None):
    settings = parse_settings(argv)
    run_name = settings.group + ("_weather" if settings.weather else "")       # e.g. xgboost_weather or xgboost
    models = models_of(settings.group, settings.weather)
    utils.use_data(settings.data, settings.regions, settings.weather)
    regions = utils.find_regions(settings.regions, weather=settings.weather)
    print(f"{run_name}: {', '.join(models)}\n{len(regions)} regions: {', '.join(regions)}", flush=True)
    tracker = tracking.Tracker(settings, results_dir(run_name), regions, models,
                               params={settings.group: utils.load_config(settings.group)})
    runs, details = forecast_regions(settings, run_name, regions, models, tracker)
    report_runs(run_name, settings.weather, runs, models, details)
    tracker.upload_forecasts(run_name, runs, models)
    tracker.finish()

if __name__ == "__main__":
    main()
