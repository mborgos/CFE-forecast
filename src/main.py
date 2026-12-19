"""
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
# Each group is a set of models that are run and scored together: `python src/main.py <group>`. The models are run without and
# with the GFS weather forecasts, or with --no-weather only without them.

@dataclass(frozen=True)
class ModelGroup:
    description: str
    file: str                           # the file in models/ whose predict function forecasts a region
    models: list[str]                   # the models to run with --no-weather
    weather_models: list[str]           # the models to run by default: without and with the weather
    compare_with: tuple[str, ...] = ()  # the groups whose saved forecasts it is compared with

MODEL_GROUPS = {
    "xgboost": ModelGroup("XGBoost", "xgboost_model", [XGB], weather_models=[XGB, XGB_WX]),
    "lightgbm": ModelGroup("LightGBM, point and quantile forecasts", "lightgbm_model", [LGB, LGB_Q],
                           weather_models=[LGB, LGB_Q, LGB_WX, LGB_Q_WX], compare_with=("xgboost",)),
    "chronos": ModelGroup("Chronos-2, zero-shot", "chronos_model", [CHRONOS, CHRONOS_SMALL, CHRONOS_7D],
                          weather_models=[CHRONOS, CHRONOS_WX], compare_with=("xgboost", "lightgbm")),
    "tft": ModelGroup("Temporal Fusion Transformer, point and quantile forecasts", "tft_model", [TFT, TFT_Q],
                      weather_models=[TFT, TFT_Q, TFT_WX, TFT_Q_WX], compare_with=("xgboost", "lightgbm")),
    "logistic": ModelGroup("Logistic regression on %CFE as the share of carbon-free energy", "logistic_model", [LOGIT],
                           weather_models=[LOGIT, LOGIT_WX]),
}


# --- Command line -------------------------------------------------------------------------------
def parse_settings(argv=None) -> argparse.Namespace:
    def date(text):
        pd.Timestamp(text)                      # fails on anything that is not a date
        return text
    parser = argparse.ArgumentParser(description="Run and score a group of 7-day %CFE forecast models.")
    commands = parser.add_subparsers(dest="group", required=True, metavar="GROUP")
    for name, group in MODEL_GROUPS.items():
        command = commands.add_parser(name, help=group.description, description=group.description)
        command.add_argument("--regions", nargs="+", metavar="REGION",
                             help="regions to score (default: every region with the data the run needs)")
        command.add_argument("--no-weather", dest="weather", action="store_false",
                             help="run only models without weather, on electricity data alone (default: without and with the GFS weather)")
        command.add_argument("--start", type=date, metavar="DATE",
                             help="first day of electricity data to use, e.g. 2023-01-01 (default: the first day available)")
        command.add_argument("--end", type=date, metavar="DATE",
                             help="last day of electricity data to use, included (default: the last day available)")
        command.add_argument("--save-forecasts", action="store_true",
                             help="save every forecast to forecasts/<REGION>_forecasts.csv in the results folder")
        command.add_argument("--data", choices=["auto", "local", "hf"], default="auto",
                             help="local: the data/ folder; hf: the Hugging Face dataset; "
                                  "auto (default): data/ if it has what the run needs, otherwise hf")
        tracking.add_options(command)
    settings = parser.parse_args(argv)
    if settings.start and settings.end and pd.Timestamp(settings.start) > pd.Timestamp(settings.end):
        parser.error("--start must not be after --end")
    return settings


# --- Run ----------------------------------------------------------------------------------------
def load_inputs(region: str, settings: argparse.Namespace) -> RegionInputs:
    cfe = utils.load_region(region, settings.start, settings.end)
    gfs = utils.load_weather(region) if settings.weather else None
    if gfs is not None and gfs.missing_runs:
        print(f"GFS run missing from the download, treated as missing: {', '.join(gfs.missing_runs)}")
    return RegionInputs(region, cfe, gfs, *utils.make_windows(cfe))

def find_saved_models(compare_with: list[str], new_models: list[str], regions: list[str]) -> dict[str, list[str]]:
    """The models to compare new_models with: for each run in compare_with, those that every region has saved forecasts of.
    A run that a region has no saved forecasts of is left out, with a message."""
    saved_models, found = {}, set(NAIVE + new_models)
    for run_name in compare_with:
        missing = [region for region in regions if not utils.forecasts_path(run_name, region).exists()]
        if missing:
            print(f"not compared with {run_name}: no saved forecasts for {', '.join(missing)}. To compare with it, first run "
                  f"`{utils.save_command(run_name)}` with the same --regions, --start and --end.", flush=True)
            continue
        models_by_region = [utils.saved_models(run_name, region) for region in regions]
        saved_models[run_name] = [m for m in models_by_region[0]
                                  if m not in found and all(m in models for models in models_by_region)]
        found.update(saved_models[run_name])
        print(f"compared with the saved forecasts of {run_name}: {', '.join(saved_models[run_name]) or 'none'}", flush=True)
    return saved_models

def progress_line(inputs: RegionInputs, prediction: Prediction) -> str:
    _, test_start, test_end = utils.split_dates(cast(pd.DatetimeIndex, inputs.cfe.index))
    parts = [f"test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}", f"{len(inputs.starts)} forecasts"]
    if inputs.weather is not None and (uncovered := utils.share_without_weather(inputs.weather, inputs.starts)):
        parts.append(f"no weather for {uncovered:.1f}% of test hours")
    return ", ".join(parts + ([prediction.note] if prediction.note else []))

def forecast_regions(settings: argparse.Namespace, run_name: str, regions: list[str], new_models: list[str],
                     saved_models: dict[str, list[str]], tracker: tracking.Tracker) -> tuple[dict[str, Run], pd.DataFrame | None]:
    """The forecasts of every region, and Prediction.details of SPECIAL_REGION.
    new_models: the models to run now; saved_models: the models whose forecasts are loaded, by the run that saved them."""
    # Only the file of this group is imported: on macOS, XGBoost and LightGBM crash when loaded together with the torch that
    # Chronos-2 and TFT use
    predict = importlib.import_module(f"models.{MODEL_GROUPS[settings.group].file}").predict
    runs, details, run_start = {}, None, time.time()
    for number, region in enumerate(regions, 1):
        region_start = time.time()
        print(f"[{number}/{len(regions)}] {region}", flush=True)
        inputs = load_inputs(region, settings)
        # before the slow step, so that a file for other test windows shows up straight away
        saved = [utils.load_saved_forecasts(name, inputs, models) for name, models in saved_models.items()]
        new = predict(inputs, new_models)
        runs[region] = Run(inputs, forecasts={}, quantiles={})
        for prediction in [naive.predict(inputs, NAIVE), *saved, new]:
            runs[region].forecasts.update(prediction.forecasts)
            runs[region].quantiles.update(prediction.quantiles)
        if region == SPECIAL_REGION:
            details = new.details
        if settings.save_forecasts:                     # now, so that an interrupted run keeps the regions it finished
            utils.save_forecasts(run_name, runs[region])
        weather = {} if inputs.weather is None else dict(
            missing_gfs_runs=len(inputs.weather.missing_runs),
            test_hours_without_weather_pct=round(utils.share_without_weather(inputs.weather, inputs.starts), 2))
        tracker.region(region, inputs.cfe, len(inputs.starts), note=new.note, **weather, seconds=round(time.time() - region_start))
        elapsed = time.time() - run_start
        print(f"    {progress_line(inputs, new)}, {time.time() - region_start:.0f}s | total {elapsed / 60:.1f} min, "
              f"~{elapsed / number * (len(regions) - number) / 60:.1f} min left", flush=True)
    return runs, details

def report_runs(run_name: str, weather: bool, runs: dict[str, Run], new_models: list[str], saved_models: list[str],
                details: pd.DataFrame | None):
    """Score the forecasts, print the tables, and save the tables and figures."""
    all_models = NAIVE + saved_models + new_models
    scores, quantile_scores = utils.score_runs(runs, all_models)
    mean_cfe = {region: run.inputs.actual.mean() for region, run in runs.items()}
    results = reports.Results(new_models, saved_models, scores, quantile_scores, mean_cfe, details)
    by_hour = {region: utils.error_by_hour_of_day(run, all_models) for region, run in runs.items()} if weather else {}
    reports.report(results)
    reports.save_tables(results, by_hour, results_dir(run_name))
    plots.save_figures(run_name, runs, all_models, results.summary([]), by_hour, results_dir(run_name))

def main(argv=None):
    settings = parse_settings(argv)
    group = MODEL_GROUPS[settings.group]
    suffix = "_weather" if settings.weather else ""
    run_name = settings.group + suffix                  # e.g. xgboost or xgboost_weather
    new_models = group.weather_models if settings.weather else group.models
    utils.use_data(settings.data, settings.regions, settings.weather)
    regions = utils.find_regions(settings.regions, weather=settings.weather)
    print(f"{run_name}: {', '.join(new_models)}\n{len(regions)} regions: {', '.join(regions)}", flush=True)
    tracker = tracking.Tracker(settings, results_dir(run_name), regions, new_models,
                               params={settings.group: utils.load_config(settings.group)})
    saved_models = find_saved_models([other + suffix for other in group.compare_with], new_models, regions)
    runs, details = forecast_regions(settings, run_name, regions, new_models, saved_models, tracker)
    report_runs(run_name, settings.weather, runs, new_models, [m for models in saved_models.values() for m in models], details)
    tracker.finish()

if __name__ == "__main__":
    main()
