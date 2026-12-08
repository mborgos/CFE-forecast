"""
The models are in cfe_7day_*.py, their hyperparameters in configs/, the tables in reports.py and the figures in plots.py.
"""
import argparse
from dataclasses import dataclass
import importlib
import time
from typing import cast
import pandas as pd
import plots
import reports
import utils
from utils import (CHRONOS, CHRONOS_7D, CHRONOS_SMALL, CHRONOS_WX, LGB, LGB_Q, NAIVE, SPECIAL_REGION, XGB, XGB_WX, Prediction,
                   RegionInputs, Run, results_dir)


# --- The baselines ------------------------------------------------------------------------------
@dataclass(frozen=True)
class Baseline:
    module: str                         # the file with its models, imported only when it runs: see cfe_7day_chronos.py
    description: str
    models: tuple[str, ...]             # the models it forecasts with
    predict: str = "predict"            # the function of the module that forecasts a region
    weather: bool = False               # whether it needs the GFS weather
    choose_models: bool = False         # whether --models can select some of its models
    compare_with: str | None = None     # the baseline whose saved forecasts it is compared with
    by_hour_of_day: bool = False        # whether the error by local hour of day is saved and drawn

BASELINES = {
    "baseline": Baseline("cfe_7day_baseline", "XGBoost and LightGBM on lags", (XGB, LGB, LGB_Q), choose_models=True),
    "weather": Baseline("cfe_7day_baseline", "XGBoost on lags, without and with GFS weather forecasts", (XGB, XGB_WX),
                        predict="predict_weather", weather=True, by_hour_of_day=True),
    "chronos": Baseline("cfe_7day_chronos", "Chronos-2, zero-shot", (CHRONOS, CHRONOS_SMALL, CHRONOS_7D),
                        compare_with="baseline"),
    "chronos_weather": Baseline("cfe_7day_chronos", "Chronos-2, zero-shot, without and with GFS weather forecasts",
                                (CHRONOS, CHRONOS_WX), predict="predict_weather", weather=True, compare_with="weather",
                                by_hour_of_day=True),
}


# --- Command line -------------------------------------------------------------------------------
def cli_name(model: str) -> str:
    return model.lower().replace(" ", "-")      # xgboost, lightgbm, lightgbm-quantile

def parse_settings(argv=None) -> argparse.Namespace:
    def date(text):
        pd.Timestamp(text)                      # fails on anything that is not a date
        return text
    parser = argparse.ArgumentParser(description="Run one of the 7-day %CFE forecast baselines.")
    commands = parser.add_subparsers(dest="baseline", required=True, metavar="BASELINE")
    for name, baseline in BASELINES.items():
        p = commands.add_parser(name, help=baseline.description, description=baseline.description)
        p.add_argument("--regions", nargs="+", metavar="REGION",
                       help=f"regions to score (default: every region with electricity{' and weather' if baseline.weather else ''} data)")
        p.add_argument("--start", type=date, metavar="DATE",
                       help="first day of electricity data to use, e.g. 2023-01-01 (default: the first day available)")
        p.add_argument("--end", type=date, metavar="DATE", help="last day of electricity data to use, included (default: the last day available)")
        p.add_argument("--save-forecasts", action="store_true",
                       help="save every forecast to forecasts/<REGION>_forecasts.csv in the results folder")
        p.add_argument("--data", choices=["auto", "local", "hf"], default="auto",
                       help="local: the data/ folder; hf: the Hugging Face dataset; auto (default): data/ if it has what the run needs, otherwise hf")
        if baseline.choose_models:
            names = [cli_name(m) for m in baseline.models]
            p.add_argument("--models", nargs="+", choices=names, metavar="MODEL", help=f"models to run, from: {', '.join(names)} (default: all)")
    settings = parser.parse_args(argv)
    if settings.start and settings.end and pd.Timestamp(settings.start) > pd.Timestamp(settings.end):
        parser.error("--start must not be after --end")
    return settings


# --- Run ----------------------------------------------------------------------------------------
def load_inputs(region: str, settings: argparse.Namespace, weather: bool) -> RegionInputs:
    cfe = utils.load_region(region, settings.start, settings.end)
    gfs = utils.load_weather(region) if weather else None
    if gfs is not None and gfs.missing_runs:
        print(f"    GFS run missing from the download, treated as missing: {', '.join(gfs.missing_runs)}")
    return RegionInputs(region, cfe, gfs, *utils.make_windows(cfe))

def models_to_compare(name: str, regions: list[str]) -> list[str]:
    """The models of the compare_with baseline that every region has saved forecasts of, without the models that the
    baseline runs itself. None, with a message, if a region has no saved forecasts."""
    baseline, other = BASELINES[name], BASELINES[name].compare_with
    if other is None:
        return []
    without = [r for r in regions if not utils.forecasts_path(other, r).exists()]
    if without:
        print(f"No saved forecasts of {other} for {', '.join(without)}, so {name} is not compared with it. To compare them, first "
              f"run `python src/main.py {other} --save-forecasts` with the same --regions, --start and --end.\n", flush=True)
        return []
    saved = [utils.saved_models(other, r) for r in regions]
    compared = [m for m in saved[0] if all(m in s for s in saved) and m not in NAIVE and m not in baseline.models]
    print(f"compared with the saved forecasts of {other}: {', '.join(compared) or 'none'}\n", flush=True)
    return compared

def progress_line(inputs: RegionInputs, prediction: Prediction) -> str:
    _, test_start, test_end = utils.split_dates(cast(pd.DatetimeIndex, inputs.cfe.index))
    parts = [f"test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}", f"{len(inputs.starts)} forecasts"]
    if inputs.weather is not None and (uncovered := utils.share_without_weather(inputs.weather, inputs.starts)):
        parts.append(f"no weather for {uncovered:.1f}% of test hours")
    return ", ".join(parts + ([prediction.note] if prediction.note else []))

def forecast_regions(settings: argparse.Namespace, regions: list[str], own: list[str],
                     compared: list[str]) -> tuple[dict[str, Run], pd.DataFrame | None]:
    """The forecasts of every region, and Prediction.details of SPECIAL_REGION."""
    name, baseline = settings.baseline, BASELINES[settings.baseline]
    predict = getattr(importlib.import_module(baseline.module), baseline.predict)
    options = {"models": own} if baseline.choose_models else {}
    runs, details, t_start = {}, None, time.time()
    for k, region in enumerate(regions, 1):
        t0 = time.time()
        print(f"[{k}/{len(regions)}] {region}", flush=True)
        inputs = load_inputs(region, settings, baseline.weather)
        # before the slow step, so that a file for other test windows shows up straight away
        saved = utils.load_saved_forecasts(baseline.compare_with, inputs, compared) if compared else Prediction({})
        prediction = predict(inputs, **options)
        naive = {m: f(inputs.history) for m, f in NAIVE.items()}
        runs[region] = Run(inputs, naive | saved.forecasts | prediction.forecasts, prediction.quantiles | saved.quantiles)
        if region == SPECIAL_REGION:
            details = prediction.details
        if settings.save_forecasts:                     # now, so that an interrupted run keeps the regions it finished
            utils.save_forecasts(name, runs[region])
        elapsed = time.time() - t_start
        print(f"    {progress_line(inputs, prediction)}, {time.time() - t0:.0f}s | total {elapsed / 60:.1f} min, "
              f"~{elapsed / k * (len(regions) - k) / 60:.1f} min left", flush=True)
    return runs, details

def report_runs(name: str, runs: dict[str, Run], own: list[str], compared: list[str], details: pd.DataFrame | None):
    """Score the forecasts, print the tables, and save the tables and figures."""
    models = list(NAIVE) + compared + own
    scores, quantile_scores = utils.score_runs(runs, models)
    mean_cfe = {region: run.inputs.actual.mean() for region, run in runs.items()}
    results = reports.Results(own, compared, scores, quantile_scores, mean_cfe, details)
    by_hour = {}
    if BASELINES[name].by_hour_of_day:
        by_hour = {region: utils.error_by_hour_of_day(run, models) for region, run in runs.items()}
    reports.REPORTS[name](results)
    print()
    reports.save_tables(name, results, by_hour, results_dir(name))
    plots.save_figures(name, runs, models, results.summary([]), by_hour, results_dir(name))

def main(argv=None):
    settings = parse_settings(argv)
    name, baseline = settings.baseline, BASELINES[settings.baseline]
    own = list(baseline.models)
    if baseline.choose_models and settings.models:
        own = [m for m in own if cli_name(m) in settings.models]
    utils.use_data(settings.data, settings.regions, baseline.weather)
    regions = utils.find_regions(settings.regions, weather=baseline.weather)
    print(f"{name}: {', '.join(own)}\n{len(regions)} regions: {', '.join(regions)}\n", flush=True)

    compared = models_to_compare(name, regions)
    runs, details = forecast_regions(settings, regions, own, compared)
    report_runs(name, runs, own, compared, details)

if __name__ == "__main__":
    main()
