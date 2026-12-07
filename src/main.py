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
                   RegionInputs, Run)


# --- The baselines ------------------------------------------------------------------------------
@dataclass(frozen=True)
class Baseline:
    module: str                         
    description: str
    models: tuple[str, ...]             # the models it forecasts with
    predict: str = "predict"            # the function of the module that forecasts a region
    weather: bool = False               # whether it needs the GFS weather
    choose_models: bool = False         # whether --models can select some of its models
    compare_with: tuple[str, ...] = ()  # the baselines whose saved forecasts it is compared with

BASELINES = {
    "baseline": Baseline("cfe_7day_baseline", "XGBoost and LightGBM on lags", (XGB, LGB, LGB_Q), choose_models=True),
    "weather": Baseline("cfe_7day_baseline", "XGBoost on lags, without and with GFS weather forecasts", (XGB, XGB_WX),
                        predict="predict_weather", weather=True),
    "chronos": Baseline("cfe_7day_chronos", "Chronos-2, zero-shot", (CHRONOS, CHRONOS_SMALL, CHRONOS_7D),
                        compare_with=("baseline",)),
    "chronos_weather": Baseline("cfe_7day_chronos", "Chronos-2, zero-shot, without and with GFS weather forecasts",
                                (CHRONOS, CHRONOS_WX), predict="predict_weather", weather=True, compare_with=("weather",)),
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

def load_compared(baseline: Baseline, inputs: RegionInputs) -> Prediction:
    """The saved forecasts of the region that the baseline is compared with, without the models it runs itself."""
    forecasts, quantiles = {}, {}
    for other in baseline.compare_with:
        saved, saved_quantiles = utils.load_saved_forecasts(other, inputs.region, inputs.starts, inputs.actual)
        new = [m for m in saved if m not in NAIVE and m not in baseline.models and m not in forecasts]
        forecasts |= {m: saved[m] for m in new}
        quantiles |= {m: saved_quantiles[m] for m in new if m in saved_quantiles}
    return Prediction(forecasts, quantiles)

def progress_line(inputs: RegionInputs, prediction: Prediction) -> str:
    _, test_start, test_end = utils.split_dates(cast(pd.DatetimeIndex, inputs.cfe.index))
    parts = [f"test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}", f"{len(inputs.starts)} forecasts"]
    if inputs.weather is not None and (uncovered := utils.share_without_weather(inputs.weather, inputs.starts)):
        parts.append(f"no weather for {uncovered:.1f}% of test hours")
    return ", ".join(parts + ([prediction.note] if prediction.note else []))

def main(argv=None):
    settings = parse_settings(argv)
    name = settings.baseline
    baseline = BASELINES[name]
    out_dir = utils.results_dir(name)
    own, options = list(baseline.models), {}
    if baseline.choose_models:
        own = [m for m in own if settings.models is None or cli_name(m) in settings.models]
        options["models"] = own

    utils.use_data(settings.data, settings.regions, baseline.weather)
    regions = utils.find_regions(settings.regions, weather=baseline.weather)
    predict = getattr(importlib.import_module(baseline.module), baseline.predict)
    print(f"{name}: {', '.join(own)}\n{len(regions)} regions: {', '.join(regions)}\n", flush=True)

    # Forecast every region
    runs: dict[str, Run] = {}
    details, t_start = None, time.time()
    for k, region in enumerate(regions, 1):
        t0 = time.time()
        print(f"[{k}/{len(regions)}] {region}", flush=True)
        inputs = load_inputs(region, settings, baseline.weather)
        saved = load_compared(baseline, inputs)         # before the slow step, so that a missing file shows up straight away
        if baseline.compare_with:
            print(f"    saved forecasts to compare with: {', '.join(saved.forecasts) or 'none'}", flush=True)
        prediction = predict(inputs, **options)
        naive = {m: f(inputs.history) for m, f in NAIVE.items()}
        runs[region] = Run(inputs.starts, inputs.history, inputs.actual, naive | saved.forecasts | prediction.forecasts,
                           prediction.quantiles | saved.quantiles)
        if region == SPECIAL_REGION:
            details = prediction.details
        if settings.save_forecasts:                     # now, so that an interrupted run keeps the regions it finished
            run = runs[region]
            table = utils.forecast_table(run.starts, run.actual, run.forecasts, run.quantiles)
            utils.save_table(table, out_dir / "forecasts" / f"{region}_forecasts.csv", index=False, float_format="%.3f")
        elapsed = time.time() - t_start
        print(f"    {progress_line(inputs, prediction)}, {time.time() - t0:.0f}s | total {elapsed / 60:.1f} min, "
              f"~{elapsed / k * (len(regions) - k) / 60:.1f} min left", flush=True)

    # Compare with a saved model only if every region has it
    found = list(dict.fromkeys(m for run in runs.values() for m in run.forecasts if m not in NAIVE and m not in own))
    compared = [m for m in found if all(m in run.forecasts for run in runs.values())]
    for run in runs.values():
        for m in set(found) - set(compared):
            run.quantiles.pop(m, None)
    for other in baseline.compare_with:
        without = [r for r in regions if not (utils.results_dir(other) / "forecasts" / f"{r}_forecasts.csv").exists()]
        if without:
            print(f"\nNo saved forecasts of {other} for {', '.join(without)}, so {name} is not compared with it. To compare them, first "
                  f"run `python src/main.py {other} --save-forecasts` with the same --regions, --start and --end.")

    # Score, report and save
    models = list(NAIVE) + compared + own
    scores, quantile_scores = utils.score_runs(runs, models)
    results = reports.Results(own, compared, scores, quantile_scores, {r: run.actual.mean() for r, run in runs.items()}, details)
    by_hour = {}
    if plots.FIGURES[name].hours_without is not None:
        by_hour = {r: utils.error_by_hour_of_day(r, run.starts, run.actual, {m: run.forecasts[m] for m in models}) for r, run in runs.items()}
    reports.REPORTS[name](results)
    print()
    reports.save_tables(name, results, by_hour, out_dir)
    plots.save_figures(name, runs, models, results.summary([]), by_hour, out_dir)

if __name__ == "__main__":
    main()
