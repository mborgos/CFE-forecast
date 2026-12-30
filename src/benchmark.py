"""
Train every group of models and compare all the models with each other.

    python src/benchmark.py                               every model, without and with the weather
    python src/benchmark.py --no-weather                  every model, on electricity data alone
    python src/benchmark.py --groups xgboost lightgbm     the models of these groups only
    python src/benchmark.py --from-wandb xgboost tft:v3   the forecasts of these groups from W&B, the others trained

Every forecast is made in this run and kept in memory until the models are scored together, except those of the groups
of --from-wandb: the forecasts that `main.py <group> --wandb` uploaded, checked to be for the same test windows. Nothing
is read from results/. The groups and the other options are those of main.py, which trains and scores one group.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time
import reports
import tracking
import utils
from main import (MODEL_GROUPS, add_options, load_inputs, make_run, models_of, parse, predict, progress_line, report_runs,
                  track_region)
from utils import Prediction, RegionInputs, results_dir


def parse_settings(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train every group of 7-day %CFE forecast models and compare all the models.")
    parser.add_argument("--groups", nargs="+", choices=list(MODEL_GROUPS), default=list(MODEL_GROUPS), metavar="GROUP",
                        help=f"groups to train and compare: {', '.join(MODEL_GROUPS)} (default: all)")
    parser.add_argument("--from-wandb", nargs="+", default=[], metavar="GROUP[:VERSION]",
                        help="groups whose forecasts are taken from W&B instead of trained: the latest version uploaded by "
                             "`main.py <group> --wandb`, or VERSION, e.g. tft:v3 or an alias given on W&B")
    add_options(parser)
    settings = parse(parser, argv)
    settings.from_wandb = dict((item.split(":", 1) + ["latest"])[:2] for item in settings.from_wandb)    # group -> version
    if unknown := set(settings.from_wandb) - set(MODEL_GROUPS):
        parser.error(f"--from-wandb: no group {', '.join(sorted(unknown))}; the groups: {', '.join(MODEL_GROUPS)}")
    return settings

def forecast_groups(groups: list[str], inputs: dict[str, RegionInputs],
                    weather: bool) -> tuple[dict[str, list[Prediction]], dict[str, float]]:
    """By region: the Prediction of each group, and the seconds its models took.

    A group forecasts every region in a process of its own, which ends before the next group starts. The groups cannot
    share a process: on macOS, XGBoost and LightGBM crash when loaded together with the torch that Chronos-2 and TFT use.
    It also frees what a group holds, such as the Chronos-2 weights, before the next one trains."""
    predictions: dict[str, list[Prediction]] = {region: [] for region in inputs}
    seconds = dict.fromkeys(inputs, 0.0)
    new_process = multiprocessing.get_context("spawn")      # a new Python, with none of the libraries loaded
    for group in groups:
        models, group_start = models_of(group, weather), time.time()
        print(f"\n{group}: {', '.join(models)}", flush=True)
        with ProcessPoolExecutor(max_workers=1, mp_context=new_process) as process:
            for number, (region, region_inputs) in enumerate(inputs.items(), 1):
                region_start = time.time()
                print(f"[{number}/{len(inputs)}] {region}", flush=True)
                prediction = process.submit(predict, group, region_inputs, models).result()
                predictions[region].append(prediction)
                seconds[region] += time.time() - region_start
                elapsed = time.time() - group_start
                print(f"    {prediction.note + ', ' if prediction.note else ''}{time.time() - region_start:.0f}s | "
                      f"{group} {elapsed / 60:.1f} min, ~{elapsed / number * (len(inputs) - number) / 60:.1f} min left", flush=True)
    return predictions, seconds

def main(argv=None):
    settings = parse_settings(argv)
    groups = [group for group in MODEL_GROUPS if group in settings.groups or group in settings.from_wandb]
    run_name = "benchmark" + ("_weather" if settings.weather else "")
    models = [model for group in groups for model in models_of(group, settings.weather)]
    utils.use_data(settings.data, settings.regions, settings.weather)
    regions = utils.find_regions(settings.regions, weather=settings.weather)
    print(f"{run_name}: {', '.join(models)}\n{len(regions)} regions: {', '.join(regions)}", flush=True)
    tracker = tracking.Tracker(settings, results_dir(run_name), regions, models,
                               params={group: utils.load_config(group) for group in groups}, label=" + ".join(groups))

    inputs = {}
    for region in regions:                      # before the slow step, so that data a model cannot use shows up straight away
        inputs[region] = load_inputs(region, settings)
        print(f"    {region}: {progress_line(inputs[region])}", flush=True)
    loaded = {}                                 # before training too, so that forecasts that do not fit stop the run straight away
    for group, version in settings.from_wandb.items():
        folder = tracker.download_forecasts(f"forecasts-{group}{'_weather' if settings.weather else ''}:{version}")
        loaded[group] = {region: utils.load_forecasts(folder / f"{region}_forecasts.csv", inputs[region],
                                                      models_of(group, settings.weather)) for region in inputs}
    predictions, seconds = forecast_groups([g for g in groups if g not in loaded], inputs, settings.weather)
    for by_region in loaded.values():
        for region, prediction in by_region.items():
            predictions[region].append(prediction)

    runs = {}
    for region, region_inputs in inputs.items():
        runs[region] = make_run(region_inputs, predictions[region])
        if settings.save_forecasts:
            utils.save_forecasts(run_name, runs[region])
        track_region(tracker, region_inputs, "; ".join(p.note for p in predictions[region] if p.note), seconds[region])
    results = report_runs(run_name, settings.weather, runs, models)
    reports.report_rankings(results, results_dir(run_name))
    tracker.finish()

if __name__ == "__main__":
    main()
