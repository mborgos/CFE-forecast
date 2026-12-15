"""7-day %CFE forecasts with Chronos-2 given GFS weather forecasts as covariates.

The zero-shot Chronos-2 of cfe_7day_chronos.py, also given the five GFS variables of cfe_7day_weather.py, over
the context and for the 168 hours ahead. It is scored against Chronos-2 without weather, the naive baselines,
and the saved test forecasts of XGBoost and XGBoost + weather (run `cfe_7day_weather.py --save-forecasts`
first). Both Chronos-2 models' intervals are also reported calibrated on the validation period.

Like cfe_7day_chronos.py, it imports neither LightGBM nor XGBoost.
"""
import time

import numpy as np
import pandas as pd

import plots
import tracking
import utils
from cfe_7day_chronos import CHRONOS, SIZES, CONTEXT_HOURS, Run, chronos_forecast_progress, contexts, load_chronos, scores
from utils import HORIZON_HOURS, INTERVAL, NAIVE, QUANTILES, SPECIAL_REGION, WEATHER_COLUMNS, Weather, show

OUT_DIR = utils.RESULTS_DIR / "cfe_7day_chronos_weather"
WEATHER_SCRIPT = "cfe_7day_weather"     # script whose saved test forecasts are compared

CHRONOS_WX = "Chronos-2 + weather"
LAGS, XGB_WX = "XGBoost", "XGBoost + weather"               # model names used by cfe_7day_weather.py
CALIBRATED = " (calibrated)"                                # suffix for a model's calibrated intervals
VARIABLES = list(WEATHER_COLUMNS)                           # wind speed, temperature, dew point, solar radiation, precipitation
# Pairs compared on MAE, in % (negative: the first is better). "best naive": the better naive model of each day.
COMPARISONS = [(CHRONOS_WX, CHRONOS), (XGB_WX, LAGS), (CHRONOS_WX, XGB_WX), (CHRONOS, LAGS), (CHRONOS_WX, "best naive")]


# --- Weather as Chronos-2 covariates ------------------------------------------------------------
# The weather of cfe_7day_weather.py (same variables, repairs and GFS run per forecast), given as:
#   past covariates     over the context hours, from each day's own run at leads 0-23 (near-observed weather)
#   future covariates   over the 168 hours ahead, from the 00 UTC run of the start day
# Missing weather is NaN, which Chronos-2 treats as missing. It is not told how %CFE depends on the weather:
# it infers that from the context, where it sees both.

def weather_inputs(weather: Weather, starts: pd.DatetimeIndex, context: list[np.ndarray]) -> list[dict]:
    """One Chronos-2 input per forecast: the %CFE context as target, the weather over the same hours as past
    covariates, and the forecast for the 168 hours ahead as future covariates."""
    hours = max(len(target) for target in context)
    past = utils.past_weather(weather, starts, hours)              # (forecast, hour, variable)
    future = utils.forecast_weather(weather, starts)               # (forecast, hour ahead, variable)
    return [{"target": target,
             "past_covariates": {v: past[i, hours - len(target):, j] for j, v in enumerate(VARIABLES)},
             "future_covariates": {v: future[i, :, j] for j, v in enumerate(VARIABLES)}}
            for i, target in enumerate(context)]

def chronos_quantiles(pipeline, cfe: pd.Series, weather: Weather, starts: pd.DatetimeIndex, context_hours: int,
                      period: str = "test") -> dict[str, np.ndarray]:
    """Chronos-2 forecasts without and with the weather: {model: (forecast, hour ahead, quantile)}."""
    # With the weather a forecast is 6 series, so a batch holds ~10 forecasts: as fast on an M4, far less memory
    context = contexts(cfe, starts, context_hours)
    without = chronos_forecast_progress(pipeline, context, f"{period:10} {CHRONOS}")
    print(f"    {period:10} preparing weather covariates...", flush=True)
    inputs = weather_inputs(weather, starts, context)
    return {CHRONOS: without, CHRONOS_WX: chronos_forecast_progress(pipeline, inputs, f"{period:10} {CHRONOS_WX}")}


# --- Calibrated intervals -----------------------------------------------------------------------
# - Why: the past covariates are near-observed weather, the future ones forecasts up to 7 days ahead.
#   Chronos-2 trusts both equally, so with the weather its intervals get too narrow as the lead grows.
# - How: both Chronos models also forecast the validation period (the VAL_MONTHS before the test period).
#   utils.calibrate_quantiles then shifts the 0.1 and 0.9 quantiles of each forecast day until 10% and 90%
#   of the validation actuals fall below them. The median, the point forecast, is unchanged.
# - Caveats: validation and test months are different seasons. Part of the validation period predates
#   Chronos-2's release; if it was in the training data, the calibrated intervals are too narrow.


# --- Run ----------------------------------------------------------------------------------------

def report(runs: dict[str, Run], models: list[str]):
    all_scores, all_q = scores(runs, models)
    all_mae = all_scores.xs("MAE", level="metric")
    regions = list(runs)

    mae = {m: all_mae.xs(m, level="model") for m in models} | {"best naive": utils.best_naive(all_mae)}
    change = {f"{a} against {b}": (mae[a] / mae[b] - 1) * 100 for a, b in COMPARISONS if a in mae and b in mae}

    if SPECIAL_REGION in runs:
        by_metric = pd.MultiIndex.from_product([["MAE", "RMSE", "bias"], models], names=["metric", "model"])
        show(f"{SPECIAL_REGION}: scores by forecast day (pp)", all_scores.loc[SPECIAL_REGION].swaplevel().reindex(by_metric))
        show(f"{SPECIAL_REGION}: MAE by forecast day (%, negative: the first model is better)",
             pd.DataFrame({name: c.loc[SPECIAL_REGION] for name, c in change.items()}).T, decimals=1)
        show(f"{SPECIAL_REGION}: quantile forecasts, pinball loss (pp) and interval", all_q.loc[SPECIAL_REGION])

    summary = utils.summary_table(all_mae, models, [], {r: run.actual.mean() for r, run in runs.items()})
    show("All regions: MAE over the 7-day window (pp)", summary)

    window = pd.DataFrame({name: c["all"] for name, c in change.items()})
    wins = (window < 0).sum()
    window.loc["mean over regions"] = window.mean()
    window.loc["median over regions"] = window.iloc[:-1].median()
    show("All regions: MAE over the 7-day window (%, negative: the first model is better)", window, decimals=1)
    print("The first model is better in: " + ", ".join(f"{name}: {n}/{len(regions)} regions" for name, n in wins.items()))
    show("All regions: MAE by forecast day, mean over regions (%, negative: the first model is better)",
         pd.DataFrame({name: c.mean() for name, c in change.items()}).T, decimals=1)

    show(f"All regions: Chronos-2 quantile forecasts over the 7-day window (target coverage {INTERVAL}%)", utils.quantile_summary(all_q))
    for metric in (f"{INTERVAL}% coverage (%)", f"{INTERVAL}% width"):
        show(f"All regions: {metric.replace('width', 'width (pp)')} by forecast day, mean over regions",
             all_q.xs(metric, level="metric").groupby(level="model", sort=False).mean(), decimals=1)

    print()
    plots.save_figure(plots.plot_regions(summary, [m for m in models if m != "last day"]), OUT_DIR / "all_regions_mae.png")
    utils.save_table(all_scores.round(4), OUT_DIR / "scores_by_day.csv")
    utils.save_table(all_q.round(4), OUT_DIR / "quantile_scores_by_day.csv")

def main(argv=None):
    parser = utils.settings_parser("Chronos-2 with and without GFS weather covariates, against XGBoost with and without weather.",
                                   regions="every region with electricity and weather data")
    tracking.add_options(parser)
    settings = utils.parse_settings(parser, argv)
    regions = utils.find_regions(settings.regions, weather=True)
    plots.setup()
    if settings.save_forecasts:
        (OUT_DIR / "forecasts").mkdir(parents=True, exist_ok=True)
    pipeline = load_chronos(SIZES[CHRONOS])
    context_hours = CONTEXT_HOURS or pipeline.model_context_length
    print(f"{CHRONOS} ({SIZES[CHRONOS]}) on {pipeline.model.device}, context {context_hours} h, covariates: {', '.join(VARIABLES)}")
    tracker = tracking.Tracker(settings, OUT_DIR, regions, params=dict(chronos_model=SIZES[CHRONOS], context_hours=context_hours,
                                                                       covariates=VARIABLES))

    print(f"{len(regions)} regions: {', '.join(regions)}\n", flush=True)
    runs, t_start = {}, time.time()
    for k, region in enumerate(regions, 1):
        t0 = time.time()
        print(f"[{k}/{len(regions)}] {region}: loading %CFE and weather...", flush=True)
        cfe = utils.load_region(region, settings.start, settings.end)
        weather = utils.load_weather(region)
        if weather.missing_runs:
            print(f"    GFS run missing from the download, treated as missing: {', '.join(weather.missing_runs)}")
        val_start, test_start, test_end = utils.split_dates(cfe.index)
        starts, history, actual = utils.make_windows(cfe)
        val_starts, _, val_actual = utils.make_windows(cfe, val_start, test_start)

        # Checked before the slow Chronos step, so a missing file shows up straight away
        saved, _ = utils.load_saved_forecasts(WEATHER_SCRIPT, region, starts, actual)
        found = [m for m in (LAGS, XGB_WX) if m in saved]
        print(f"    saved XGBoost forecasts: {', '.join(found) if found else 'NONE'}"
              + ("" if XGB_WX in saved else f"  <-- run `python src/{WEATHER_SCRIPT}.py --save-forecasts` first"), flush=True)
        print(f"    {len(starts)} test and {len(val_starts)} validation forecasts", flush=True)

        forecasts = {name: f(history) for name, f in NAIVE.items()}
        quantiles = chronos_quantiles(pipeline, cfe, weather, starts, context_hours, "test")
        val_quantiles = chronos_quantiles(pipeline, cfe, weather, val_starts, context_hours, "validation")
        for name in list(quantiles):
            forecasts[name] = quantiles[name][..., QUANTILES.index(0.5)]
            quantiles[name + CALIBRATED] = utils.calibrate_quantiles(val_actual, val_quantiles[name], quantiles[name])
        forecasts |= {m: saved[m] for m in found}
        runs[region] = Run(starts, history, actual, forecasts, quantiles)
        uncovered = {period: np.isnan(utils.forecast_weather(weather, s)[..., 0]).mean() * 100
                     for period, s in (("test", starts), ("validation", val_starts))}
        elapsed = time.time() - t_start
        eta = elapsed / k * (len(regions) - k)
        print(f"    done: test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}, "
              + "".join(f"no weather for {u:.1f}% of {period} hours, " for period, u in uncovered.items() if u)
              + f"{time.time() - t0:.0f}s | total {elapsed / 60:.1f} min, ~{eta / 60:.1f} min left\n", flush=True)
        tracker.region(region, cfe, len(starts), validation_forecasts=len(val_starts), saved_baselines=", ".join(found),
                       missing_gfs_runs=len(weather.missing_runs), test_hours_without_weather_pct=round(float(uncovered["test"]), 2),
                       seconds=round(time.time() - t0))

    # Compare an XGBoost model only if every region has its saved forecasts
    xgb_models = [m for m in (LAGS, XGB_WX) if all(m in run.forecasts for run in runs.values())]
    without = [r for r, run in runs.items() if XGB_WX not in run.forecasts]
    if without:
        print(f"\nNo saved forecasts of XGBoost + weather for {', '.join(without)}, so Chronos-2 is compared with the naive "
              f"baselines only. Run `python src/{WEATHER_SCRIPT}.py --save-forecasts` first, with the same --regions, --start and --end.")
    models = list(NAIVE) + xgb_models + [CHRONOS, CHRONOS_WX]

    print("Saving forecasts and figures, then the report...", flush=True)
    # Error by hour of day (local time) in every region, as all_regions_error_by_hour_of_day.png of cfe_7day_weather.py,
    # for the two models with weather (Chronos-2 + weather alone if the XGBoost forecasts are missing)
    by_hour = {region: utils.error_by_hour_of_day(region, run.starts, run.actual, {m: run.forecasts[m] for m in models})
               for region, run in runs.items()}
    plots.save_figure(plots.plot_regions_by_hour_of_day(by_hour, [m for m in (XGB_WX, CHRONOS_WX) if m in models]),
                      OUT_DIR / "all_regions_error_by_hour_of_day.png")
    utils.save_table(pd.concat(by_hour, names=["region"]).round(4), OUT_DIR / "mae_by_hour_of_day.csv")
    for region, run in runs.items():
        if settings.save_forecasts:
            utils.forecast_table(run.starts, run.actual, {m: run.forecasts[m] for m in models},
                                 run.quantiles).to_csv(OUT_DIR / "forecasts" / f"{region}_forecasts.csv", index=False, float_format="%.3f")
        if region == SPECIAL_REGION:
            shown = {m: run.forecasts[m] for m in models if m not in ("last day", LAGS)}
            band = CHRONOS_WX + CALIBRATED
            plots.save_figure(plots.plot_example(region, run.starts, run.history, run.actual, shown, band=run.quantiles[band], band_name=band),
                              OUT_DIR / f"{region}_example_forecast.png")
            plots.save_figure(plots.plot_error_by_hour(region, run.actual, {m: run.forecasts[m] for m in models}, run.starts),
                              OUT_DIR / f"{region}_error_by_hour.png")

    report(runs, models)
    tracker.finish()

if __name__ == "__main__":
    main()
