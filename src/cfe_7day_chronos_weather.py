"""7-day %CFE forecasts with Chronos-2 given the GFS weather forecasts as covariates.

The Chronos-2 of cfe_7day_chronos.py (zero-shot: the same model, context and test windows), given the five
GFS variables that cfe_7day_weather.py uses as covariates: their values over the context, and their
forecast for the 168 hours ahead. It is scored against Chronos-2 without weather, run again here, the two
naive baselines, and the test forecasts that `cfe_7day_weather.py --save-forecasts` saves: XGBoost and
XGBoost + weather. The intervals of both Chronos-2 models are also given calibrated on the validation period.

Like cfe_7day_chronos.py, it does not import LightGBM or XGBoost, nor cfe_7day_weather.py, which does.
"""
import time

import numpy as np
import pandas as pd

import plots
import utils
from cfe_7day_chronos import CHRONOS, SIZES, CONTEXT_HOURS, Run, chronos_forecast, contexts, load_chronos, scores
from utils import HORIZON_HOURS, INTERVAL, NAIVE, QUANTILES, SPECIAL_REGION, WEATHER_COLUMNS, Weather, show

OUT_DIR = utils.RESULTS_DIR / "cfe_7day_chronos_weather"
WEATHER_SCRIPT = "cfe_7day_weather"     # the script whose saved test forecasts are compared (run it with --save-forecasts first)

CHRONOS_WX = "Chronos-2 + weather"
LAGS, XGB_WX = "XGBoost", "XGBoost + weather"               # the models of cfe_7day_weather.py, as it names them
CALIBRATED = " (calibrated)"                                # added to a model's name for its calibrated intervals
VARIABLES = list(WEATHER_COLUMNS)                           # wind speed, temperature, dew point, solar radiation, precipitation
# Each Chronos model compared with another, MAE in % (negative: the first is better). "best naive": the better naive model of each day.
COMPARISONS = [(CHRONOS_WX, CHRONOS), (XGB_WX, LAGS), (CHRONOS_WX, XGB_WX), (CHRONOS, LAGS), (CHRONOS_WX, "best naive")]


# --- Weather as Chronos-2 covariates ------------------------------------------------------------
# - The weather is that of cfe_7day_weather.py: the five GFS variables, averaged over the region's bounding
#   box, with the same two repairs (utils.load_weather) and the same run for each forecast (the 00 UTC run of
#   the start day, published about 4-5 hours later, so slightly optimistic for a forecast issued at 00 UTC).
# - Chronos-2 is given, for each forecast:
#     past covariates     each variable over the hours of the context, from each day's own run at leads
#                         0-23 (the closest thing to observed weather in the files)
#     future covariates   each variable for the 168 hours ahead, from the run of the start day
#   Missing values are NaN, which Chronos-2 treats as missing. It is not told how %CFE depends on the
#   weather: it infers that from the context, where it sees both.

def weather_inputs(weather: Weather, starts: pd.DatetimeIndex, context: list[np.ndarray]) -> list[dict]:
    """One Chronos-2 input per forecast: its %CFE context as target, the weather over the same hours as past
    covariates and the forecast for the hours ahead as future covariates."""
    hours = max(len(target) for target in context)
    past = utils.past_weather(weather, starts, hours)              # (forecast, hour, variable)
    future = utils.forecast_weather(weather, starts)               # (forecast, hour ahead, variable)
    return [{"target": target,
             "past_covariates": {v: past[i, hours - len(target):, j] for j, v in enumerate(VARIABLES)},
             "future_covariates": {v: future[i, :, j] for j, v in enumerate(VARIABLES)}}
            for i, target in enumerate(context)]

def chronos_quantiles(pipeline, cfe: pd.Series, weather: Weather, starts: pd.DatetimeIndex, context_hours: int) -> dict[str, np.ndarray]:
    """Chronos-2 without and with the weather, for forecasts starting at starts: {model: (forecast, hour ahead, quantile)}.
    The batches hold fewer forecasts with the weather (each covariate counts as a series): as fast on an M4 as
    larger batches, and with far less memory (8192 h x 6 series per forecast)."""
    context = contexts(cfe, starts, context_hours)
    return {CHRONOS: chronos_forecast(pipeline, context),
            CHRONOS_WX: chronos_forecast(pipeline, weather_inputs(weather, starts, context))}


# --- Calibrated intervals -----------------------------------------------------------------------
# - Why: the past covariates are near-observed weather (leads 0-23), the future ones forecasts up to 167 h
#   ahead. Chronos-2 learns from the context how %CFE follows near-perfect weather, and trusts the forecasts
#   for days 5-7 as much, so with the weather its intervals become too narrow as the lead grows.
# - How: each Chronos model also forecasts every day of the validation period (the VAL_MONTHS before the
#   test period, forecasts starting at START_HOUR, every target before the test period), and
#   utils.calibrate_quantiles shifts its 0.1 and 0.9 quantiles, separately for each forecast day, so that 10%
#   and 90% of the validation actuals are below them. The median, the point forecast, is not changed.
# - It assumes the errors of the validation months carry over to the test months, another season. Part of
#   the validation period is before Chronos-2's release: if those months were in its training data, its
#   validation errors are too small, and so are the calibrated intervals.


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
    settings = utils.parse_settings(utils.settings_parser(
        "Chronos-2 with and without GFS weather covariates, against XGBoost with and without weather.",
        regions="every region with electricity and weather data"), argv)
    regions = utils.find_regions(settings.regions, weather=True)
    plots.setup()
    if settings.save_forecasts:
        (OUT_DIR / "forecasts").mkdir(parents=True, exist_ok=True)
    pipeline = load_chronos(SIZES[CHRONOS])
    context_hours = CONTEXT_HOURS or pipeline.model_context_length
    print(f"{CHRONOS} ({SIZES[CHRONOS]}) on {pipeline.model.device}, context {context_hours} h, covariates: {', '.join(VARIABLES)}")

    runs = {}
    for region in regions:
        t0 = time.time()
        cfe = utils.load_region(region, settings.start, settings.end)
        weather = utils.load_weather(region)
        if weather.missing_runs:
            print(f"{region}: GFS run missing from the download, treated as missing: {', '.join(weather.missing_runs)}")
        val_start, test_start, test_end = utils.split_dates(cfe)
        starts, history, actual = utils.make_windows(cfe)
        val_starts, _, val_actual = utils.make_windows(cfe, val_start, test_start)
        forecasts = {name: f(history) for name, f in NAIVE.items()}
        quantiles = chronos_quantiles(pipeline, cfe, weather, starts, context_hours)
        val_quantiles = chronos_quantiles(pipeline, cfe, weather, val_starts, context_hours)
        for name in list(quantiles):
            forecasts[name] = quantiles[name][..., QUANTILES.index(0.5)]
            quantiles[name + CALIBRATED] = utils.calibrate_quantiles(val_actual, val_quantiles[name], quantiles[name])
        saved, _ = utils.load_saved_forecasts(WEATHER_SCRIPT, region, starts, actual)
        forecasts |= {m: saved[m] for m in (LAGS, XGB_WX) if m in saved}
        runs[region] = Run(starts, history, actual, forecasts, quantiles)
        uncovered = {period: np.isnan(utils.forecast_weather(weather, s)[..., 0]).mean() * 100
                     for period, s in (("test", starts), ("validation", val_starts))}
        print(f"{region}: test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}, {len(starts)} forecasts, "
              f"{len(val_starts)} validation forecasts, "
              + "".join(f"no weather for {u:.1f}% of {period} hours, " for period, u in uncovered.items() if u)
              + ("XGBoost forecasts loaded, " if saved else "no saved XGBoost forecasts, ") + f"{time.time() - t0:.0f}s")

    # XGBoost is compared only where every region has its forecasts
    xgb_models = [m for m in (LAGS, XGB_WX) if all(m in run.forecasts for run in runs.values())]
    without = [r for r, run in runs.items() if XGB_WX not in run.forecasts]
    if without:
        print(f"\nNo saved forecasts of XGBoost + weather for {', '.join(without)}, so Chronos-2 is compared with the naive "
              f"baselines only. Run `python src/{WEATHER_SCRIPT}.py --save-forecasts` first, with the same --regions, --start and --end.")
    models = list(NAIVE) + xgb_models + [CHRONOS, CHRONOS_WX]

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

if __name__ == "__main__":
    main()
