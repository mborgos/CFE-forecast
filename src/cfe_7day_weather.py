"""7-day %CFE forecasts with XGBoost on lags plus GFS weather forecasts.

The XGBoost of cfe_7day_baseline.py (same target, the same two models, parameters, training windows,
early stopping and refit), given 11 more inputs built from the GFS forecasts that
`data_collection.py weather` writes. It is scored on the same test windows as the lag-only XGBoost
and the two naive baselines, all fitted again in the same run.
"""
import time
import warnings

import numpy as np
import pandas as pd


from typing import cast

import plots
import tracking
import utils
from cfe_7day_baseline import MAX_TREES, PATIENCE, XGB_PARAMS, FeatureFn, fit_xgb, make_features, xgb_forecast
from utils import HISTORY_HOURS, HORIZON_HOURS, NAIVE, SPECIAL_REGION, WEATHER_COLUMNS, Weather, show

OUT_DIR = utils.RESULTS_DIR / "cfe_7day_weather"
BY_REGION = "by_region"             # subfolder of OUT_DIR for the error charts of every region

LAGS, WEATHER = "XGBoost", "XGBoost + weather"
MODELS = list(NAIVE) + [LAGS, WEATHER]


# --- Weather features -------------------------------------------------------------------------
# The GFS runs come from utils.load_weather, which describes the files and repairs them.
# - Which run a forecast uses (CarbonCast's convention): a forecast starting on day D uses the 00 UTC
#   run of day D. That run is published about 4-5 hours after 00 UTC, so a forecast starting at
#   00 UTC is given it slightly before it could be had in real time. A test forecast (00 UTC start)
#   needs leads 0-167, exactly one run. A training forecast starting at hh UTC needs leads
#   hh..hh+167: its last hh hours are past the end of the run, and their weather features are
#   missing (NaN), which XGBoost handles natively.
# - Weather features (11), appended to the 46 lag features, one row per (forecast, hour ahead):
#     at the target hour (5)        forecast wind speed, temperature, dew point, solar radiation and
#                                   precipitation for the target time
#     against the last 7 days (5)   each of those minus its mean at the same hour of day over the 7 days
#                                   of history. For the history, each day's own run at leads 0-23, the
#                                   closest thing to observed weather in the files.
#     forecast lead (1)             hours from the run (00 UTC of the start day) to the target time

WEATHER_FEATURE_NAMES = list(WEATHER_COLUMNS) + [f"{v} against last 7 days" for v in WEATHER_COLUMNS] + ["forecast lead"]
N_LAG_FEATURES = 46

def weather_features(weather: Weather, starts: pd.DatetimeIndex) -> tuple[np.ndarray, list[str]]:
    """(forecast * hour ahead, 11) weather features, rows in the order of make_features."""
    n, hours_ahead = len(starts), np.arange(HORIZON_HOURS)
    lead = utils.forecast_leads(starts)                                         # (n, HORIZON_HOURS)
    at_target = utils.forecast_weather(weather, starts)                         # (n, HORIZON_HOURS, variable)
    past = utils.past_weather(weather, starts, HISTORY_HOURS)                   # (n, HISTORY_HOURS, variable)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                         # all 7 days missing -> NaN
        profile = np.nanmean(past.reshape(n, 7, 24, -1), axis=1)                # 7-day mean by hour of day
    against_week = at_target - profile[:, hours_ahead % 24]

    features = np.concatenate([at_target, against_week, lead[..., None].astype(np.float32)], axis=2)
    return features.reshape(n * HORIZON_HOURS, len(WEATHER_FEATURE_NAMES)).astype(np.float32), WEATHER_FEATURE_NAMES

def with_weather(weather: Weather) -> FeatureFn:
    """The feature builder for fit_xgb and xgb_forecast: the 46 lag features, then the weather."""
    def new_make_features (starts: pd.DatetimeIndex, history: np.ndarray):
        classic_fts, classic_ft_names = make_features(starts, history)
        weather_fts, weather_ft_names = weather_features(weather, starts)
        return np.hstack([classic_fts, weather_fts]), classic_ft_names + weather_ft_names
    return new_make_features

def weather_importance(models) -> pd.DataFrame:
    """Share of the total gain (%) of each weather feature and of the lag features together, per model."""
    table = {}
    for block, model in models.items():
        gain = model.get_booster().get_score(importance_type="total_gain")
        gain = np.array([gain.get(f"f{i}", 0.0) for i in range(N_LAG_FEATURES + len(WEATHER_FEATURE_NAMES))])
        share = gain / gain.sum() * 100
        table[block] = pd.Series(np.r_[share[:N_LAG_FEATURES].sum(), share[N_LAG_FEATURES:]],
                                 index=[f"{N_LAG_FEATURES} lag and calendar features"] + WEATHER_FEATURE_NAMES)
    return pd.DataFrame(table)


# --- Run ----------------------------------------------------------------------------------------

def parse_settings(argv=None):
    p = utils.settings_parser("XGBoost on %CFE lags against XGBoost on lags plus GFS weather forecasts.",
                              regions="every region with electricity and weather data")
    tracking.add_options(p)
    return utils.parse_settings(p, argv)

def report(scores: dict[str, pd.DataFrame], mean_cfe: dict[str, float], by_hour: dict[str, pd.DataFrame]):
    all_scores = pd.concat(scores, names=["region"])
    all_mae = all_scores.xs("MAE", level="metric")
    assert type(all_mae) is pd.DataFrame
    best_naive = utils.best_naive(all_mae)
    lags, weather = all_mae.xs(LAGS, level="model"), all_mae.xs(WEATHER, level="model")
    assert type(lags) is pd.DataFrame
    assert type(weather) is pd.DataFrame
    change = (weather / lags - 1) * 100

    if SPECIAL_REGION in scores:
        by_metric = pd.MultiIndex.from_product([["MAE", "RMSE", "bias"], MODELS], names=["metric", "model"])
        show(f"{SPECIAL_REGION}: scores by forecast day (pp)", cast(pd.DataFrame, all_scores.loc[SPECIAL_REGION].swaplevel().reindex(by_metric)))
        show(f"{SPECIAL_REGION}: weather against lags only",
             pd.DataFrame({"best naive, MAE (pp)": best_naive.loc[SPECIAL_REGION], f"{LAGS}, MAE (pp)": lags.loc[SPECIAL_REGION],
                           f"{WEATHER}, MAE (pp)": weather.loc[SPECIAL_REGION], "weather against lags (%)": change.loc[SPECIAL_REGION]}).T)

    summary = utils.summary_table(all_mae, MODELS, [LAGS, WEATHER], mean_cfe)
    summary["weather against lags (%)"] = change["all"]
    show("All regions: MAE over the 7-day window (pp)", summary)
    by_day = change.copy()
    by_day.loc["mean over regions"] = change.mean()
    show(f"All regions: {WEATHER} against {LAGS} by forecast day (%)", by_day, decimals=1)
    show("All regions: MAE by forecast day (pp)", all_mae)

    print()
    plots.save_figure(plots.plot_regions(summary, ["7-day mean", LAGS, WEATHER]), OUT_DIR / "all_regions_mae.png")
    plots.save_figure(plots.plot_regions_by_hour_of_day(by_hour, ["7-day mean", LAGS, WEATHER]), OUT_DIR / "all_regions_error_by_hour_of_day.png")
    utils.save_table(all_scores.round(4), OUT_DIR / "scores_by_day.csv")
    utils.save_table(pd.concat(by_hour, names=["region"]).round(4), OUT_DIR / "mae_by_hour_of_day.csv")



def main(argv=None):
    settings = parse_settings(argv)
    regions = utils.find_regions(settings.regions, weather=True)
    tracker = tracking.Tracker(settings, OUT_DIR, regions, params=dict(xgb=XGB_PARAMS, max_trees=MAX_TREES, patience=PATIENCE,
                                                                       weather_features=WEATHER_FEATURE_NAMES))
    plots.setup()
    if settings.save_forecasts:
        (OUT_DIR / "forecasts").mkdir(parents=True, exist_ok=True)

    scores, mean_cfe, by_hour = {}, {}, {}
    for region in regions:
        print (f'doing region {region}')
        t0 = time.time()
        print ('loading data')
        cfe = utils.load_region(region, settings.start, settings.end)
        weather = utils.load_weather(region)
        if weather.missing_runs:
            print(f"{region}: GFS run missing from the download, treated as missing: {', '.join(weather.missing_runs)}")
        features = with_weather(weather)
        print ('splitting dates')
        _, test_start, test_end = utils.split_dates(cast(pd.DatetimeIndex, cfe.index))
        print ('making windows')
        starts, history, actual = utils.make_windows(cfe)
        uncovered = np.isnan(weather_features(weather, starts)[0][:, 0]).mean() * 100

        forecasts = {name: f(history) for name, f in NAIVE.items()}
        print ('fitting normal models')
        lag_models, _ = fit_xgb(cfe)
        forecasts[LAGS] = xgb_forecast(lag_models, starts, history)
        print ('fitting weather models')
        weather_models, _ = fit_xgb(cfe, features)
        forecasts[WEATHER] = xgb_forecast(weather_models, starts, history, features)

        print ('scoring')
        scores[region] = pd.concat({name: utils.score(actual, f) for name, f in forecasts.items()}, names=["model", "metric"])
        mean_cfe[region] = actual.mean()
        by_hour[region] = utils.error_by_hour_of_day(region, starts, actual, forecasts)
        if settings.save_forecasts:
            utils.forecast_table(starts, actual, forecasts).to_csv(OUT_DIR / "forecasts" / f"{region}_forecasts.csv", index=False, float_format="%.3f")
        trees = ", ".join(f"{name} {[m.n_estimators for m in ms.values()]}" for name, ms in ((LAGS, lag_models), (WEATHER, weather_models)))
        print(f"{region}: test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}, {len(starts)} forecasts, "
              + (f"no weather for {uncovered:.1f}% of test hours, " if uncovered else "") + f"trees {trees}, {time.time() - t0:.0f}s")
        tracker.region(region, cfe, len(starts), trees=trees, missing_gfs_runs=len(weather.missing_runs),
                       test_hours_without_weather_pct=round(float(uncovered), 2), seconds=round(time.time() - t0))
        plots.save_figure(plots.plot_error_by_hour(region, actual, forecasts, starts), OUT_DIR / BY_REGION / f"{region}_error_by_hour.png")
        plots.save_figure(plots.plot_error_by_hour_of_day(region, by_hour[region], len(starts)), OUT_DIR / BY_REGION / f"{region}_error_by_hour_of_day.png")
        if region == SPECIAL_REGION:
            plots.save_figure(plots.plot_example(region, starts, history, actual, forecasts), OUT_DIR / f"{region}_example_forecast.png")
            importance = weather_importance(weather_models)
            show(f"{region}: {WEATHER}, share of the total gain (%)", importance, decimals=1)
            utils.save_table(importance.round(2), OUT_DIR / f"{region}_weather_importance.csv")

    report(scores, mean_cfe, by_hour)
    tracker.finish()

if __name__ == "__main__":
    main()
