import time

from collections.abc import Callable
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from dataclasses import dataclass

from typing import Any, cast

import plots
import tracking
import utils
from utils import DAY_LABELS, HORIZON_DAYS, HISTORY_DAYS, HORIZON_HOURS, NAIVE, QUANTILES, SPECIAL_REGION, show

# The settings shared by every script (forecast horizon, test and validation months, quantiles,
# SPECIAL_REGION) are at the top of utils.py.

XGB_PARAMS: dict[str, Any] = dict(learning_rate=0.05, max_depth=6, min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
                  tree_method="hist", random_state=0, n_jobs=-1)
LGB_PARAMS: dict[str, Any] = dict(learning_rate=0.05, num_leaves=63, max_depth=6, min_child_samples=20, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, random_state=0, n_jobs=-1, verbose=-1)      # matched to XGB_PARAMS
MAX_TREES, PATIENCE = 3000, 50      # early stopping

OUT_DIR = utils.RESULTS_DIR / "cfe_7day_baseline"

LEARNED = ["XGBoost", "LightGBM", "LightGBM quantile"]          # the models compared with the best naive baseline
CLI_NAMES = {m.lower().replace(" ", "-"): m for m in LEARNED}   # --models names: xgboost, lightgbm, lightgbm-quantile


# --- XGBoost on lags --------------------------------------------------------------------------
# - What it predicts: the correction to the 7-day mean, y(t) - 7-day mean. The forecast is the 7-day
#   mean plus that correction, clipped to 0-100, so with nothing to learn the model falls back to
#   the baseline.
# - Two models: one for day 1 (hours 1-24) and one for days 2-7, each with the hours ahead as a feature.
# - Training: on forecasts starting at every hour of the day, not only START_HOUR. The number of
#   trees is chosen by early stopping: train on windows whose targets end before the validation
#   period, stop when the error on the windows of the validation period stops improving. The model
#   is then refitted on everything before the test period with that number of trees.
# - Features (46):
#     last day against the weekly profile (24)   each of the last 24 hours minus the 7-day mean of that hour
#     level and spread (9)                       mean of each of the last 7 days; standard deviation of the
#                                                last 24 hours and of the last 7 days
#     target hour (8)                            %CFE at the same hour on each of the last 7 days, and their
#                                                mean (the 7-day-mean forecast)
#     calendar (5)                               hours ahead; hour of day, day of week and day of year
#                                                (sin, cos) of the target
#

BLOCKS = {"day 1": (1, 24), f"days 2-{HORIZON_DAYS}": (25, HORIZON_HOURS)}      # hours ahead covered by each model

def make_features(starts: pd.DatetimeIndex, history: np.ndarray) -> tuple[np.ndarray, list[str]]:
    # One row per (forecast, hour ahead), forecasts in order, hours 1..HORIZON_HOURS within each forecast.
    n = len(starts)
    days = history.reshape(n, 7, 24)                                # [forecast, day (oldest first), hour]
    profile = days.mean(axis=1)                                     # 7-day mean by hour
    per_forecast = np.hstack([
        history[:, -24:] - profile,                                 # last day against the weekly profile
        days.mean(axis=2),                                          # mean of each of the last 7 days
        history[:, -24:].std(axis=1, keepdims=True),
        history.std(axis=1, keepdims=True)])
    per_forecast_feature_names = [f'hour_lag_{i}_normalised' for i in range(24,0,-1)] +\
                                 [f'day_mean_lag_{i}_normalised' for i in range(HISTORY_DAYS,0,-1)] +\
                                 ['last_day_std', 'whole_history_std']
    same_hour = days[:, ::-1][:, :, np.arange(HORIZON_HOURS) % 24].transpose(0, 2, 1)     # (n, HORIZON_HOURS, 7): 1, 2, ... 7 days before day 1
    target = pd.DatetimeIndex((starts.values[:, None] + np.arange(HORIZON_HOURS).astype("timedelta64[h]")).ravel())
    angle = 2 * np.pi * target.day_of_year / 365.25
    per_hour = np.column_stack([
        np.tile(np.arange(1, HORIZON_HOURS + 1), n),
        same_hour.reshape(n * HORIZON_HOURS, 7),
        utils.mean_7d(history).ravel(),
        target.hour, target.day_of_week,
        np.sin(angle),
        np.cos(angle)])
    per_hour_feature_names = ['how_far_in_future'] + [f'hour_24h_lag_{i}' for i in range(HISTORY_DAYS)] +\
                            ['last_week_mean', 'hour of day', 'day_of_week', 'sin(time)', 'cos(time)']
    return np.hstack([np.repeat(per_forecast, HORIZON_HOURS, axis=0), per_hour]).astype(np.float32), per_forecast_feature_names + per_hour_feature_names

def block_rows(block: str, n_forecasts: int) -> np.ndarray:
    lo, hi = BLOCKS[block]
    hours_ahead = np.arange(1, HORIZON_HOURS + 1)
    return np.tile((hours_ahead >= lo) & (hours_ahead <= hi), n_forecasts)

FeatureFn = Callable[[pd.DatetimeIndex, np.ndarray], tuple[np.ndarray, list[str]]]     # (starts, history) -> one row per (forecast, hour ahead)


def fit_xgb(cfe: pd.Series, features: FeatureFn = make_features) -> tuple[dict[str, xgb.XGBRegressor], list[str]]:
    """features: the feature builder; cfe_7day_weather.py passes one that adds weather columns."""
    val_start, test_start, _ = utils.split_dates(cast(pd.DatetimeIndex, cfe.index))
    starts, history, actual = utils.make_windows(cfe, cfe.index[0], test_start, start_hour=None)
    (X, feature_names), y = features(starts, history), (actual - utils.mean_7d(history)).ravel()
    train = np.repeat(starts + pd.Timedelta(hours=HORIZON_HOURS) <= val_start, HORIZON_HOURS)
    val = np.repeat(starts >= val_start, HORIZON_HOURS)
    models = {}
    for block in BLOCKS:
        rows = block_rows(block, len(starts))
        stopper = xgb.XGBRegressor(n_estimators=MAX_TREES, early_stopping_rounds=PATIENCE, eval_metric="mae", **XGB_PARAMS)
        stopper.fit(X[rows & train], y[rows & train], eval_set=[(X[rows & val], y[rows & val])], verbose=False)
        models[block] = xgb.XGBRegressor(n_estimators=stopper.best_iteration + 1, **XGB_PARAMS).fit(X[rows], y[rows])
    return models, feature_names

def xgb_forecast(models: dict[str, xgb.XGBRegressor], starts: pd.DatetimeIndex, history: np.ndarray,
                 features: FeatureFn = make_features) -> np.ndarray:
    X, _ = features(starts, history)
    correction = np.zeros(len(X))
    for block, model in models.items():
        rows = block_rows(block, len(starts))
        correction[rows] = model.predict(X[rows])
    return np.clip(utils.mean_7d(history) + correction.reshape(len(starts), HORIZON_HOURS), 0, 100)


# --- LightGBM on lags -------------------------------------------------------------------------
# Predicts %CFE directly, with one model for all hours ahead (hours ahead is one of its features).
# Same features and training scheme as XGBoost: early stopping on the validation period, then a
# refit on everything before the test period. Forecasts are clipped to 0-100.
# - LightGBM: squared error, early stopping on validation MAE.
# - LightGBM quantile: one model per quantile in QUANTILES, trained with the pinball loss and
#   early-stopped on it. Its point forecast is the median.

def fit_lgb(cfe: pd.Series, alpha: float | None = None) -> tuple[lgb.LGBMRegressor, list[str]]:
    """One model for all hours ahead. alpha=None: squared error; otherwise the alpha quantile."""
    val_start, test_start, _ = utils.split_dates(cast(pd.DatetimeIndex, cfe.index))
    starts, history, actual = utils.make_windows(cfe, cfe.index[0], test_start, start_hour=None)
    (X, feature_names), y = make_features(starts, history), actual.ravel()
    train = np.repeat(starts + pd.Timedelta(hours=HORIZON_HOURS) <= val_start, HORIZON_HOURS)
    val = np.repeat(starts >= val_start, HORIZON_HOURS)
    loss: dict[str, Any] = dict(objective="regression") if alpha is None else dict(objective="quantile", alpha=alpha)
    metric = "l1" if alpha is None else "quantile"
    stopper = lgb.LGBMRegressor(n_estimators=MAX_TREES, **loss, **LGB_PARAMS)
    stopper.fit(X[train], y[train], eval_X=(X[val],), eval_y=(y[val],), eval_metric=metric, callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    return lgb.LGBMRegressor(n_estimators=max(stopper.best_iteration_, 1), **loss, **LGB_PARAMS).fit(X, y), feature_names

def lgb_forecast(model: lgb.LGBMRegressor, starts: pd.DatetimeIndex, history: np.ndarray) -> np.ndarray:
    prediction = cast(np.ndarray, model.predict(make_features(starts, history)[0]))
    return np.clip(prediction.reshape(len(starts), HORIZON_HOURS), 0, 100)

def fit_lgb_quantiles(cfe: pd.Series) -> tuple[dict[float, lgb.LGBMRegressor], list[str]]:
    models_with_feature_names = {q: fit_lgb(cfe, alpha=q) for q in QUANTILES}
    models = {q: models_with_feature_names[q][0] for q in models_with_feature_names}
    feature_names = next(iter(models_with_feature_names.values()))[1]
    return models, feature_names

def lgb_quantile_forecast(models_by_q: dict[float, lgb.LGBMRegressor], starts: pd.DatetimeIndex, history: np.ndarray) -> np.ndarray:
    """(forecast, hour ahead, quantile) array. Sorting each row keeps the quantiles from crossing."""
    return np.sort(np.stack([lgb_forecast(m, starts, history) for m in models_by_q.values()], axis=-1), axis=-1)


# --- Run: all regions, with tables and figures for SPECIAL_REGION -------------------------------------

def parse_settings(argv=None):
    """Command-line settings: which regions to score, which period of their data to use, and which learned models to run."""
    p = utils.settings_parser("Naive, XGBoost and LightGBM baselines for forecasting hourly %CFE.")
    p.add_argument("--models", nargs="+", choices=list(CLI_NAMES), metavar="MODEL", help=f"learned models to run, from: {', '.join(CLI_NAMES)} (default: all).")
    tracking.add_options(p)
    s = utils.parse_settings(p, argv)
    s.models = [m for m in LEARNED if s.models is None or m in {CLI_NAMES[c] for c in s.models}]
    return s

def run_models(cfe: pd.Series, starts: pd.DatetimeIndex, history: np.ndarray,
               learned: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray | None, list[str]]:
    forecasts = {name: f(history) for name, f in NAIVE.items()}
    quantiles, trees = None, []
    if "XGBoost" in learned:
        print ('running XGBoost model')
        models, _ = fit_xgb(cfe)
        forecasts["XGBoost"] = xgb_forecast(models, starts, history)
        trees.append(f"XGBoost {[m.n_estimators for m in models.values()]}")
    if "LightGBM" in learned:
        print ('running LightGBM model')
        model, _ = fit_lgb(cfe)
        forecasts["LightGBM"] = lgb_forecast(model, starts, history)
        trees.append(f"LightGBM {model.n_estimators}")
    if "LightGBM quantile" in learned:
        print ('running LightGBM quantile model')
        models, _ = fit_lgb_quantiles(cfe)
        quantiles = lgb_quantile_forecast(models, starts, history)
        forecasts["LightGBM quantile"] = quantiles[..., QUANTILES.index(0.5)]
        trees.append(f"LightGBM quantile {[m.n_estimators for m in models.values()]}")
    return forecasts, quantiles, trees

def report(scores: dict[str, pd.DataFrame], q_scores: dict[str, pd.DataFrame], mean_cfe: dict[str, float], learned: list[str]):
    models = list(NAIVE) + learned
    all_scores = pd.concat(scores, names=["region"])
    all_mae = all_scores.xs("MAE", level="metric")
    assert type(all_mae) is pd.DataFrame
    best_naive = utils.best_naive(all_mae)
    all_q = pd.concat(q_scores, names=["region", "metric"]) if q_scores else None

    # Special region
    if SPECIAL_REGION in scores:
        by_metric = pd.MultiIndex.from_product([["MAE", "RMSE", "bias"], models], names=["metric", "model"])
        show(f"{SPECIAL_REGION}: scores by forecast day (pp)", cast(pd.DataFrame, all_scores.loc[SPECIAL_REGION].swaplevel().reindex(by_metric)))
        against = {"best naive, MAE (pp)": best_naive.loc[SPECIAL_REGION]}
        for name in learned:
            mae = cast(pd.DataFrame, all_mae.loc[(SPECIAL_REGION, name)])
            against[f"{name}, MAE (pp)"] = mae
            against[f"{name} against best naive (%)"] = (mae / best_naive.loc[SPECIAL_REGION] - 1) * 100
        show(f"{SPECIAL_REGION}: learned models against the best naive baseline", pd.DataFrame(against).T)
        if all_q is not None:
            show(f"{SPECIAL_REGION}: LightGBM quantile, pinball loss (pp) and interval", cast(pd.DataFrame, all_q.loc[SPECIAL_REGION]))

    # All regions
    summary = utils.summary_table(all_mae, models, learned, mean_cfe)
    show("All regions: MAE over the 7-day window (pp)", summary)
    for name in learned:
        show(f"All regions: {name} against best naive by forecast day (%)",
             (all_mae.xs(name, level="model") / best_naive - 1) * 100, decimals=1)
    show("All regions: MAE by forecast day (pp)", all_mae)
    if all_q is not None:
        show("All regions: LightGBM quantile over the 7-day window", all_q["all"].unstack("metric"))

    print()
    plots.save_figure(plots.plot_regions(summary, models), OUT_DIR / "all_regions_mae.png")
    utils.save_table(all_scores.round(4), OUT_DIR / "scores_by_day.csv")
    if all_q is not None:
        utils.save_table(all_q.round(4), OUT_DIR / "quantile_scores_by_day.csv")

def main(argv=None):
    settings = parse_settings(argv)
    print (f'{settings=}')
    regions = utils.find_regions(settings.regions)
    tracker = tracking.Tracker(settings, OUT_DIR, regions,
                               params=dict(xgb=XGB_PARAMS, lgb=LGB_PARAMS, max_trees=MAX_TREES, patience=PATIENCE))
    plots.setup()
    if settings.save_forecasts:
        (OUT_DIR / "forecasts").mkdir(parents=True, exist_ok=True)

    scores, q_scores, mean_cfe = {}, {}, {}
    for region in regions:
        print (f'doing region {region}')
        t0 = time.time()
        cfe = utils.load_region(region, settings.start, settings.end)
        print ('splitting dates')
        _, test_start, test_end = utils.split_dates(cast(pd.DatetimeIndex, cfe.index))
        print ('making windows')
        starts, history, actual = utils.make_windows(cfe)
        print (f'running models {settings.models}')
        forecasts, quantiles, trees = run_models(cfe, starts, history, settings.models)
        scores[region] = pd.concat({name: utils.score(actual, forecast) for name, forecast in forecasts.items()}, names=["model", "metric"])
        if quantiles is not None:
            q_scores[region] = utils.score_quantiles(actual, quantiles)
        mean_cfe[region] = actual.mean()
        if settings.save_forecasts:
            saved_quantiles = {"LightGBM quantile": quantiles} if quantiles is not None else None
            utils.forecast_table(starts, actual, forecasts, saved_quantiles).to_csv(OUT_DIR / "forecasts" / f"{region}_forecasts.csv", index=False, float_format="%.3f")
        print(f"{region}: test {test_start:%Y-%m-%d} to {test_end - pd.Timedelta(days=1):%Y-%m-%d}, {len(starts)} forecasts, "
              + (f"trees {', '.join(trees)}, " if trees else "") + f"{time.time() - t0:.0f}s")
        tracker.region(region, cfe, len(starts), trees=", ".join(trees), seconds=round(time.time() - t0))
        if region == SPECIAL_REGION:
            plots.save_figure(plots.plot_example(region, starts, history, actual, forecasts, band=quantiles), OUT_DIR / f"{region}_example_forecast.png")
            plots.save_figure(plots.plot_error_by_hour(region, actual, forecasts, starts), OUT_DIR / f"{region}_error_by_hour.png")

    report(scores, q_scores, mean_cfe, settings.models)
    tracker.finish()

if __name__ == "__main__":
    main()
