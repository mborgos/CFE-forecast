"""7-day %CFE forecasts with XGBoost and LightGBM on lags of the series, and with XGBoost on lags plus GFS weather.

    python src/main.py baseline     XGBoost, LightGBM and LightGBM quantile, on lags only
    python src/main.py weather      XGBoost without and with the weather

XGBoost + weather is the lag-only XGBoost with 11 more inputs built from the GFS forecasts that `data_collection.py weather` writes.

The hyperparameters are in configs/xgboost.json and configs/lightgbm.json, the settings shared by every baseline
(forecast horizon, test and validation months, quantiles) at the top of utils.py.
"""
from collections.abc import Callable
from typing import Any, cast
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
import utils
from utils import (HISTORY_DAYS, HORIZON_DAYS, HORIZON_HOURS, LGB, LGB_Q, QUANTILES, WEATHER_COLUMNS, XGB, XGB_WX, Prediction,
                   RegionInputs, Weather)

XGB_CONFIG, LGB_CONFIG = utils.load_config("xgboost"), utils.load_config("lightgbm")
XGB_PARAMS: dict[str, Any] = XGB_CONFIG["params"]
LGB_PARAMS: dict[str, Any] = LGB_CONFIG["params"]
LEARNED = [XGB, LGB, LGB_Q]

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
    """features: the feature builder; with_weather makes one that adds weather columns."""
    val_start, test_start, _ = utils.split_dates(cast(pd.DatetimeIndex, cfe.index))
    starts, history, actual = utils.make_windows(cfe, cfe.index[0], test_start, start_hour=None)
    (X, feature_names), y = features(starts, history), (actual - utils.mean_7d(history)).ravel()
    train = np.repeat(starts + pd.Timedelta(hours=HORIZON_HOURS) <= val_start, HORIZON_HOURS)
    val = np.repeat(starts >= val_start, HORIZON_HOURS)
    models = {}
    for block in BLOCKS:
        rows = block_rows(block, len(starts))
        stopper = xgb.XGBRegressor(n_estimators=XGB_CONFIG["max_trees"], early_stopping_rounds=XGB_CONFIG["patience"], eval_metric="mae", **XGB_PARAMS)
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
    stopper = lgb.LGBMRegressor(n_estimators=LGB_CONFIG["max_trees"], **loss, **LGB_PARAMS)
    stopper.fit(X[train], y[train], eval_X=(X[val],), eval_y=(y[val],), eval_metric=metric,
                callbacks=[lgb.early_stopping(LGB_CONFIG["patience"], verbose=False)])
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


# --- Weather features for XGBoost -------------------------------------------------------------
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
    at_target = utils.forecast_weather(weather, starts)                         # (n, HORIZON_HOURS, variable)
    against_week = utils.weather_anomalies(weather, starts)                     # (n, HORIZON_HOURS, variable)
    lead = utils.forecast_leads(starts)                                         # (n, HORIZON_HOURS)
    features = np.concatenate([at_target, against_week, lead[..., None].astype(np.float32)], axis=2)
    return features.reshape(len(starts) * HORIZON_HOURS, len(WEATHER_FEATURE_NAMES)).astype(np.float32), WEATHER_FEATURE_NAMES

def with_weather(weather: Weather) -> FeatureFn:
    """The feature builder for fit_xgb and xgb_forecast: the 46 lag features, then the weather."""
    def new_make_features(starts: pd.DatetimeIndex, history: np.ndarray):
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


# --- Forecasts of one region ------------------------------------------------------------------
def predict(inputs: RegionInputs, models: list[str] = LEARNED) -> Prediction:
    """Fit the chosen models on the region and forecast its test windows."""
    cfe, starts, history = inputs.cfe, inputs.starts, inputs.history
    forecasts, quantiles, trees = {}, {}, []
    if XGB in models:
        xgb_models, _ = fit_xgb(cfe)
        forecasts[XGB] = xgb_forecast(xgb_models, starts, history)
        trees.append(f"{XGB} {[m.n_estimators for m in xgb_models.values()]}")
    if LGB in models:
        lgb_model, _ = fit_lgb(cfe)
        forecasts[LGB] = lgb_forecast(lgb_model, starts, history)
        trees.append(f"{LGB} {lgb_model.n_estimators}")
    if LGB_Q in models:
        lgb_models, _ = fit_lgb_quantiles(cfe)
        quantiles[LGB_Q] = lgb_quantile_forecast(lgb_models, starts, history)
        forecasts[LGB_Q] = quantiles[LGB_Q][..., QUANTILES.index(0.5)]
        trees.append(f"{LGB_Q} {[m.n_estimators for m in lgb_models.values()]}")
    return Prediction(forecasts, quantiles, note=f"trees {', '.join(trees)}")

def predict_weather(inputs: RegionInputs) -> Prediction:
    """Fit XGBoost without and with the weather on the region and forecast its test windows. The details are the
    weather model's feature importance."""
    assert inputs.weather is not None
    cfe, starts, history = inputs.cfe, inputs.starts, inputs.history
    features = with_weather(inputs.weather)
    lag_models, _ = fit_xgb(cfe)
    weather_models, _ = fit_xgb(cfe, features)
    forecasts = {XGB: xgb_forecast(lag_models, starts, history),
                 XGB_WX: xgb_forecast(weather_models, starts, history, features)}
    trees = ", ".join(f"{name} {[m.n_estimators for m in models.values()]}"
                      for name, models in ((XGB, lag_models), (XGB_WX, weather_models)))
    return Prediction(forecasts, note=f"trees {trees}", details=weather_importance(weather_models))
