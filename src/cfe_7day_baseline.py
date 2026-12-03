from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import utils
from utils import HORIZON_DAYS, HORIZON_HOURS, NAIVE, QUANTILES

LEARNED = ["XGBoost", "LightGBM", "LightGBM quantile"]          # the models compared with the best naive baseline

@dataclass(frozen=True)
class Config:
    """configs/baseline.json. cfe_7day_weather.py uses the same XGBoost settings."""
    xgboost: dict[str, Any]         # XGBRegressor parameters
    lightgbm: dict[str, Any]        # LGBMRegressor parameters, matched to XGBoost's
    max_trees: int                  # early stopping: at most this many trees,
    patience: int                   # stopping when validation has not improved for this many

    @classmethod
    def load(cls, path=None) -> "Config":
        return utils.config_from_dict(cls, utils.load_config("baseline", path), "baseline")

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

def make_features(starts: pd.DatetimeIndex, history: np.ndarray) -> np.ndarray:
    # One row per (forecast, hour ahead), forecasts in order, hours 1..HORIZON_HOURS within each forecast.
    n = len(starts)
    days = history.reshape(n, 7, 24)                                # [forecast, day (oldest first), hour]
    profile = days.mean(axis=1)                                     # 7-day mean by hour
    per_forecast = np.hstack([
        history[:, -24:] - profile,                                 # last day against the weekly profile
        days.mean(axis=2),                                          # mean of each of the last 7 days
        history[:, -24:].std(axis=1, keepdims=True), history.std(axis=1, keepdims=True)])
    same_hour = days[:, ::-1][:, :, np.arange(HORIZON_HOURS) % 24].transpose(0, 2, 1)     # (n, HORIZON_HOURS, 7): 1, 2, ... 7 days before day 1
    target = pd.DatetimeIndex((starts.values[:, None] + np.arange(HORIZON_HOURS).astype("timedelta64[h]")).ravel())
    angle = 2 * np.pi * target.day_of_year / 365.25
    per_hour = np.column_stack([
        np.tile(np.arange(1, HORIZON_HOURS + 1), n), same_hour.reshape(n * HORIZON_HOURS, 7), utils.mean_7d(history).ravel(),
        target.hour, target.day_of_week, np.sin(angle), np.cos(angle)])
    return np.hstack([np.repeat(per_forecast, HORIZON_HOURS, axis=0), per_hour]).astype(np.float32)

def block_rows(block: str, n_forecasts: int) -> np.ndarray:
    lo, hi = BLOCKS[block]
    hours_ahead = np.arange(1, HORIZON_HOURS + 1)
    return np.tile((hours_ahead >= lo) & (hours_ahead <= hi), n_forecasts)

FeatureFn = Callable[[pd.DatetimeIndex, np.ndarray], np.ndarray]     # (starts, history) -> one row per (forecast, hour ahead)

def fit_xgb(cfe: pd.Series, cfg: Config, features: FeatureFn = make_features) -> dict[str, xgb.XGBRegressor]:
    """features: the feature builder; cfe_7day_weather.py passes one that adds weather columns."""
    val_start, test_start, _ = utils.split_dates(cfe)
    starts, history, actual = utils.make_windows(cfe, cfe.index[0], test_start, start_hour=None)
    X, y = features(starts, history), (actual - utils.mean_7d(history)).ravel()
    train = np.repeat(starts + pd.Timedelta(hours=HORIZON_HOURS) <= val_start, HORIZON_HOURS)
    val = np.repeat(starts >= val_start, HORIZON_HOURS)
    models = {}
    for block in BLOCKS:
        rows = block_rows(block, len(starts))
        stopper = xgb.XGBRegressor(n_estimators=cfg.max_trees, early_stopping_rounds=cfg.patience, eval_metric="mae", **cfg.xgboost)
        stopper.fit(X[rows & train], y[rows & train], eval_set=[(X[rows & val], y[rows & val])], verbose=False)
        models[block] = xgb.XGBRegressor(n_estimators=stopper.best_iteration + 1, **cfg.xgboost).fit(X[rows], y[rows])
    return models

def xgb_forecast(models: dict[str, xgb.XGBRegressor], starts: pd.DatetimeIndex, history: np.ndarray,
                 features: FeatureFn = make_features) -> np.ndarray:
    X = features(starts, history)
    correction = np.empty(len(X))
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

def fit_lgb(cfe: pd.Series, cfg: Config, alpha: float | None = None) -> lgb.LGBMRegressor:
    """One model for all hours ahead. alpha=None: squared error; otherwise the alpha quantile."""
    val_start, test_start, _ = utils.split_dates(cfe)
    starts, history, actual = utils.make_windows(cfe, cfe.index[0], test_start, start_hour=None)
    X, y = make_features(starts, history), actual.ravel()
    train = np.repeat(starts + pd.Timedelta(hours=HORIZON_HOURS) <= val_start, HORIZON_HOURS)
    val = np.repeat(starts >= val_start, HORIZON_HOURS)
    loss = dict(objective="regression") if alpha is None else dict(objective="quantile", alpha=alpha)
    metric = "l1" if alpha is None else "quantile"
    stopper = lgb.LGBMRegressor(n_estimators=cfg.max_trees, **loss, **cfg.lightgbm)
    stopper.fit(X[train], y[train], eval_X=(X[val],), eval_y=(y[val],), eval_metric=metric, callbacks=[lgb.early_stopping(cfg.patience, verbose=False)])
    return lgb.LGBMRegressor(n_estimators=max(stopper.best_iteration_, 1), **loss, **cfg.lightgbm).fit(X, y)

def lgb_forecast(model: lgb.LGBMRegressor, starts: pd.DatetimeIndex, history: np.ndarray) -> np.ndarray:
    return np.clip(model.predict(make_features(starts, history)).reshape(len(starts), HORIZON_HOURS), 0, 100)

def fit_lgb_quantiles(cfe: pd.Series, cfg: Config) -> dict[float, lgb.LGBMRegressor]:
    return {q: fit_lgb(cfe, cfg, alpha=q) for q in QUANTILES}

def lgb_quantile_forecast(models_by_q: dict[float, lgb.LGBMRegressor], starts: pd.DatetimeIndex, history: np.ndarray) -> np.ndarray:
    """(forecast, hour ahead, quantile) array. Sorting each row keeps the quantiles from crossing."""
    return np.sort(np.stack([lgb_forecast(m, starts, history) for m in models_by_q.values()], axis=-1), axis=-1)

# --- All learned models of one region ---------------------------------------------------------
def run_models(cfe: pd.Series, starts: pd.DatetimeIndex, history: np.ndarray, learned: list[str],
               cfg: Config) -> tuple[dict[str, np.ndarray], np.ndarray | None, list[str]]:
    """Fit the learned models given on a region's data and forecast the windows (starts, history): the
    forecasts of the naive baselines and of each model, LightGBM quantile's quantiles, and the number
    of trees of each model."""
    forecasts = {name: f(history) for name, f in NAIVE.items()}
    quantiles, trees = None, []
    if "XGBoost" in learned:
        models = fit_xgb(cfe, cfg)
        forecasts["XGBoost"] = xgb_forecast(models, starts, history)
        trees.append(f"XGBoost {[m.n_estimators for m in models.values()]}")
    if "LightGBM" in learned:
        model = fit_lgb(cfe, cfg)
        forecasts["LightGBM"] = lgb_forecast(model, starts, history)
        trees.append(f"LightGBM {model.n_estimators}")
    if "LightGBM quantile" in learned:
        by_q = fit_lgb_quantiles(cfe, cfg)
        quantiles = lgb_quantile_forecast(by_q, starts, history)
        forecasts["LightGBM quantile"] = quantiles[..., QUANTILES.index(0.5)]
        trees.append(f"LightGBM quantile {[m.n_estimators for m in by_q.values()]}")
    return forecasts, quantiles, trees
