"""7-day %CFE forecasts with LightGBM on lags of the series, without and with GFS weather: a point forecast and a quantile forecast.

    python src/main.py lightgbm                   LightGBM and LightGBM quantile, without and with the weather
    python src/main.py lightgbm --no-weather      both on lags only

The hyperparameters are in configs/lightgbm.json. Its predict_difference chooses what the models are trained on:
    false   %CFE itself
    true    the difference to the 7-day mean, as XGBoost. The forecast is the 7-day mean plus the predicted difference.
"""
from typing import Any
import lightgbm as lgb
import numpy as np
import pandas as pd
from models.naive import mean_7d
from models.tree_features import FeatureFn, TrainingData, features_for, make_features, training_data, weather_importance
from utils import HORIZON_HOURS, LGB, LGB_WX, MEDIAN, QUANTILES, WEATHER, Prediction, RegionInputs, load_config

CONFIG = load_config("lightgbm")
PARAMS = CONFIG["params"]
PREDICT_DIFFERENCE: bool = CONFIG["predict_difference"]

# One model for all hours ahead (hours ahead is one of its features). Same features and training scheme as XGBoost.
# - LightGBM: squared error, early stopping on validation MAE.
# - LightGBM quantile: one model per quantile in QUANTILES, trained with the pinball loss and
#   early-stopped on it. Its point forecast is the median.

def fit_lgb(data: TrainingData, alpha: float | None = None) -> lgb.LGBMRegressor:
    """One model for all hours ahead. alpha=None: squared error; otherwise the alpha quantile."""
    X, train, val = data.X, data.train, data.val
    y = data.actual - data.mean_7d if PREDICT_DIFFERENCE else data.actual
    loss: dict[str, Any] = dict(objective="regression") if alpha is None else dict(objective="quantile", alpha=alpha)
    metric = "l1" if alpha is None else "quantile"
    stopper = lgb.LGBMRegressor(n_estimators=CONFIG["max_trees"], **loss, **PARAMS)
    stopper.fit(X[train], y[train], eval_X=(X[val],), eval_y=(y[val],), eval_metric=metric,
                callbacks=[lgb.early_stopping(CONFIG["patience"], verbose=False)])
    return lgb.LGBMRegressor(n_estimators=max(stopper.best_iteration_, 1), **loss, **PARAMS).fit(X, y)

def lgb_forecast(model: lgb.LGBMRegressor, starts: pd.DatetimeIndex, history: np.ndarray,
                 features: FeatureFn = make_features) -> np.ndarray:
    forecast = np.asarray(model.predict(features(starts, history))).reshape(len(starts), HORIZON_HOURS)
    if PREDICT_DIFFERENCE:
        forecast = mean_7d(history) + forecast
    return np.clip(forecast, 0, 100)

def lgb_quantile_forecast(models_by_q: dict[float, lgb.LGBMRegressor], starts: pd.DatetimeIndex, history: np.ndarray,
                          features: FeatureFn = make_features) -> np.ndarray:
    """(forecast, hour ahead, quantile) array. Sorting each row keeps the quantiles from crossing."""
    return np.sort(np.stack([lgb_forecast(m, starts, history, features) for m in models_by_q.values()], axis=-1), axis=-1)

def predict(inputs: RegionInputs, models: list[str]) -> Prediction:
    """Fit the chosen models, LGB, LGB_Q, LGB_WX or LGB_Q_WX, on the region and forecast its test windows. The details are
    the feature importance of LGB_WX."""
    starts, history = inputs.starts, inputs.history
    forecasts, quantiles, trees, details = {}, {}, [], None
    without_weather = [m for m in models if not m.endswith(WEATHER)]
    with_weather = [m for m in models if m.endswith(WEATHER)]
    for chosen in filter(None, (without_weather, with_weather)):        # the models of each list share their training data
        features = features_for(chosen[0], inputs)
        data = training_data(inputs.cfe, features)
        for name in chosen:
            if name in (LGB, LGB_WX):
                model = fit_lgb(data)
                forecasts[name] = lgb_forecast(model, starts, history, features)
                trees.append(f"{name} trees {model.n_estimators}")
                if name == LGB_WX:
                    details = pd.DataFrame({name: weather_importance(model.booster_.feature_importance("gain"))})
            else:
                models_by_q = {q: fit_lgb(data, alpha=q) for q in QUANTILES}
                quantiles[name] = lgb_quantile_forecast(models_by_q, starts, history, features)
                forecasts[name] = quantiles[name][..., MEDIAN]
                trees.append(f"{name} trees {[m.n_estimators for m in models_by_q.values()]}")
    target = "the difference to the 7-day mean" if PREDICT_DIFFERENCE else "%CFE directly"
    return Prediction(forecasts, quantiles, note=f"{', '.join(trees)} (LightGBM predicts {target})", details=details)
