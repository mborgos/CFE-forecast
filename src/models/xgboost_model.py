"""7-day %CFE forecasts with XGBoost on lags of the series, without and with GFS weather.

    python src/main.py xgboost                   XGBoost without and with the weather
    python src/main.py xgboost --no-weather      XGBoost on lags only

XGBoost + weather is the same model with the 11 weather features of tree_features.py added to the 46 lag features.
The hyperparameters are in configs/xgboost.json.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from models.naive import mean_7d
from models.tree_features import FeatureFn, TrainingData, features_for, make_features, training_data, weather_importance
from utils import HORIZON_DAYS, HORIZON_HOURS, XGB_WX, Prediction, RegionInputs, load_config

CONFIG = load_config("xgboost")
PARAMS = CONFIG["params"]
BLOCKS = {"day 1": (1, 24), f"days 2-{HORIZON_DAYS}": (25, HORIZON_HOURS)}      # hours ahead covered by each model

# - What it predicts: the correction to the 7-day mean, y(t) - 7-day mean. The forecast is the 7-day
#   mean plus that correction, clipped to 0-100, so with nothing to learn the model falls back to
#   the 7-day mean.
# - Two models: one for day 1 (hours 1-24) and one for days 2-7, each with the hours ahead as a feature.
# - Training: on forecasts starting at every hour of the day, not only START_HOUR. The number of
#   trees is chosen by early stopping: train on windows whose targets end before the validation
#   period, stop when the error on the windows of the validation period stops improving. The model
#   is then refitted on everything before the test period with that number of trees.

def block_rows(block: str, n_forecasts: int) -> np.ndarray:
    lo, hi = BLOCKS[block]
    hours_ahead = np.arange(1, HORIZON_HOURS + 1)
    return np.tile((hours_ahead >= lo) & (hours_ahead <= hi), n_forecasts)

def fit_xgb(data: TrainingData) -> dict[str, xgb.XGBRegressor]:
    """One model per block of hours ahead, of the correction to the 7-day mean."""
    X, y, train, val = data.X, data.actual - data.mean_7d, data.train, data.val
    models = {}
    for block in BLOCKS:
        rows = block_rows(block, len(X) // HORIZON_HOURS)
        stopper = xgb.XGBRegressor(n_estimators=CONFIG["max_trees"], early_stopping_rounds=CONFIG["patience"], eval_metric="mae", **PARAMS)
        stopper.fit(X[rows & train], y[rows & train], eval_set=[(X[rows & val], y[rows & val])], verbose=False)
        models[block] = xgb.XGBRegressor(n_estimators=stopper.best_iteration + 1, **PARAMS).fit(X[rows], y[rows])
    return models

def xgb_forecast(models: dict[str, xgb.XGBRegressor], starts: pd.DatetimeIndex, history: np.ndarray,
                 features: FeatureFn = make_features) -> np.ndarray:
    X = features(starts, history)
    correction = np.zeros(len(X))
    for block, model in models.items():
        rows = block_rows(block, len(starts))
        correction[rows] = model.predict(X[rows])
    return np.clip(mean_7d(history) + correction.reshape(len(starts), HORIZON_HOURS), 0, 100)

def total_gain(model: xgb.XGBRegressor) -> np.ndarray:
    """The total gain of each feature, 0 for those the model does not use."""
    gain = model.get_booster().get_score(importance_type="total_gain")
    return np.array([gain.get(f"f{i}", 0.0) for i in range(model.n_features_in_)])

def predict(inputs: RegionInputs, models: list[str]) -> Prediction:
    """Fit the chosen models, XGB or XGB_WX, on the region and forecast its test windows. The details are the feature
    importance of the weather model."""
    forecasts, trees, details = {}, [], None
    for name in models:
        features = features_for(name, inputs)
        fitted = fit_xgb(training_data(inputs.cfe, features))
        forecasts[name] = xgb_forecast(fitted, inputs.starts, inputs.history, features)
        trees.append(f"{name} trees {[m.n_estimators for m in fitted.values()]}")
        if name == XGB_WX:
            details = pd.DataFrame({block: weather_importance(total_gain(m)) for block, m in fitted.items()})
    return Prediction(forecasts, note=", ".join(trees), details=details)
