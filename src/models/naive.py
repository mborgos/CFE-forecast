"""The two naive baselines, which every other model is scored against."""
import numpy as np
from utils import HISTORY_DAYS, HORIZON_DAYS, LAST_DAY, MEAN_7D, Prediction, RegionInputs

# For a target hour t on forecast day k:
#   last day:    forecast(t) = y(t - 24k)
#   7-day mean:  forecast(t) = mean of y(t - 24(k + d)) for d = 0..6

def last_day(history: np.ndarray) -> np.ndarray:
    return np.tile(history[:, -24:], HORIZON_DAYS)

def mean_7d(history: np.ndarray) -> np.ndarray:
    profile = history.reshape(len(history), HISTORY_DAYS, 24).mean(axis=1)
    return np.tile(profile, HORIZON_DAYS)

FORECASTS = {LAST_DAY: last_day, MEAN_7D: mean_7d}

def predict(inputs: RegionInputs, models: list[str]) -> Prediction:
    return Prediction({name: FORECASTS[name](inputs.history) for name in models})
