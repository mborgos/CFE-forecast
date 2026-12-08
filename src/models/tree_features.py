"""The inputs that XGBoost and LightGBM share: features from the lags of %CFE and from the GFS weather, and the training data."""
from collections.abc import Callable
from typing import NamedTuple, cast
import numpy as np
import pandas as pd
import utils
from models.naive import mean_7d
from utils import HISTORY_DAYS, HORIZON_HOURS, WEATHER, WEATHER_COLUMNS, RegionInputs, Weather

FeatureFn = Callable[[pd.DatetimeIndex, np.ndarray], np.ndarray]     # (starts, history) -> one row per (forecast, hour ahead)


# --- Lag features -----------------------------------------------------------------------------
# Features (46):
#   last day against the weekly profile (24)   each of the last 24 hours minus the 7-day mean of that hour
#   level and spread (9)                       mean of each of the last 7 days; standard deviation of the
#                                              last 24 hours and of the last 7 days
#   target hour (8)                            %CFE at the same hour on each of the last 7 days, and their
#                                              mean (the 7-day-mean forecast)
#   calendar (5)                               hours ahead; hour of day, day of week and day of year
#                                              (sin, cos) of the target

LAG_FEATURE_NAMES = ([f"hour_lag_{i}_normalised" for i in range(24, 0, -1)]
                     + [f"day_mean_lag_{i}" for i in range(HISTORY_DAYS, 0, -1)]
                     + ["last_day_std", "whole_history_std", "how_far_in_future"]
                     + [f"same_hour_lag_{i}_days" for i in range(1, HISTORY_DAYS + 1)]
                     + ["last_week_mean", "hour of day", "day_of_week", "sin(time)", "cos(time)"])

def make_features(starts: pd.DatetimeIndex, history: np.ndarray) -> np.ndarray:
    # One row per (forecast, hour ahead), forecasts in order, hours 1..HORIZON_HOURS within each forecast.
    n = len(starts)
    days = history.reshape(n, HISTORY_DAYS, 24)                                # [forecast, day (oldest first), hour]
    profile = days.mean(axis=1)                                     # 7-day mean by hour
    per_forecast = np.hstack([
        history[:, -24:] - profile,                                 # last day against the weekly profile
        days.mean(axis=2),                                          # mean of each of the last 7 days
        history[:, -24:].std(axis=1, keepdims=True),
        history.std(axis=1, keepdims=True)])
    same_hour = days[:, ::-1][:, :, np.arange(HORIZON_HOURS) % 24].transpose(0, 2, 1)     # (n, HORIZON_HOURS, 7): 1, 2, ... 7 days before day 1
    target = utils.target_times(starts)
    angle = 2 * np.pi * target.day_of_year / 365.25
    per_hour = np.column_stack([
        np.tile(np.arange(1, HORIZON_HOURS + 1), n),
        same_hour.reshape(n * HORIZON_HOURS, 7),
        mean_7d(history).ravel(),
        target.hour, target.day_of_week,
        np.sin(angle),
        np.cos(angle)])
    return np.hstack([np.repeat(per_forecast, HORIZON_HOURS, axis=0), per_hour]).astype(np.float32)


# --- Weather features -------------------------------------------------------------------------
# The GFS runs come from utils.load_weather, which describes the files and repairs them.
# - Which run a forecast uses (CarbonCast's convention): a forecast starting on day D uses the 00 UTC
#   run of day D. That run is published about 4-5 hours after 00 UTC, so a forecast starting at
#   00 UTC is given it slightly before it could be had in real time. A test forecast (00 UTC start)
#   needs leads 0-167, exactly one run. A training forecast starting at hh UTC needs leads
#   hh..hh+167: its last hh hours are past the end of the run, and their weather features are
#   missing (NaN), which XGBoost and LightGBM handle natively.
# - Weather features (11), appended to the 46 lag features, one row per (forecast, hour ahead):
#     at the target hour (5)        forecast wind speed, temperature, dew point, solar radiation and
#                                   precipitation for the target time
#     against the last 7 days (5)   each of those minus its mean at the same hour of day over the 7 days
#                                   of history. For the history, each day's own run at leads 0-23, the
#                                   closest thing to observed weather in the files.
#     forecast lead (1)             hours from the run (00 UTC of the start day) to the target time

WEATHER_FEATURE_NAMES = list(WEATHER_COLUMNS) + [f"{v} against last 7 days" for v in WEATHER_COLUMNS] + ["forecast lead"]

def weather_features(weather: Weather, starts: pd.DatetimeIndex) -> np.ndarray:
    """(forecast * hour ahead, 11) weather features, rows in the order of make_features."""
    at_target = utils.forecast_weather(weather, starts)                         # (n, HORIZON_HOURS, variable)
    against_week = utils.weather_anomalies(weather, starts)                     # (n, HORIZON_HOURS, variable)
    lead = utils.forecast_leads(starts)                                         # (n, HORIZON_HOURS)
    features = np.concatenate([at_target, against_week, lead[..., None].astype(np.float32)], axis=2)
    return features.reshape(len(starts) * HORIZON_HOURS, len(WEATHER_FEATURE_NAMES)).astype(np.float32)

def with_weather(weather: Weather) -> FeatureFn:
    """The feature builder for training_data and the forecasts: the 46 lag features, then the weather."""
    return lambda starts, history: np.hstack([make_features(starts, history), weather_features(weather, starts)])

def features_for(model: str, inputs: RegionInputs) -> FeatureFn:
    """The feature builder of a model: with the weather if its name ends with WEATHER."""
    if not model.endswith(WEATHER):
        return make_features
    assert inputs.weather is not None
    return with_weather(inputs.weather)

def weather_importance(gain: np.ndarray) -> pd.Series:
    """gain: the total gain of every feature of a model with the weather. The share (%) of each weather feature and of the
    lag features together."""
    share, n_lags = gain / gain.sum() * 100, len(LAG_FEATURE_NAMES)
    return pd.Series(np.r_[share[:n_lags].sum(), share[n_lags:]], index=[f"{n_lags} lag and calendar features"] + WEATHER_FEATURE_NAMES)


# --- Training data ----------------------------------------------------------------------------
class TrainingData(NamedTuple):
    """Everything before the test period, one row per (forecast, hour ahead)."""
    X: np.ndarray           # features
    actual: np.ndarray
    mean_7d: np.ndarray     # the 7-day-mean forecast
    train: np.ndarray       # rows whose targets end before the validation period
    val: np.ndarray         # rows of the validation period

def training_data(cfe: pd.Series, features: FeatureFn = make_features) -> TrainingData:
    """features: the feature builder; with_weather makes one that adds weather columns."""
    val_start, test_start, _ = utils.split_dates(cast(pd.DatetimeIndex, cfe.index))
    starts, history, actual = utils.make_windows(cfe, cfe.index[0], test_start, start_hour=None)
    train = np.repeat(starts + pd.Timedelta(hours=HORIZON_HOURS) <= val_start, HORIZON_HOURS)
    val = np.repeat(starts >= val_start, HORIZON_HOURS)
    return TrainingData(features(starts, history), actual.ravel(), mean_7d(history).ravel(), train, val)
