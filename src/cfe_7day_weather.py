import warnings
import numpy as np
import pandas as pd
import utils
from cfe_7day_baseline import Config, FeatureFn, fit_xgb, make_features, xgb_forecast
from utils import HISTORY_HOURS, HORIZON_HOURS, NAIVE, WEATHER_COLUMNS, Weather

LAGS, WEATHER = "XGBoost", "XGBoost + weather"
MODELS = list(NAIVE) + [LAGS, WEATHER]

# --- Weather features -------------------------------------------------------------------------
# The GFS runs come from utils.load_weather, which describes the files and repairs them.
# - Which run a forecast uses (CarbonCast's convention): a forecast starting on day D uses the 00 UTC
#   run of day D. That run is published few hours after 00 UTC, so a forecast starting at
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

FEATURE_NAMES = list(WEATHER_COLUMNS) + [f"{v} against last 7 days" for v in WEATHER_COLUMNS] + ["forecast lead"]
N_LAG_FEATURES = 46

def weather_features(weather: Weather, starts: pd.DatetimeIndex) -> np.ndarray:
    """(forecast * hour ahead, 11) weather features, rows in the order of make_features."""
    n, hours_ahead = len(starts), np.arange(HORIZON_HOURS)
    run = ((starts.normalize() - weather.first_run) // pd.Timedelta(days=1)).to_numpy()
    lead = starts.hour.to_numpy()[:, None] + hours_ahead                        # (n, HORIZON_HOURS)
    at_target = utils.take(weather.runs, run[:, None], lead)                    # (n, HORIZON_HOURS, variable)

    first_day = weather.runs[:, :24].reshape(-1, len(WEATHER_COLUMNS))          # each day's own run, leads 0-23
    start_hour = ((starts - weather.first_run) // pd.Timedelta(hours=1)).to_numpy()
    past = utils.take(first_day, start_hour[:, None] + np.arange(-HISTORY_HOURS, 0))  # (n, HISTORY_HOURS, variable)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                         # all 7 days missing -> NaN
        profile = np.nanmean(past.reshape(n, 7, 24, -1), axis=1)                # 7-day mean by hour of day
    against_week = at_target - profile[:, hours_ahead % 24]

    features = np.concatenate([at_target, against_week, lead[..., None].astype(np.float32)], axis=2)
    return features.reshape(n * HORIZON_HOURS, len(FEATURE_NAMES)).astype(np.float32)

def with_weather(weather: Weather) -> FeatureFn:
    """The feature builder for fit_xgb and xgb_forecast: the 46 lag features, then the weather."""
    return lambda starts, history: np.hstack([make_features(starts, history), weather_features(weather, starts)])

def weather_importance(models) -> pd.DataFrame:
    """Share of the total gain (%) of each weather feature and of the lag features together, per model."""
    table = {}
    for block, model in models.items():
        gain = model.get_booster().get_score(importance_type="total_gain")
        gain = np.array([gain.get(f"f{i}", 0.0) for i in range(N_LAG_FEATURES + len(FEATURE_NAMES))])
        share = gain / gain.sum() * 100
        table[block] = pd.Series(np.r_[share[:N_LAG_FEATURES].sum(), share[N_LAG_FEATURES:]],
                                 index=[f"{N_LAG_FEATURES} lag and calendar features"] + FEATURE_NAMES)
    return pd.DataFrame(table)

# --- Both XGBoost models of one region -------------------------------------------------------
def run_models(cfe: pd.Series, weather: Weather, starts: pd.DatetimeIndex, history: np.ndarray,
               cfg: Config) -> tuple[dict[str, np.ndarray], dict[str, dict], float]:
    """Fit the lag-only XGBoost and XGBoost + weather on a region's data and forecast the windows
    (starts, history): the forecasts of every model, the fitted models by name, and the share (%) of
    the windows' hours without weather."""
    features = with_weather(weather)
    forecasts = {name: f(history) for name, f in NAIVE.items()}
    lag_models = fit_xgb(cfe, cfg)
    forecasts[LAGS] = xgb_forecast(lag_models, starts, history)
    weather_models = fit_xgb(cfe, cfg, features)
    forecasts[WEATHER] = xgb_forecast(weather_models, starts, history, features)
    uncovered = float(np.isnan(weather_features(weather, starts)[:, 0]).mean() * 100)
    return forecasts, {LAGS: lag_models, WEATHER: weather_models}, uncovered
