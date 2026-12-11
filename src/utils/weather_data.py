"""Loading the GFS weather forecasts of a region, with two repairs, and lining them up with the forecast windows."""
from typing import NamedTuple
import warnings
import numpy as np
import pandas as pd
from utils import cfe_data
from utils.settings import HISTORY_DAYS, HISTORY_HOURS, HORIZON_HOURS


# --- GFS weather forecasts --------------------------------------------------------------------
# - The files: `data_collection.py weather` writes, per region, one 168-hour block per daily 00 UTC
#   GFS run to weather_data/<REGION>_aggregated_weather_data.csv. Row h of the run of day D is the
#   forecast for D 00:00 + h hours (row 0 is the previous run's 24-hour forecast). The variables are
#   averages over the region's bounding box. <REGION>_weather_forecast.csv holds the same blocks
#   labelled one day early (CarbonCast's model-input format); load_weather reads the aggregated file,
#   whose timestamps are the times the forecasts are for.
# - Two repairs, made when loading and not in the data files:
#   * GFS gives solar radiation as averages, and precipitation as totals, over 0-3 h, 0-6 h, 6-9 h,
#     6-12 h, ... The files repeat each 6-hour value over the second 3 hours of its bucket; it is
#     turned into the 3-hour value, 2 avg(0-6) - avg(0-3) and acc(0-6) - acc(0-3).
#   * A run missing from the download is filled by data_collection.py with the previous day's run,
#     which puts it 24 hours off. Such runs are treated as missing.

WEATHER_COLUMNS = {"wind speed": "forecast_avg_wind_speed_wMean", "temperature": "forecast_avg_temperature_wMean",
                   "dew point": "forecast_avg_dewpoint_wMean", "solar radiation": "forecast_avg_dswrf_wMean",
                   "precipitation": "forecast_avg_precipitation_wMean"}
BUCKETED = {"solar radiation": "avg", "precipitation": "acc"}      # given over 3- and 6-hour buckets
RUN_HOURS = 168                                                    # rows per run in the files: leads 0-167

class Weather(NamedTuple):
    first_run: pd.Timestamp     # 00 UTC of the first run's day; runs are consecutive days
    runs: np.ndarray            # (run, lead 0..RUN_HOURS-1, variable), float32, NaN where missing
    missing_runs: list[str]     # days whose run was a copy of the previous one

def three_hour_values(block: np.ndarray, kind: str) -> np.ndarray:
    """block: (run, lead) of a variable given over the buckets 0-3, 0-6, 6-9, 6-12, ... h, where rows
    lead-2..lead hold the bucket ending at that lead. Each 6-hour bucket becomes its second 3 hours.
    Clipped at 0: rounding in the files can leave tiny negatives."""
    out = block.copy()
    for lead in range(6, RUN_HOURS + 1, 6):
        rows = np.arange(lead - 2, min(lead + 1, RUN_HOURS))
        first_half = block[:, [lead - 3]]
        out[:, rows] = 2 * block[:, rows] - first_half if kind == "avg" else block[:, rows] - first_half
    return np.maximum(out, 0)

def load_weather(region: str) -> Weather:
    """Every GFS run of a region, with the two repairs above."""
    path = cfe_data.weather_file(cfe_data.data_dir(), region)
    df = pd.read_csv(path, parse_dates=["datetime"])
    n = len(df) // RUN_HOURS
    times = df["datetime"].to_numpy()
    first_run = pd.Timestamp(times[0])
    expected = first_run + (24 * np.arange(n)[:, None] + np.arange(RUN_HOURS)).ravel().astype("timedelta64[h]")
    if len(df) % RUN_HOURS or first_run != first_run.normalize() or not (times == expected).all():
        raise SystemExit(f"{path}: expected consecutive daily runs of {RUN_HOURS} hourly rows from 00 UTC.")
    raw = df[list(WEATHER_COLUMNS.values())].to_numpy(np.float64).reshape(n, RUN_HOURS, len(WEATHER_COLUMNS))
    copied = np.r_[False, (raw[1:, 1:] == raw[:-1, 1:]).all(axis=(1, 2))]
    runs = raw.copy()
    for name, kind in BUCKETED.items():
        v = list(WEATHER_COLUMNS).index(name)
        runs[:, :, v] = three_hour_values(raw[:, :, v], kind)
    runs[copied] = np.nan
    runs[1:, 0] = runs[:-1, 24]                         # row 0: the previous run's forecast for 00 UTC, as in the files
    runs[0, 0] = runs[0, 1]
    days = pd.date_range(first_run, periods=n, freq="D")
    return Weather(first_run, runs.astype(np.float32), [f"{d:%Y-%m-%d}" for d in days[copied]])

def take(values: np.ndarray, *index: np.ndarray) -> np.ndarray:
    """values[index], NaN wherever an index is out of range."""
    ok = np.ones(np.broadcast_shapes(*(i.shape for i in index)), dtype=bool)
    clipped = []
    for axis, i in enumerate(index):
        ok &= (i >= 0) & (i < values.shape[axis])
        clipped.append(np.clip(i, 0, values.shape[axis] - 1))
    out = values[tuple(clipped)]
    out[~ok] = np.nan
    return out

# Which run a forecast uses (CarbonCast's convention): a forecast starting on day D uses the 00 UTC run of
# day D, published about 4-5 hours later, so slightly before it could be had for a forecast issued at 00 UTC.

def forecast_leads(starts: pd.DatetimeIndex) -> np.ndarray:
    """(forecast, hour ahead): hours from the 00 UTC run of each start's day to each target time."""
    return starts.hour.to_numpy()[:, None] + np.arange(HORIZON_HOURS)

def forecast_weather(weather: Weather, starts: pd.DatetimeIndex) -> np.ndarray:
    """(forecast, hour ahead, variable): the forecast for each target time from the 00 UTC run of the start's
    day; NaN where that run is missing or ends before the target (a start after 00 UTC)."""
    run = ((starts.normalize() - weather.first_run) // pd.Timedelta(days=1)).to_numpy()
    return take(weather.runs, run[:, None], forecast_leads(starts))

def past_weather(weather: Weather, starts: pd.DatetimeIndex, hours: int) -> np.ndarray:
    """(forecast, hour, variable): the weather over the `hours` hours before each start, from each day's own
    run at leads 0-23, the closest thing to observed weather in the files; NaN where there is none."""
    own_run = weather.runs[:, :24].reshape(-1, weather.runs.shape[-1])     # row h: hour h after the first run
    start_hour = ((starts - weather.first_run) // pd.Timedelta(hours=1)).to_numpy()
    return take(own_run, start_hour[:, None] + np.arange(-hours, 0))

def share_without_weather(weather: Weather, starts: pd.DatetimeIndex) -> float:
    """Share (%) of the forecast hours with no weather forecast."""
    return float(np.isnan(forecast_weather(weather, starts)[..., 0]).mean() * 100)

def weather_anomalies(weather: Weather, starts: pd.DatetimeIndex) -> np.ndarray:
    """(forecast, hour ahead, variable): forecast_weather minus the variable's mean at the same hour of day over the
    7 days of history (past_weather); NaN where missing."""
    past = past_weather(weather, starts, HISTORY_HOURS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                         # all 7 days missing -> NaN
        profile = np.nanmean(past.reshape(len(starts), HISTORY_DAYS, 24, -1), axis=1)     # 7-day mean by hour of day
    return forecast_weather(weather, starts) - profile[:, np.arange(HORIZON_HOURS) % 24]
