"""Choosing the data folder, loading the hourly %CFE series of a region and cutting it into periods and forecast windows."""
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import cast
import numpy as np
import pandas as pd
from utils.settings import (CFE_SOURCES, HISTORY_HOURS, HORIZON_HOURS, REGION_TZ, ROOT, START_HOUR, TEST_MONTHS, VAL_MONTHS, shown_path)


# --- Where the data is ------------------------------------------------------------------------
# Either data/ in the repository, where data_collection.py writes, or the Hugging Face dataset, which is downloaded
# once and cached. A run reads everything from one of the two and never mixes them.

LOCAL_DATA_DIR = ROOT / "data"
HF_DATASET = "borgos/cfe-forecast"
_data_dir: Path | None = None       # set by use_data

def electricity_file(folder: Path, region: str) -> Path:
    return folder / region / f"{region}_lifecycle_emissions.csv"

def weather_file(folder: Path, region: str) -> Path:
    return folder / region / "weather_data" / f"{region}_aggregated_weather_data.csv"

def regions_in(folder: Path, weather: bool = False) -> list[str]:
    """The regions with electricity data in folder, and with weather=True also GFS weather. None if there is no folder."""
    if not folder.is_dir():
        return []
    return sorted(f.name for f in folder.iterdir() if electricity_file(folder, f.name).exists()
                  and (not weather or weather_file(folder, f.name).exists()))

@cache
def hf_data_dir() -> Path:
    import huggingface_hub              # only needed without local data
    return Path(huggingface_hub.snapshot_download(HF_DATASET, repo_type="dataset"))

def use_data(source: str = "auto", regions: Sequence[str] | None = None, weather: bool = False) -> Path:
    """Choose the data folder that the loaders below read. source: "local" (data/), "hf" (the Hugging Face dataset),
    or "auto": data/ if it holds what the run needs, otherwise the Hugging Face dataset. The run needs electricity
    data, and with weather=True GFS weather, for every one of regions, or for at least one region if none are given."""
    global _data_dir
    if source == "auto":
        local = regions_in(LOCAL_DATA_DIR, weather)
        unknown = sorted(set(regions or []) - set(REGION_TZ) - set(regions_in(LOCAL_DATA_DIR)))
        if unknown:                     # a typo should not start a download
            raise SystemExit(f"Unknown region {', '.join(unknown)}. Choose from: {', '.join(sorted(REGION_TZ))}")
        source = "local" if (set(regions) <= set(local) if regions else local) else "hf"
        if source == "hf" and regions_in(LOCAL_DATA_DIR):
            print(f"{shown_path(LOCAL_DATA_DIR)}/ does not have the {'electricity and weather' if weather else 'electricity'} "
                  "data this run needs")
    _data_dir = LOCAL_DATA_DIR if source == "local" else hf_data_dir()
    print(f"data: {shown_path(_data_dir)}" + (f" (Hugging Face dataset {HF_DATASET})" if source == "hf" else ""))
    return _data_dir

def data_dir() -> Path:
    """The folder chosen with use_data; without a choice, as in the notebooks, use_data("auto")."""
    return _data_dir or use_data()


# --- The %CFE series --------------------------------------------------------------------------
def load_cfe(region: str, cfe_sources: list[str] = CFE_SOURCES, start: str | None = None, end: str | None = None):
    """Hourly %CFE of a region, from the <region>_lifecycle_emissions.csv that data_collection.py writes:
    every hour present, no gaps and no negative generation. An hour with no generation at all takes the
    previous hour's value. start and end (dates such as "2024-01-01", end included) keep only that period."""
    df = pd.read_csv(electricity_file(data_dir(), region), index_col=0, parse_dates=["UTC time"])
    gen = df.set_index("UTC time").drop(columns="carbon_intensity")
    total = gen.sum(axis=1).replace(0, np.nan)
    cfe = gen[[c for c in gen.columns if c in cfe_sources]].sum(axis=1) / total * 100
    return cfe.ffill().rename("cfe").loc[start:end]

def load_region(region: str, start: str | None = None, end: str | None = None) -> pd.Series:
    """load_cfe, stopping with a clear message if the period is empty or too short to train on."""
    cfe = load_cfe(region, start=start, end=end)
    if cfe.empty:
        raise SystemExit(f"{region}: no data between {start or 'the start'} and {end or 'the end'}.")
    val_start, _, _ = split_dates(cast(pd.DatetimeIndex, cfe.index))
    if cfe.index[0] + pd.Timedelta(hours=HISTORY_HOURS + HORIZON_HOURS) > val_start: # no room for a single training window
        raise SystemExit(
            f"{region}: the data covers {cfe.index[0]:%Y-%m-%d} to {cfe.index[-1]:%Y-%m-%d}, which is too short. "
            f"The last {TEST_MONTHS} months are the test period and the {VAL_MONTHS} months before are for validation, "
            f"so each region needs well over {TEST_MONTHS + VAL_MONTHS} months of data. "
            "Choose a longer period with --start/--end, download more data with `python src/data_collection.py electricity`, "
            "or use the Hugging Face dataset with --data hf.")
    return cfe

def find_regions(target_regions: Sequence[str] | None = None, weather: bool = False) -> list[str]:
    """The regions with electricity data in the data folder, or target_regions after checking they have it.
    weather=True also requires the GFS weather: a region without it stops the run if it was asked for,
    and is skipped otherwise."""
    regions = regions_in(data_dir())
    if target_regions:
        missing = sorted(set(target_regions) - set(regions))
        if missing:
            raise SystemExit(f"No data for {', '.join(missing)} in {data_dir()}. Regions with data: {', '.join(regions) or 'none'}.")
        regions = sorted(target_regions)
    if not regions:
        raise SystemExit(f"No <REGION>/<REGION>_lifecycle_emissions.csv in {data_dir()}. "
                         "Download the data with `python src/data_collection.py electricity` first, or use --data hf.")
    if weather:
        no_weather = [r for r in regions if not weather_file(data_dir(), r).exists()]
        if target_regions and no_weather:
            raise SystemExit(f"No weather for {', '.join(no_weather)}: run `python src/data_collection.py weather` first, "
                             "or use --data hf or --no-weather.")
        if no_weather:
            print(f"skipped, no weather data: {', '.join(no_weather)}")
        regions = [r for r in regions if r not in no_weather]
        if not regions:
            raise SystemExit("No region has both electricity and weather data. Use --data hf or --no-weather.")
    return regions


# --- Train, validation and test periods -------------------------------------------------------
def split_dates(index: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """(val_start, test_start, test_end) of a series. The test period is its last TEST_MONTHS months,
    validation the VAL_MONTHS months before that, and training everything earlier. Test forecasts
    start from test_start, and every target hour is before test_end."""
    test_end = (index[-1] + pd.Timedelta(hours=1)).floor("D")
    test_start = test_end - pd.DateOffset(months=TEST_MONTHS)
    val_start = test_start - pd.DateOffset(months=VAL_MONTHS)
    return val_start, test_start, test_end


# --- Forecast windows -------------------------------------------------------------------------
def make_windows(cfe: pd.Series, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
                 start_hour: int | None = START_HOUR) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """One row per forecast: its start time, the HISTORY_HOURS hours before it (history) and the HORIZON_HOURS hours to
    predict (actual). Every forecast is built from history alone. Without start and end, the windows
    of the test period. Scoring uses forecasts starting at START_HOUR; start_hour=None returns a
    window for every hour, which XGBoost and LightGBM use for training."""
    _, test_start, test_end = split_dates(cast(pd.DatetimeIndex, cfe.index))
    start = test_start if start is None else start
    end = test_end if end is None else end
    assert type(cfe.index) is pd.DatetimeIndex
    y, idx = cfe.to_numpy(), cfe.index
    allowed_forecast_start = (idx >= start) & (idx + pd.Timedelta(hours=HORIZON_HOURS) <= end)
    if start_hour is not None:
        allowed_forecast_start &= idx.hour == start_hour
    candidate_rows = np.flatnonzero(allowed_forecast_start)
    start_rows = candidate_rows[(candidate_rows >= HISTORY_HOURS) & (candidate_rows + HORIZON_HOURS <= len(y))]
    history = y[start_rows[:, None] + np.arange(-HISTORY_HOURS, 0)]
    actual = y[start_rows[:, None] + np.arange(HORIZON_HOURS)]
    return idx[start_rows], history, actual

def target_times(starts: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The time of every hour to predict: HORIZON_HOURS consecutive hours per forecast, forecasts in order."""
    return pd.DatetimeIndex((starts.values[:, None] + np.arange(HORIZON_HOURS).astype("timedelta64[h]")).ravel())
