"""Settings shared by every model, the names of the models, and small helpers for local times, messages and tables."""
import json
from pathlib import Path
from typing import Any
import pandas as pd


# --- Settings ---------------------------------------------------------------------------------

# Region for which more detailed tables and figures are saved.
# It is ignored if it is not in the list of regions selected for evaluation (look --regions parameter)
SPECIAL_REGION = "CISO"

INCLUDE_BIOMASS_AS_CFE = False      # definitions differ; keep it explicit
CFE_SOURCES = ["nuclear", "hydro", "solar", "wind", "geothermal"] + (["biomass"] if INCLUDE_BIOMASS_AS_CFE else [])

HORIZON_DAYS = 7                    # forecast window in days
START_HOUR = 0                      # UTC hour at which each forecast window starts (one forecast per day)
TEST_MONTHS = 6                     # the last months of the data are the test period
VAL_MONTHS = 6                      # the months before the test period: the learned models pick their number of trees on them
QUANTILES = [0.1, 0.5, 0.9]         # quantile forecasts: the median is the point forecast, 0.1-0.9 the 80% interval

HORIZON_HOURS = 24 * HORIZON_DAYS # hours to predict

HISTORY_DAYS = 7
HISTORY_HOURS = 24 * HISTORY_DAYS # hours of history each forecast is given
DAY_LABELS = [f"day {k}" for k in range(1, HORIZON_DAYS + 1)] + ["all"]
MEDIAN = QUANTILES.index(0.5)       # position of the median, the point forecast, in QUANTILES
INTERVAL = round((QUANTILES[-1] - QUANTILES[0]) * 100)    # % of actuals the lowest-to-highest quantile interval should hold

ROOT = Path(__file__).resolve().parents[2]     # the repository
CONFIG_DIR = ROOT / "configs"       # hyperparameters, one JSON file per model family
RESULTS_DIR = ROOT / "results"      # each run writes to its own folder here

# Names of the models, in every table, figure and saved forecast
LAST_DAY, MEAN_7D = "last day", "7-day mean"
NAIVE = [LAST_DAY, MEAN_7D]         # the naive baselines, models/naive.py
XGB, LGB, LGB_Q = "XGBoost", "LightGBM", "LightGBM quantile"
CHRONOS, CHRONOS_SMALL, CHRONOS_7D = "Chronos-2", "Chronos-2 small", "Chronos-2 (7 days)"
TFT, TFT_Q = "TFT", "TFT quantile"
LOGIT = "Logistic regression"
WEATHER = " + weather"              # suffix for the model that is also given the GFS weather
XGB_WX, LGB_WX, LGB_Q_WX, CHRONOS_WX = XGB + WEATHER, LGB + WEATHER, LGB_Q + WEATHER, CHRONOS + WEATHER
TFT_WX, TFT_Q_WX = TFT + WEATHER, TFT_Q + WEATHER
LOGIT_WX = LOGIT + WEATHER
CALIBRATED = " (calibrated)"        # suffix for a model's calibrated intervals

def load_config(name: str) -> dict[str, Any]:
    """The hyperparameters in configs/<name>.json."""
    return json.loads((CONFIG_DIR / f"{name}.json").read_text(encoding="utf-8"))

def results_dir(run_name: str) -> Path:
    """Where a run writes its results. run_name: the model group of main.py, or benchmark for benchmark.py, with _weather
    unless it is run with --no-weather, e.g. results/cfe_7day_xgboost_weather and results/cfe_7day_xgboost."""
    return RESULTS_DIR / f"cfe_7day_{run_name}"


# --- Local time -------------------------------------------------------------------------------
# Time zone of each region's clock, for the local times in tables and figures: the zones data_collection/regions.py
# lists, except MISO, which EIA reports in Eastern time although most of its footprint keeps Central time.

REGION_TZ = {"CISO": "US/Pacific", "BPAT": "US/Pacific", "ERCO": "US/Central", "MISO": "US/Central", "SWPP": "US/Central",
             "SOCO": "US/Central", "PJM": "US/Eastern", "ISNE": "US/Eastern", "NYISO": "US/Eastern", "FPL": "US/Eastern",
             "DE": "CET", "NL": "CET", "ES": "CET", "SE": "CET", "PL": "CET", "FR": "CET", "BE": "CET", "DK-DK2": "CET",
             "FI": "EET", "AUS_QLD": "Australia/Brisbane", "AUS_NSW": "Australia/Sydney", "AUS_SA": "Australia/Adelaide"}

def to_local(region: str, times) -> pd.DatetimeIndex:
    """UTC times, tz-naive as in the data, on the region's clock (UTC for a region not in REGION_TZ)."""
    return pd.DatetimeIndex(times).tz_localize("UTC").tz_convert(REGION_TZ.get(region, "UTC"))


# --- Output -----------------------------------------------------------------------------------
def show(title: str, table: pd.DataFrame, decimals: int = 2):
    print(f"\n{title}\n{table.round(decimals).to_string()}")

def shown_path(path: Path) -> Path:
    """path relative to the repository, for messages, when it is inside it."""
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path

def save_table(table: pd.DataFrame, path: Path, **to_csv):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, **to_csv)
    print("saved", shown_path(path))
