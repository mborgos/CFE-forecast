# Settings from config.env, and the helpers shared by the download code
import os, time
from pathlib import Path
import pandas as pd
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from .regions import REGIONS_DATA_MAP
from utils import ROOT

load_dotenv(ROOT / "config.env")

EIA_API_KEY             = os.environ.get("EIA_API_KEY", "")
ENTSOE_API_KEY          = os.environ.get("ENTSOE_API_KEY", "")
OPENELECTRICITY_API_KEY = os.environ.get("OPENELECTRICITY_API_KEY", "")

GFS_RESOLUTION = os.environ.get("GFS_RESOLUTION", "0p25")    # "0p25" like the paper; "0p50"/"1p00" are 4x/16x smaller downloads

# Files go to <OUT_DIR>/<REGION>/, like CarbonCast's data/<REGION>/.
# A relative OUT_DIR is in the repository folder, an absolute one is kept.
OUT_DIR = ROOT / os.environ.get("OUT_DIR", "data")

START_TS = pd.Timestamp(os.environ.get("START", "2024-01-01"))
END_TS   = pd.Timestamp(os.environ.get("END", "2024-02-01"))

# DOWNLOADED_REGIONS: comma separated, empty = all regions
REGION_NAMES = [r.strip() for r in os.environ.get("DOWNLOADED_REGIONS", "").split(",") if r.strip()] or list(REGIONS_DATA_MAP)
for _region in REGION_NAMES:
    if _region not in REGIONS_DATA_MAP:
        raise SystemExit(f"Unknown region {_region}. Choose from: {', '.join(REGIONS_DATA_MAP)}")


def region_dir(region: str) -> Path:
    """The region's output folder, created with its subfolders."""
    out = OUT_DIR / region
    for sub in ("fuel_forecast", "weather_data/gfs_cache"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    return out

def make_session(workers: int = 1) -> requests.Session:
    """An HTTP session that retries when the server is busy or failing."""
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=workers, pool_maxsize=workers))
    return session

def with_retries(call, what: str, attempts: int = 3, give_up_on: tuple = ()):
    """call(), tried again after any error except those in give_up_on. The last error is raised."""
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except give_up_on:
            raise
        except Exception as exc:
            if attempt == attempts:
                raise
            print(f"  {what}: attempt {attempt}/{attempts} failed ({exc}), retrying")
            time.sleep(5 * attempt)

def month_chunks(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The period from start to end, split at the start of each month."""
    month_starts = pd.date_range(start.normalize().replace(day=1), end, freq="MS")
    edges = [start] + [m for m in month_starts if start < m < end] + [end]
    return list(zip(edges[:-1], edges[1:]))
