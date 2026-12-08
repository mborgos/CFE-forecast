# GFS weather forecasts from NOAA's public AWS bucket, averaged over each region's bounding box
# File names, column names and the post-processing follow CarbonCast (https://github.com/carbonfirst/CarbonCast,
# Apache License 2.0); the horizon is 168 h instead of 96 h. Parts adapted from CarbonCast are marked below.
import json, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from .download_utils import GFS_RESOLUTION, make_session, with_retries
from .regions import Bounding_box

GFS_BUCKET  = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GFS_WORKERS = 8                         # parallel HTTP downloads
FIRST_DAY   = pd.Timestamp("2021-02-26")    # the first day of GFS 0.25° in the bucket

HORIZON_HOURS = 24 * 7
LEADS = list(range(3, HORIZON_HOURS + 1, 3))        # hours ahead that are downloaded

# variable -> name in the CarbonCast file names, and column in the aggregated file
AVG_FILE = {"wind": "WIND_SPEED", "temp": "TEMP", "dpt": "DPT", "dswrf": "DSWRF", "pcp": "PCP"}
OUT_COL = {"wind": "forecast_avg_wind_speed_wMean", "temp": "forecast_avg_temperature_wMean",
           "dpt": "forecast_avg_dewpoint_wMean", "dswrf": "forecast_avg_dswrf_wMean",
           "pcp": "forecast_avg_precipitation_wMean"}
VARS = list(OUT_COL)

def interval_start(lead: int) -> int:
    """Start of the GFS bucket ending at lead: 0-3, 0-6, 6-9, 6-12, ..."""
    return (lead - 1) // 6 * 6


# --- Regional means ---------------------------------------------------------------------------
def earth_radius(lat: np.ndarray) -> np.ndarray:
    # WGS84 radius at geodetic latitude (Adapted CarbonCast implementation from src/weather/dataCollectionScript.py)
    a, b = 6378137, 6356752.3142
    e2 = 1 - (b**2 / a**2)
    lat_gc = np.arctan((1 - e2) * np.tan(np.deg2rad(lat)))
    return (a * (1 - e2) ** 0.5) / (1 - (e2 * np.cos(lat_gc) ** 2)) ** 0.5

def area_grid(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    # grid-cell areas in m^2, shape (lat, lon)  (Adapted CarbonCast implementation from src/weather/dataCollectionScript.py)
    xlon, ylat = np.meshgrid(lon, lat)
    R = earth_radius(ylat)
    dy = np.deg2rad(np.gradient(ylat, axis=0)) * R
    dx = np.deg2rad(np.gradient(xlon, axis=1)) * R * np.cos(np.deg2rad(ylat))
    return dy * dx

def crop_bbox(values: np.ndarray, lat: np.ndarray, lon: np.ndarray, bbox: Bounding_box):
    # values (lat, lon) on a global grid -> sub-grid inside bbox; handles 0..360 longitudes and the 0° seam
    lon180 = ((lon + 180) % 360) - 180
    order = np.argsort(lon180)
    lon180, values = lon180[order], values[:, order]
    in_lat = (lat >= bbox.slat) & (lat <= bbox.nlat)
    in_lon = (lon180 >= bbox.wlon) & (lon180 <= bbox.elon)
    return values[np.ix_(in_lat, in_lon)], lat[in_lat], lon180[in_lon]

def regional_mean(values: np.ndarray, lat: np.ndarray, lon: np.ndarray, bbox: Bounding_box) -> float:
    """Mean over the bounding box, weighted by the area of the grid cells."""
    sub, sub_lat, sub_lon = crop_bbox(values, lat, lon, bbox)
    area = np.abs(area_grid(sub_lat, sub_lon))
    return float(np.nansum(sub * area) / np.sum(area[~np.isnan(sub)]))


# --- Downloading one day ----------------------------------------------------------------------
# A GFS file holds hundreds of fields. Its .idx file lists where each one starts, so only the needed bytes are downloaded.
Field = tuple[str, str, str]            # variable, level and time, as written in the .idx file

def wanted_fields(lead: int) -> dict[str, Field]:
    bucket = f"{interval_start(lead)}-{lead} hour"
    return {"u":     ("UGRD", "10 m above ground", f"{lead} hour fcst"),
            "v":     ("VGRD", "10 m above ground", f"{lead} hour fcst"),
            "temp":  ("TMP", "2 m above ground", f"{lead} hour fcst"),
            "dpt":   ("DPT", "2 m above ground", f"{lead} hour fcst"),
            "dswrf": ("DSWRF", "surface", f"{bucket} ave fcst"),
            "pcp":   ("APCP", "surface", f"{bucket} acc fcst")}

def parse_idx(idx_text: str) -> dict[Field, str]:
    """The HTTP byte range of every field. Lines look like "12:345678:d=2024010100:TMP:2 m above ground:3 hour fcst:"."""
    lines = [line.split(":") for line in idx_text.strip().splitlines()]
    ends = [str(int(line[1]) - 1) for line in lines[1:]] + [""]         # the last field goes to the end of the file
    return {(line[3], line[4], line[5]): f"bytes={line[1]}-{end}" for line, end in zip(lines, ends)}

def find_gfs_file(session: requests.Session, day: pd.Timestamp, lead: int) -> tuple[str, str]:
    """URL and .idx text of the 00 UTC run's file for one lead. The folder in the bucket has changed over time."""
    for folder in (f"gfs.{day:%Y%m%d}/00/atmos", f"gfs.{day:%Y%m%d}/00"):
        url = f"{GFS_BUCKET}/{folder}/gfs.t00z.pgrb2.{GFS_RESOLUTION}.f{lead:03d}"
        r = session.get(url + ".idx", timeout=60)
        if r.ok:
            return url, r.text
    raise FileNotFoundError(f"GFS {day:%Y-%m-%d} f{lead:03d} not on AWS")

def download_field(session: requests.Session, url: str, byte_range: str, path: Path):
    def call():
        r = session.get(url, headers={"Range": byte_range}, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    with_retries(call, f"GFS {path.name}", attempts=4)

def read_grib_field(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Values (lat, lon), latitudes and longitudes."""
    import xarray as xr
    with xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""}) as ds:
        da = ds[list(ds.data_vars)[0]].load()
        return np.squeeze(da.values), da.latitude.values, da.longitude.values

def download_day(day: pd.Timestamp, bboxes: dict[str, Bounding_box]) -> dict[str, dict[str, dict[int, float]]]:
    """{region: {variable: {lead: regional mean}}} of one 00 UTC run. Each field is downloaded and decoded once for all regions."""
    session = make_session(GFS_WORKERS)
    means = {region: {v: {} for v in VARS} for region in bboxes}
    # Windows can keep a GRIB file open for a moment: that should not fail the day
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        paths = {(lead, name): Path(tmp) / f"{day:%Y%m%d}_{lead:03d}_{name}.grib2" for lead in LEADS for name in wanted_fields(lead)}
        jobs = []
        for lead in LEADS:
            url, idx_text = find_gfs_file(session, day, lead)
            byte_ranges = parse_idx(idx_text)
            jobs += [(url, byte_ranges[field], paths[lead, name]) for name, field in wanted_fields(lead).items()]
        with ThreadPoolExecutor(GFS_WORKERS) as pool:
            list(pool.map(lambda job: download_field(session, *job), jobs))

        for lead in LEADS:              # decode one lead at a time (global 0.25° fields are large)
            fields = {}
            for name in wanted_fields(lead):
                fields[name], lat, lon = read_grib_field(paths[lead, name])
            fields["wind"] = np.sqrt(fields.pop("u")**2 + fields.pop("v")**2)
            for region, bbox in bboxes.items():
                for v in VARS:
                    means[region][v][lead] = regional_mean(fields[v], lat, lon, bbox)
    return means


# --- From the cached days to the output files -------------------------------------------------
def cache_file(out: Path, day: pd.Timestamp) -> Path:
    return out / "weather_data" / "gfs_cache" / f"{day:%Y%m%d}.json"

def load_cache(days: pd.DatetimeIndex, out: Path) -> dict[str, pd.DataFrame]:
    """{variable: table with a row per day and a column per lead}. A missing day copies the previous one."""
    runs = {day: json.loads(cache_file(out, day).read_text()) for day in days if cache_file(out, day).exists()}
    missing = [day.date() for day in days if day not in runs]
    if missing:
        print(f"{len(missing)} day(s) of weather missing -> previous day's values used: {', '.join(map(str, missing[:5]))}"
              + (", ..." if len(missing) > 5 else ""))
    tables = {}
    for v in VARS:
        table = pd.DataFrame.from_dict({day: run[v] for day, run in runs.items()}, orient="index")
        table.columns = table.columns.astype(int)       # JSON keys are text
        tables[v] = table.reindex(index=days, columns=LEADS).astype(float).ffill().bfill()
    return tables

def avg_column(v: str, lead: int) -> str:
    if v in ("dswrf", "pcp"):
        return f"{interval_start(lead)}-{lead} hr {'avg' if v == 'dswrf' else 'acc'}"
    return f"{lead} hr fcst"

def write_avg_csvs(tables: dict[str, pd.DataFrame], region: str, folder: Path):
    """The files CarbonCast's dataCollectionScript.py writes, with the same columns. Only CarbonCast's own scripts read them."""
    for v, table in tables.items():
        table.rename(columns=lambda lead: avg_column(v, lead)).to_csv(folder / f"{region}_AVG_{AVG_FILE[v]}.csv", index_label="datetime")

def build_hourly_blocks(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """168 hourly rows per day's run, with the logic of CarbonCast's src/weather/cleanWeatherData.py:
    hour 0 is the previous run's 24-hour forecast, and each lead's value is used for the 3 hours up to it."""
    days = tables[VARS[0]].index
    columns = {}
    for v in VARS:
        values = tables[v].to_numpy()                               # (day, lead)
        hour_0 = np.r_[values[0, 0], values[:-1, LEADS.index(24)]]      # the first run has no previous one
        later_hours = np.repeat(values, 3, axis=1)[:, :-1]
        columns[OUT_COL[v]] = np.column_stack([hour_0, later_hours]).ravel()
    times = [day + pd.Timedelta(hours=h) for day in days for h in range(HORIZON_HOURS)]
    return pd.DataFrame(columns, index=pd.DatetimeIndex(times, name="datetime"))

def shift_to_model_input(hourly: pd.DataFrame) -> pd.DataFrame:
    """CarbonCast's model input: each run's values are moved onto the preceding day's timestamps."""
    return hourly.shift(-HORIZON_HOURS).iloc[:-HORIZON_HOURS].rename_axis("UTC time")
