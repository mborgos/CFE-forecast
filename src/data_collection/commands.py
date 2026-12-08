# Downloads regional electricity generation, interchange and GFS weather data
# File names, column names, source order, emission factors and the weather post-processing follow CarbonCast
# (https://github.com/carbonfirst/CarbonCast, Apache License 2.0). Parts adapted from CarbonCast are marked here and in
# fetch_weather.py.
#
# This file has the three commands and the cleaning of the electricity data. The downloads are in fetch_*.py,
# the regions in regions.py, the settings in download_utils.py.
import json, time
from collections.abc import Callable
from functools import cache
from pathlib import Path
import click
import numpy as np
import pandas as pd
from . import fetch_weather
from .download_utils import (EIA_API_KEY, END_TS, ENTSOE_API_KEY, OPENELECTRICITY_API_KEY, REGION_NAMES, START_TS,
                             region_dir, with_retries)
from .fetch_eia import EIA_Fetcher
from .fetch_entsoe import Entsoe_Fetcher
from .fetch_openelectricity import OpenElectricity_Fetcher
from .regions import REGIONS_DATA_MAP, SOURCE_ORDER

HOURS = pd.date_range(START_TS, END_TS, freq="h", inclusive="left", name="UTC time")
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# Emission factors (gCO2eq/kWh) and the SE exception: from CarbonCast src/carbonIntensityCalculator.py
CEF_LIFECYCLE: dict[str, float] = {"coal": 820, "biomass": 230, "nat_gas": 490, "geothermal": 38, "hydro": 24, "nuclear": 12,
                 "oil": 650, "solar": 45, "unknown": 700, "other": 700, "wind": 11}
CEF_DIRECT: dict[str, float] = {"coal": 760, "biomass": 0, "nat_gas": 370, "geothermal": 0, "hydro": 0, "nuclear": 0,
                 "oil": 406, "solar": 0, "unknown": 575, "other": 575, "wind": 0}
CEF_LIFECYCLE_SE = {**CEF_LIFECYCLE, "unknown": 292.9, "other": 292.9}   # special case for SE


@click.group()
def main():
    pass

@cache
def get_fetcher(provider: str) -> EIA_Fetcher | Entsoe_Fetcher | OpenElectricity_Fetcher:
    """One fetcher per provider, shared by its regions. Each has fetch_generation (one column per source) and
    fetch_interchange (columns <neighbour>_import and <neighbour>_export, both >= 0): hourly, UTC, MW."""
    if provider == "eia":
        return EIA_Fetcher(EIA_API_KEY)
    if provider == "entsoe":
        return Entsoe_Fetcher(ENTSOE_API_KEY)
    return OpenElectricity_Fetcher(OPENELECTRICITY_API_KEY)

def for_each_region(what: str, download: Callable[[str], None]):
    """download(region) for every region. One that fails does not stop the others, but is reported at the end."""
    failed = []
    for region in REGION_NAMES:
        print(region)
        try:
            download(region)
        except Exception as ex:
            print(f"{region} FAILED: {ex}")
            failed.append(region)
    if failed:
        raise SystemExit(f"{what} data failed for: {', '.join(failed)}")

def fill_gaps(raw: pd.DataFrame) -> pd.DataFrame:
    """Every hour of the period, without negative values. Gaps are interpolated for up to 3 hours, then repeat the last value."""
    df = raw.set_axis(pd.DatetimeIndex(raw.index))
    df = df[~df.index.duplicated()].reindex(HOURS)
    print(f"{len(df)} hours, {df.isna().all(axis=1).sum()} hours had no data at all and were filled")
    return df.clip(lower=0).interpolate(limit=3, limit_area="inside").ffill().bfill().fillna(0)

def drop_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[:, (df != 0).any()]

def write_csv(df: pd.DataFrame, path: Path, time_format: str = TIME_FORMAT):
    df.set_axis(df.index.strftime(time_format)).to_csv(path, index_label="UTC time")


# --- Electricity generation -------------------------------------------------------------------
def clean_generation(raw: pd.DataFrame, source_order: list[str] | None) -> pd.DataFrame:
    """source_order: the sources CarbonCast uses for this region, None if it does not have the region."""
    df = fill_gaps(raw)
    if source_order is None:
        return drop_empty_columns(df).round(2)
    extra = [c for c in df.columns if c not in source_order]
    missing = [c for c in source_order if c not in df.columns]
    if extra:
        print("Sources not in CarbonCast's list for this region (kept at the end):", extra)
    if missing:
        print("CarbonCast sources with no data in this period (filled with 0):", missing)
    return df.reindex(columns=source_order + extra, fill_value=0.0).round(2)

def carbon_intensity(gen: pd.DataFrame, factors: dict[str, float]) -> pd.Series:
    total = gen.sum(axis=1).replace(0, np.nan)
    return ((gen * pd.Series(factors)[gen.columns]).sum(axis=1) / total).ffill().round(2)

def write_emissions(gen: pd.DataFrame, factors: dict[str, float], path: Path):
    df = gen.reset_index()
    df["UTC time"] = df["UTC time"].dt.strftime(TIME_FORMAT)
    df.insert(1, "carbon_intensity", carbon_intensity(gen, factors).to_numpy())
    df.to_csv(path)                     # with a leading unnamed index column, like CarbonCast

def download_generation(region: str):
    info, out = REGIONS_DATA_MAP[region], region_dir(region)
    raw = get_fetcher(info.provider).fetch_generation(info, START_TS, END_TS)
    raw.to_csv(out / f"{region}_generation_raw.csv")
    gen = clean_generation(raw, SOURCE_ORDER.get(region))
    write_emissions(gen, CEF_LIFECYCLE_SE if region == "SE" else CEF_LIFECYCLE, out / f"{region}_lifecycle_emissions.csv")
    write_emissions(gen, CEF_DIRECT, out / f"{region}_direct_emissions.csv")
    # only for CarbonCast's own scripts: carbonIntensityCalculator.py -r, and firstTierForecasts.py
    write_csv(gen, out / f"{region}.csv")
    write_csv(gen, out / "fuel_forecast" / f"{region}_clean.csv", "%Y-%m-%dT%H:%M")

@main.command()
def electricity():
    """Download the generation per source, and compute the carbon intensity -> <REGION>_lifecycle_emissions.csv and others"""
    for_each_region("Electricity", download_generation)


# --- Interchange (imports and exports between regions) ----------------------------------------
def clean_interchange(raw: pd.DataFrame) -> pd.DataFrame:
    df = drop_empty_columns(fill_gaps(raw))         # drops borders with no flow in this period
    imports = sorted(c for c in df.columns if c.endswith("_import"))
    exports = sorted(c for c in df.columns if c.endswith("_export"))
    print("neighbours:", sorted({c.rsplit("_", 1)[0] for c in imports + exports}))
    df = df[imports + exports]
    df["total_import"] = df[imports].sum(axis=1)
    df["total_export"] = df[exports].sum(axis=1)
    df["net_import"] = df["total_import"] - df["total_export"]      # > 0: region is a net importer
    return df.round(2)

def download_interchange(region: str):
    info, out = REGIONS_DATA_MAP[region], region_dir(region)
    raw = get_fetcher(info.provider).fetch_interchange(info, START_TS, END_TS)
    if raw.empty:
        raise RuntimeError("no interchange data returned")
    raw.to_csv(out / f"{region}_interchange_raw.csv")
    write_csv(clean_interchange(raw), out / f"{region}_interchange.csv")

@main.command()
def interchange():
    """Download imports/exports between each region and its neighbours -> <REGION>_interchange.csv"""
    for_each_region("Interchange", download_interchange)


# --- Weather ----------------------------------------------------------------------------------
def download_weather_day(day: pd.Timestamp, outs: dict[str, Path]):
    """Save the day's regional means to the cache of every region that does not have them yet."""
    todo = {region: REGIONS_DATA_MAP[region].bbox for region, out in outs.items() if not fetch_weather.cache_file(out, day).exists()}
    if not todo:
        return
    print(f"downloading day {day.date()} ({len(todo)} regions)")
    started = time.time()
    try:
        means = with_retries(lambda: fetch_weather.download_day(day, todo), f"GFS {day.date()}")
    except Exception as ex:
        print(f"FAILED: {day.date()}: {ex}")
        return
    for region, data in means.items():
        fetch_weather.cache_file(outs[region], day).write_text(json.dumps(data))
    print(f"done in {time.time() - started:.0f}s")

def write_weather(region: str, days: pd.DatetimeIndex, out: Path):
    tables = fetch_weather.load_cache(days, out)
    hourly = fetch_weather.build_hourly_blocks(tables)
    hourly.to_csv(out / "weather_data" / f"{region}_aggregated_weather_data.csv")
    fetch_weather.shift_to_model_input(hourly).to_csv(out / f"{region}_weather_forecast.csv")
    fetch_weather.write_avg_csvs(tables, region, out / "weather_data")

@main.command()
def weather():
    """Download the GFS forecasts, averaged over each region -> weather_data/<REGION>_aggregated_weather_data.csv and others"""
    days = pd.date_range(START_TS.normalize(), END_TS.normalize() + pd.Timedelta(days=1), freq="D")
    if days[0] < fetch_weather.FIRST_DAY:
        print(f"WARNING: AWS holds GFS 0.25° only from {fetch_weather.FIRST_DAY.date()}.")
        return
    outs = {region: region_dir(region) for region in REGION_NAMES}
    for day in days:
        download_weather_day(day, outs)
    for region, out in outs.items():
        write_weather(region, days, out)
