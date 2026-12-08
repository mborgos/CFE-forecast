# Generation and interchange of the Australian regions, from AEMO (National Electricity Market)
import io, re, zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
import pandas as pd
from .download_utils import OUT_DIR, make_session, with_retries
from .regions import RegionData

NEMWEB = "https://nemweb.com.au"
NEM_OFFSET = pd.Timedelta(hours=10)     # AEMO's files are in market time, UTC+10 all year
AEMO_WORKERS = 4                        # parallel downloads of the per-interval files
AEMO_CACHE = OUT_DIR / "aemo_cache"

@dataclass(frozen=True)
class AemoTable:
    archive: str        # name in the monthly archives
    rows: str           # what its rows in the CSV files start with, after I (header) or D (data)
    reports: str        # folder in Reports/Archive and Reports/Current
    prefix: str         # of the file names in these folders, before the date
    report_days: int    # days covered by one file in Reports/Archive
    time: str           # columns: the end of the interval, the unit, interconnector or region, and MW
    id: str
    value: str
    minutes: int        # length of an interval

AEMO_UNITS = AemoTable("DISPATCH_UNIT_SCADA", "DISPATCH,UNIT_SCADA", "Dispatch_SCADA", "PUBLIC_DISPATCHSCADA", 1,
                       "SETTLEMENTDATE", "DUID", "SCADAVALUE", 5)
AEMO_FLOWS = AemoTable("DISPATCHINTERCONNECTORRES", "DISPATCH,INTERCONNECTORRES", "DispatchIS_Reports", "PUBLIC_DISPATCHIS", 1,
                       "SETTLEMENTDATE", "INTERCONNECTORID", "METEREDMWFLOW", 5)
AEMO_ROOFTOP = AemoTable("ROOFTOP_PV_ACTUAL", "ROOFTOP,ACTUAL", "ROOFTOP_PV/ACTUAL", "PUBLIC_ROOFTOP_PV_ACTUAL_MEASUREMENT", 7,
                         "INTERVAL_DATETIME", "REGIONID", "POWER", 30)

# CO2E_ENERGY_SOURCE of a generating unit, in lower case -> source
AEMO_FUEL_MAP: dict[str, str | None] = {
    "black coal": "coal", "brown coal": "coal", "other solid fossil fuels": "coal",
    "natural gas (pipeline)": "nat_gas", "coal seam methane": "nat_gas", "coal mine waste gas": "nat_gas", "ethane": "nat_gas",
    "diesel oil": "oil", "kerosene - non aviation": "oil", "hydro": "hydro", "solar": "solar", "wind": "wind",
    "bagasse": "biomass", "biomass and industrial materials": "biomass", "landfill biogas methane": "biomass",
    "other biofuels": "biomass", "primary solid biomass fuels": "biomass",
    "battery storage": None}       # storage: not generation -> dropped
AEMO_UNIT_SOURCES = {"TULLYSM1": "biomass"}     # units with no energy source in AEMO's tables (here a sugar mill)

def read_aemo_zip(content: bytes, rows: str) -> pd.DataFrame:
    """The rows of one table in a zip file that holds CSV files, or zip files of them. One CSV can hold several tables."""
    parts = []
    header, data = f"I,{rows},".encode(), f"D,{rows},".encode()
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        for name in z.namelist():
            if name.lower().endswith(".zip"):
                parts.append(read_aemo_zip(z.read(name), rows))
            else:
                lines = [line for line in z.read(name).splitlines() if line.startswith((header, data))]
                if len(lines) > 1:
                    parts.append(pd.read_csv(io.BytesIO(b"\n".join(lines)), low_memory=False))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

def aemo_hourly(df: pd.DataFrame, table: AemoTable) -> pd.DataFrame:
    """Hourly means in MW: one row per UTC hour (labelled by its start), one column per id."""
    if "TYPE" in df.columns:                        # rooftop solar: AEMO's best estimate, not the satellite one
        df = df[df["TYPE"] == "MEASUREMENT"]
    start = pd.to_datetime(df[table.time], format="%Y/%m/%d %H:%M:%S") - pd.Timedelta(minutes=table.minutes) - NEM_OFFSET
    return df[table.value].groupby([start.dt.floor("h").rename("UTC time"), df[table.id]]).mean().unstack()

class AEMO_Fetcher:
    def __init__(self):
        self.session = make_session(AEMO_WORKERS)

    def _get(self, url: str) -> bytes:
        def call():
            r = self.session.get(url, timeout=300)
            r.raise_for_status()
            return r.content
        return with_retries(call, f"AEMO {url.rsplit('/', 1)[-1]}")

    @cache
    def _list(self, folder: str) -> list[str]:
        """The links in a folder, none if there is no such folder."""
        def call():
            r = self.session.get(f"{NEMWEB}/{folder}/", timeout=120)
            if r.status_code == 404:
                return ""
            r.raise_for_status()
            return r.text
        page = with_retries(call, f"AEMO {folder}")
        return [NEMWEB + href for href in re.findall(r'href="(/[^"]+\.zip)"', page, flags=re.IGNORECASE)]

    def _month_files(self, name: str, month: pd.Period) -> list[str]:
        """A table's files in a monthly archive: PUBLIC_DVD_<name>_... until July 2024, then PUBLIC_ARCHIVE#<name>#FILE01#..."""
        folder = f"Data_Archive/Wholesale_Electricity/MMSDM/{month.year}/MMSDM_{month.year}_{month.month:02d}/MMSDM_Historical_Data_SQLLoader/DATA"
        pattern = re.compile(rf"/PUBLIC_(DVD_{name}_|ARCHIVE(#|%23){name}(#|%23)FILE\d+(#|%23))\d+\.zip$", re.IGNORECASE)
        return [url.replace("#", "%23") for url in self._list(folder) if pattern.search(url)]

    def _cached(self, name: str, urls: list[str], table: AemoTable) -> pd.DataFrame:
        path = AEMO_CACHE / f"{table.archive}_{name}.csv"
        if not path.exists():
            print(f"  AEMO {table.archive} {name}")
            hourly = aemo_hourly(pd.concat([read_aemo_zip(self._get(url), table.rows) for url in urls]), table)
            AEMO_CACHE.mkdir(parents=True, exist_ok=True)
            hourly.round(3).to_csv(path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)      # an interrupted run leaves no half-written file
        return pd.read_csv(path, index_col=0, parse_dates=True)

    @cache
    def _load(self, table: AemoTable, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """aemo_hourly of a table for every id, from start to end (UTC, end excluded)."""
        done, last = start + NEM_OFFSET, end + NEM_OFFSET       # market time; `done`: what is before it is loaded
        parts = []
        for month in pd.period_range(done, last - pd.Timedelta(hours=1), freq="M"):
            urls = self._month_files(table.archive, month)
            if not urls:
                break
            parts.append(self._cached(str(month), urls, table))
            done = (month + 1).start_time
        if done < last:
            for url in sorted(self._list(f"Reports/Archive/{table.reports}")):
                match = re.search(rf"/{table.prefix}_(\d{{8}})\.zip$", url, re.IGNORECASE)
                if not match:
                    continue
                day = pd.Timestamp(match[1])
                if day + pd.Timedelta(days=table.report_days) > done and day <= last:
                    if day > done:
                        raise RuntimeError(f"AEMO has no {table.archive} files from {done} to {day}")
                    parts.append(self._cached(f"{day:%Y-%m-%d}", [url], table))
                    done = day + pd.Timedelta(days=table.report_days)
        if done < last:
            urls = []
            for url in self._list(f"Reports/Current/{table.reports}"):
                match = re.search(rf"/{table.prefix}_(\d{{12}})(00)?_\d+\.zip$", url, re.IGNORECASE)
                if match and done <= pd.to_datetime(match[1], format="%Y%m%d%H%M") <= last + pd.Timedelta(hours=1):
                    urls.append(url)
            if urls:
                print(f"  AEMO {table.archive}: {len(urls)} files of the last days")
                with ThreadPoolExecutor(AEMO_WORKERS) as pool:
                    recent = pd.concat(pool.map(lambda url: read_aemo_zip(self._get(url), table.rows), urls))
                hourly = aemo_hourly(recent, table)
                complete = pd.to_datetime(recent[table.time]).max() - NEM_OFFSET
                parts.append(hourly[hourly.index + pd.Timedelta(hours=1) <= complete])      # the current hour is not over yet
        if not parts:
            raise RuntimeError(f"AEMO has no {table.archive} files from {start} to {end}")
        df = pd.concat(parts)
        df = df[~df.index.duplicated()].sort_index().loc[start:end - pd.Timedelta(hours=1)]     # files can overlap: the first has the whole hour
        if df.empty or df.index[-1] < end - pd.Timedelta(hours=1):
            print(f"  AEMO {table.archive}: no data yet after {df.index[-1] if len(df) else start} UTC, later hours repeat the last value")
        return df

    @cache
    def _registration(self, name: str) -> pd.DataFrame:
        """A registration table from the newest monthly archive. These tables keep the units that have closed."""
        this_month = pd.Timestamp.now().to_period("M")
        for month in (this_month - k for k in range(12)):
            urls = self._month_files(name, month)
            if urls:
                rows = f"{'MARKET_CONFIG' if name == 'INTERCONNECTOR' else 'PARTICIPANT_REGISTRATION'},{name}"
                return pd.concat([read_aemo_zip(self._get(url), rows) for url in urls])
        raise RuntimeError(f"AEMO table {name} not found")

    @cache
    def _units(self) -> pd.DataFrame:
        """Region and source (None: storage or not known) of each generating unit, by DUID. Pumps and other loads are left out."""
        latest = self._registration("DUDETAILSUMMARY").sort_values("START_DATE").drop_duplicates("DUID", keep="last")
        units = latest[latest["DISPATCHTYPE"] != "LOAD"].set_index("DUID")[["REGIONID"]]
        alloc = self._registration("DUALLOC")           # the generating sets of each unit; only the newest version counts
        newest = alloc.sort_values(["EFFECTIVEDATE", "VERSIONNO"]).drop_duplicates("DUID", keep="last")
        alloc = alloc.merge(newest[["DUID", "EFFECTIVEDATE", "VERSIONNO"]])
        fuel = self._registration("GENUNITS").set_index("GENSETID")["CO2E_ENERGY_SOURCE"].str.lower()
        unknown = sorted(set(fuel.dropna()) - set(AEMO_FUEL_MAP))
        if unknown:
            print("  Unmapped AEMO energy sources (counted as 'unknown'):", unknown)
        alloc["fuel"] = alloc["GENSETID"].map(fuel)
        alloc = alloc.dropna(subset="fuel")
        alloc["source"] = alloc["fuel"].map(lambda f: AEMO_FUEL_MAP.get(f, "unknown"))
        units["storage"] = units.index.isin(alloc.loc[alloc["source"].isna(), "DUID"])
        units["source"] = alloc.dropna(subset="source").drop_duplicates("DUID").set_index("DUID")["source"]
        for duid, source in AEMO_UNIT_SOURCES.items():
            units.loc[units.index == duid, "source"] = source
        return units

    def fetch_generation(self, region: RegionData, start: pd.Timestamp, end: pd.Timestamp):
        # the output of every unit in the region, summed by source, plus AEMO's estimate of rooftop solar
        units = self._units()
        units = units[units["REGIONID"] == region.code]
        output = self._load(AEMO_UNITS, start, end)
        output = output[output.columns.intersection(units.index)].clip(lower=0)     # below 0 a unit is consuming
        source = units["source"].reindex(output.columns)
        left_out = output.loc[:, source.isna() & ~units["storage"].reindex(output.columns)].mean()
        if (left_out > 0).any():
            print("  Units left out, AEMO gives no energy source (mean MW):", left_out[left_out > 0].round(1).to_dict())
        gen = output.loc[:, source.notna()].T.groupby(source.dropna()).sum().T
        rooftop = self._load(AEMO_ROOFTOP, start, end)[region.code].reindex(gen.index)
        gen["solar"] = rooftop + (gen["solar"] if "solar" in gen else 0)        # missing where the rooftop estimate is
        return gen

    def fetch_interchange(self, region: RegionData, start: pd.Timestamp, end: pd.Timestamp):
        # the metered flow of each interconnector: positive from REGIONFROM to REGIONTO, negative the other way
        links = self._registration("INTERCONNECTOR").set_index("INTERCONNECTORID")
        series: dict[str, pd.Series] = {}
        flows = self._load(AEMO_FLOWS, start, end).fillna(0)        # an interconnector that did not exist yet
        for name, flow in flows.items():
            from_region, to_region = links.loc[name, ["REGIONFROM", "REGIONTO"]]
            if region.code not in (from_region, to_region):
                continue
            neighbour, export = (to_region, flow) if region.code == from_region else (from_region, -flow)
            for column, mw in ((f"{neighbour}_import", (-export).clip(lower=0)), (f"{neighbour}_export", export.clip(lower=0))):
                series[column] = series[column] + mw if column in series else mw        # several interconnectors can join two regions
        return pd.DataFrame(series)
