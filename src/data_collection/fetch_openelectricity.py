# Generation and interchange of the Australian regions, from Open Electricity (National Electricity Market)
# The openelectricity package is imported where it is used, so the other providers work without it.
import pandas as pd
from .download_utils import month_chunks, with_retries
from .regions import RegionData

NEM_OFFSET = pd.Timedelta(hours=10)     # the API works in market time, UTC+10 all year

# start of a fuel tech's name -> source. Others (battery, pumps, imports/exports, ...) are not generation -> dropped
FUELTECH_PREFIXES = {"coal": "coal", "gas": "nat_gas", "distillate": "oil", "oil": "oil", "hydro": "hydro", "wind": "wind",
                     "solar": "solar", "bioenergy": "biomass", "biomass": "biomass", "nuclear": "nuclear"}

def map_fueltech(fueltech: str) -> str | None:
    return next((source for prefix, source in FUELTECH_PREFIXES.items() if str(fueltech).lower().startswith(prefix)), None)

def first_column(df: pd.DataFrame, *names: str) -> str:
    """The first of names that is a column of df."""
    for name in names:
        if name in df.columns:
            return name
    raise RuntimeError(f"Open Electricity returned none of the columns {names}, only {list(df.columns)}")

class OpenElectricity_Fetcher:
    def __init__(self, api_key: str):
        assert api_key, "Set OPENELECTRICITY_API_KEY (https://platform.openelectricity.org.au)"
        from openelectricity import OEClient
        self.client = OEClient(api_key=api_key)

    def _query(self, query, metric, region: RegionData, start: pd.Timestamp, end: pd.Timestamp, **grouping) -> pd.DataFrame:
        """The region's hourly values of a metric, requested month by month with one of the client's methods.
        Columns: interval (UTC), value, and those of the grouping."""
        parts = []
        for s, e in month_chunks(start, end):
            response = with_retries(lambda: query(network_code="NEM", metrics=[metric], interval="1h",
                                                  date_start=(s + NEM_OFFSET).to_pydatetime(),
                                                  date_end=(e + NEM_OFFSET).to_pydatetime(),
                                                  primary_grouping="network_region", **grouping),
                                    f"Open Electricity {metric.value} {region.code} {s.date()}")
            df = response.to_pandas()
            in_region = df[first_column(df, "network_region", "region")].str.upper() == region.code
            parts.append(df[in_region].rename(columns={first_column(df, metric.value, "value"): "value"}))
        df = pd.concat(parts)
        times = pd.to_datetime(df["interval"])
        df["interval"] = times - NEM_OFFSET if times.dt.tz is None else times.dt.tz_convert("UTC").dt.tz_localize(None)
        return df

    def fetch_generation(self, region: RegionData, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        from openelectricity.types import DataMetric
        df = self._query(self.client.get_network_data, DataMetric.POWER, region, start, end, secondary_grouping="fueltech")
        df["source"] = df["fueltech"].map(map_fueltech)
        print("  Fuel techs left out:", sorted(df.loc[df["source"].isna(), "fueltech"].unique()))
        return df.dropna(subset="source").pivot_table(index="interval", columns="source", values="value", aggfunc="sum")

    def fetch_interchange(self, region: RegionData, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        # The API gives the region's total flows, not split by neighbouring region
        from openelectricity.types import MarketMetric
        columns = {}
        for column, metric in (("NEM_import", MarketMetric("flow_imports")), ("NEM_export", MarketMetric("flow_exports"))):
            flow = self._query(self.client.get_market, metric, region, start, end).set_index("interval")["value"]
            flow = pd.to_numeric(flow, errors="coerce").abs()           # exports may be reported as negative
            columns[column] = flow[~flow.index.duplicated()].sort_index()
        return pd.DataFrame(columns)
