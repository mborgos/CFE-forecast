# Generation and interchange of the European regions, from the ENTSO-E Transparency Platform
# The entsoe package is imported where it is used, so the other providers work without it.
import pandas as pd
from .download_utils import month_chunks, with_retries
from .regions import RegionData

ENTSOE_MAP = {
    "Biomass": "biomass", "Waste": "biomass",
    "Fossil Brown coal/Lignite": "coal", "Fossil Hard coal": "coal", "Fossil Coal-derived gas": "coal",
    "Fossil Peat": "coal", "Fossil Oil shale": "coal",
    "Fossil Gas": "nat_gas", "Fossil Oil": "oil", "Nuclear": "nuclear", "Geothermal": "geothermal",
    "Hydro Run-of-river and poundage": "hydro", "Hydro Water Reservoir": "hydro", "Hydro Pumped Storage": "hydro",
    "Solar": "solar", "Wind Onshore": "wind", "Wind Offshore": "wind",
    "Other": "unknown", "Other renewable": "unknown", "Marine": "unknown",
    "Energy storage": None,         # not generation -> dropped
}

def to_hourly_utc(df: pd.DataFrame) -> pd.DataFrame:
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC").tz_localize(None)
    return df.resample("h").mean()

def join_months(parts: list[pd.DataFrame]) -> pd.DataFrame:
    df = pd.concat(parts).sort_index()
    return df[~df.index.duplicated()]           # month edges can repeat an hour

class Entsoe_Fetcher:
    def __init__(self, api_key: str):
        assert api_key, "Set ENTSOE_API_KEY"
        from entsoe.entsoe import EntsoePandasClient
        self.client = EntsoePandasClient(api_key=api_key)

    def _query_months(self, query, what: str, start: pd.Timestamp, end: pd.Timestamp, no_data: tuple) -> list[pd.DataFrame]:
        """query(start=, end=) for each month, as hourly UTC tables. Months that raise one of the no_data errors are left out."""
        parts = []
        for s, e in month_chunks(start, end):
            try:
                df = with_retries(lambda: query(start=s.tz_localize("UTC"), end=e.tz_localize("UTC")),
                                  f"ENTSO-E {what} {s.date()}", give_up_on=no_data)
            except no_data:
                continue
            parts.append(to_hourly_utc(pd.DataFrame(df)))        # can be a Series
        return parts

    def fetch_generation(self, region: RegionData, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        from entsoe.exceptions import NoMatchingDataError
        def query(start, end):
            try:
                df = pd.DataFrame(self.client.query_generation(region.code, start=start, end=end))      # can be a Series
            except NoMatchingDataError:
                print(f"  ENTSO-E {region.code} {start.date()}: no data")
                raise
            if isinstance(df.columns, pd.MultiIndex):       # (type, "Actual Aggregated" or "Actual Consumption")
                df = df.loc[:, df.columns.get_level_values(1) == "Actual Aggregated"].droplevel(1, axis=1)
            return df

        parts = self._query_months(query, region.code, start, end, no_data=(NoMatchingDataError,))
        if not parts:
            raise RuntimeError(f"ENTSO-E returned no generation for {region.code}")
        raw = join_months(parts)
        unknown = sorted(set(raw.columns) - set(ENTSOE_MAP))
        if unknown:
            print("  Unmapped ENTSO-E types (counted as 'unknown'):", unknown)
        raw = raw[[c for c in raw.columns if ENTSOE_MAP.get(c, "unknown") is not None]]
        return raw.T.groupby([ENTSOE_MAP.get(c, "unknown") for c in raw.columns]).sum(min_count=1).T

    def fetch_interchange(self, region: RegionData, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        # Physical flows in both directions between the region's zones and every neighbouring zone that entsoe-py knows.
        # Borders between the region's own zones are skipped.
        from entsoe.exceptions import NoMatchingDataError, InvalidBusinessParameterError
        from entsoe.mappings import NEIGHBOURS
        zones = region.flow_zones or (region.code,)
        borders = [(zone, neighbour) for zone in zones for neighbour in NEIGHBOURS.get(zone, []) if neighbour not in zones]
        flows: dict[tuple[str, str], pd.Series] = {}        # (column, own zone) -> MW
        for zone, neighbour in borders:
            for direction, sender, receiver in (("export", zone, neighbour), ("import", neighbour, zone)):
                def query(start, end):
                    return self.client.query_crossborder_flows(sender, receiver, start=start, end=end)
                # a border can be inactive in this period (e.g. the old DE_AT_LU zone)
                parts = self._query_months(query, f"flow {sender}->{receiver}", start, end,
                                           no_data=(NoMatchingDataError, InvalidBusinessParameterError))
                if parts:
                    flows[f"{neighbour}_{direction}", zone] = join_months(parts).iloc[:, 0]
        if not flows:
            raise RuntimeError(f"ENTSO-E returned no flows for {region.code}")
        # several own zones bordering the same neighbour (e.g. SE_1 and SE_3 -> FI) are summed
        return pd.DataFrame(flows).T.groupby(level=0).sum(min_count=1).T
