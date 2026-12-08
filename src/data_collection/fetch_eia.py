# Generation and interchange of the US regions, from EIA-930 (https://www.eia.gov/opendata/)
import pandas as pd
from .download_utils import make_session, month_chunks
from .regions import RegionData

PAGE_ROWS = 5000        # the most rows EIA returns per request

EIA_FUEL_MAP: dict[str, str | None] = {
    "COL": "coal", "NG": "nat_gas", "NUC": "nuclear", "OIL": "oil", "WAT": "hydro",
    "SUN": "solar", "WND": "wind", "GEO": "geothermal", "OTH": "other", "UNK": "unknown",
    "BAT": None, "PS": None, "SNB": None, "OES": None}      # storage: not generation -> dropped

class EIA_Fetcher:
    def __init__(self, api_key: str):
        assert api_key, "Set EIA_API_KEY (https://www.eia.gov/opendata/)"
        self.api_key = api_key
        self.session = make_session()

    def _query(self, route: str, facet: str, region_code: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """All rows of an hourly EIA-930 table for one region, requested month by month and page by page."""
        rows = []
        for s, e in month_chunks(start, end):
            offset = 0
            while True:
                params = {"api_key": self.api_key, "frequency": "hourly", "data[0]": "value",
                          f"facets[{facet}][]": region_code,
                          "start": s.strftime("%Y-%m-%dT%H"), "end": (e - pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H"),
                          "sort[0][column]": "period", "sort[0][direction]": "asc",
                          "offset": offset, "length": PAGE_ROWS}
                r = self.session.get(f"https://api.eia.gov/v2/electricity/rto/{route}/data/", params=params, timeout=120)
                r.raise_for_status()
                response = r.json()["response"]
                page = response.get("data", [])
                rows += page
                offset += len(page)
                if not page or offset >= int(response.get("total", 0)):
                    break
        if not rows:
            raise RuntimeError(f"EIA returned no {route} for {region_code}")
        df = pd.DataFrame(rows)
        df["period"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df

    def fetch_generation(self, region: RegionData, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        df = self._query("fuel-type-data", "respondent", region.code, start, end)
        unknown = sorted(set(df["fueltype"]) - set(EIA_FUEL_MAP))
        if unknown:
            print("  Unmapped EIA fuel types (counted as 'other'):", unknown)
        df["source"] = df["fueltype"].map(lambda fuel: EIA_FUEL_MAP.get(fuel, "other"))
        return df.dropna(subset="source").pivot_table(index="period", columns="source", values="value", aggfunc="sum")

    def fetch_interchange(self, region: RegionData, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        # EIA-930 reports one net value per neighbour and hour: positive = export from `fromba` to `toba`, negative = import
        df = self._query("interchange-data", "fromba", region.code, start, end)
        net = df.pivot_table(index="period", columns="toba", values="value", aggfunc="sum")
        imports = (-net).clip(lower=0).add_suffix("_import")
        exports = net.clip(lower=0).add_suffix("_export")
        return pd.concat([imports, exports], axis=1)
