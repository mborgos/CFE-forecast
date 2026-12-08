# The regions whose data can be downloaded: provider, weather bounding box, time zone and CarbonCast's source order
from dataclasses import dataclass

@dataclass
class Bounding_box:
    nlat: float
    slat: float
    wlon: float
    elon: float

@dataclass
class RegionData:
    provider: str
    code: str
    bbox: Bounding_box
    tz: str
    # ENTSO-E only: bidding zones used for cross-border flows, when they differ from `code`
    # (flows are published per bidding zone, e.g. Germany is DE_LU, Sweden is SE_1..SE_4).
    # Borders between zones listed here are internal and are skipped.
    flow_zones: tuple[str, ...] = ()

# --- US (EIA-930 balancing authorities) ---
US_REGIONS_DATA_MAP = {
    "CISO":  RegionData(provider="eia", code="CISO", bbox=Bounding_box(nlat=42, slat=32, wlon=-124.75, elon=-113.5),     tz="US/Pacific"),
    "PJM":   RegionData(provider="eia", code="PJM",  bbox=Bounding_box(nlat=43, slat=34.25, wlon=-91, elon=-73.5),       tz="US/Eastern"),
    "ERCO":  RegionData(provider="eia", code="ERCO", bbox=Bounding_box(nlat=36.5, slat=25.25, wlon=-104.5, elon=-93.25), tz="US/Central"),
    "ISNE":  RegionData(provider="eia", code="ISNE", bbox=Bounding_box(nlat=48, slat=40, wlon=-74.25, elon=-66.5),       tz="US/Eastern"),
    "NYISO": RegionData(provider="eia", code="NYIS", bbox=Bounding_box(nlat=45.5, slat=40, wlon=-80.25, elon=-71.25),    tz="US/Eastern"),
    "FPL":   RegionData(provider="eia", code="FPL",  bbox=Bounding_box(nlat=31.25, slat=24, wlon=-83.5, elon=-79.5),     tz="US/Eastern"),
    "BPAT":  RegionData(provider="eia", code="BPAT", bbox=Bounding_box(nlat=49.5, slat=39.5, wlon=-125.25, elon=-105.5), tz="US/Pacific"),
    "MISO":  RegionData(provider="eia", code="MISO", bbox=Bounding_box(nlat=50, slat=28.5, wlon=-107.75, elon=-81.75),   tz="US/Eastern"),
    "SWPP":  RegionData(provider="eia", code="SWPP", bbox=Bounding_box(nlat=49.5, slat=30.25, wlon=-107.75, elon=-89.5), tz="US/Central"),
    "SOCO":  RegionData(provider="eia", code="SOCO", bbox=Bounding_box(nlat=35.5, slat=29.25, wlon=-90.5, elon=-80.25),  tz="US/Central"),
}

# --- Europe (ENTSO-E areas) ---
EU_REGIONS_DATA_MAP = {
    "DE":     RegionData(provider="entsoe", code="DE",   bbox=Bounding_box(nlat=55.25, slat=47.25, wlon=5.75, elon=15),    tz="CET", flow_zones=("DE_LU",)),
    "NL":     RegionData(provider="entsoe", code="NL",   bbox=Bounding_box(nlat=53.5, slat=50.75, wlon=3.25, elon=7),      tz="CET"),
    "ES":     RegionData(provider="entsoe", code="ES",   bbox=Bounding_box(nlat=43.75, slat=36, wlon=-9.25, elon=3.5),     tz="CET"),
    "SE":     RegionData(provider="entsoe", code="SE",   bbox=Bounding_box(nlat=69, slat=55.25, wlon=11.25, elon=21.25),   tz="CET", flow_zones=("SE_1", "SE_2", "SE_3", "SE_4")),
    "PL":     RegionData(provider="entsoe", code="PL",   bbox=Bounding_box(nlat=54.75, slat=49, wlon=14, elon=24),         tz="CET"),
    "FR":     RegionData(provider="entsoe", code="FR",   bbox=Bounding_box(nlat=51.25, slat=42.25, wlon=-5.25, elon=8.25), tz="CET"),
    "BE":     RegionData(provider="entsoe", code="BE",   bbox=Bounding_box(nlat=51.5, slat=49.5, wlon=2.5, elon=6.25),     tz="CET"),
    "FI":     RegionData(provider="entsoe", code="FI",   bbox=Bounding_box(nlat=70, slat=59.75, wlon=20.5, elon=31.5),     tz="EET"),
    "DK-DK2": RegionData(provider="entsoe", code="DK_2", bbox=Bounding_box(nlat=57.75, slat=54.75, wlon=7.25, elon=11.25), tz="CET"),
}

# --- Australia (NEM regions via Open Electricity) ---
AUSTRALIA_REGIONS_DATA_MAP = {
    "AUS_QLD": RegionData(provider="openelectricity", code="QLD1", bbox=Bounding_box(nlat=-8.75, slat=-29.75, wlon=137.5, elon=154),  tz="Australia/Brisbane"),
    "AUS_NSW": RegionData(provider="openelectricity", code="NSW1", bbox=Bounding_box(nlat=-34.75, slat=-36.5, wlon=148.25, elon=150), tz="Australia/Sydney"),
    "AUS_SA":  RegionData(provider="openelectricity", code="SA1",  bbox=Bounding_box(nlat=-25.5, slat=-38.5, wlon=128.5, elon=141.5), tz="Australia/Adelaide"),
}

REGIONS_DATA_MAP = US_REGIONS_DATA_MAP | EU_REGIONS_DATA_MAP | AUSTRALIA_REGIONS_DATA_MAP

# Source names and column order used by CarbonCast's models for its original regions (from CarbonCast
# src/firstTierConfig.json). Other regions: the order found in the data.
_US_SOURCES = ["coal", "nat_gas", "nuclear", "oil", "hydro", "solar", "wind", "other"]
SOURCE_ORDER = {
    "CISO": _US_SOURCES, "PJM": _US_SOURCES, "ERCO": _US_SOURCES, "ISNE": _US_SOURCES,
    "SE": ["nuclear", "unknown", "wind", "hydro"],
    "DE": ["biomass", "coal", "nat_gas", "geothermal", "hydro", "nuclear", "oil", "solar", "wind", "unknown"],
    "AUS_QLD": ["coal", "nat_gas", "oil", "hydro", "wind", "biomass", "solar"],
    "BPAT": ["nat_gas", "nuclear", "hydro", "solar", "wind", "other"],
    "ES": ["solar", "unknown", "nat_gas", "coal", "wind", "hydro", "nuclear", "biomass", "oil"],
    "FPL": ["nat_gas", "nuclear", "solar", "other"],
    "NYISO": ["nat_gas", "nuclear", "oil", "hydro", "wind", "other"],
    "PL": ["wind", "hydro", "biomass", "nat_gas", "oil", "coal", "solar"],
    "NL": ["hydro", "biomass", "wind", "solar", "unknown", "coal", "nuclear", "nat_gas"],
}
