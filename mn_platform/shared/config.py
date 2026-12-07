"""Shared configuration: study area, analysis grid, paths and common identifiers.

Every module imports from here so that IDs, CRS and grid definitions are never re-invented.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RASTERS = PROCESSED / "rasters"
TABLES = PROCESSED / "tables"
VECTORS = PROCESSED / "vectors"
MANIFESTS = DATA / "manifests"
QA = DATA / "qa_reports"
REFERENCE = DATA / "reference"
MODELS = ROOT / "models"

STUDY_AREA_ID = "BHARWELI_PILOT_01"
AOI_VERSION = "v2"           # v1 = friend's hand-entered lease polygon (unverified); v2 = OSM-anchored
DATASET_VERSION = "d1-real-v1.0.0"

WGS84 = "EPSG:4326"
UTM = "EPSG:32644"           # UTM zone 44N, metric analysis CRS
RESOLUTION_M = 20.0          # native Sentinel-2 SWIR resolution
BUFFER_M = 5000.0

# Q4 2025 seasonal window (post-monsoon, low cloud) agreed in the project spec
S2_WINDOW = "2025-10-01/2025-12-31"
S1_WINDOW = "2025-10-01/2025-12-31"

OSM_MINE_FILE = REFERENCE / "osm_quarries.json"
OSM_BHARVELI_WAY_ID = 101272720   # "Bharveli Manganese Mines Balaghat", operator=MOIL, resource=manganese


@dataclass(frozen=True)
class Grid:
    """A north-up raster grid in UTM 44N."""
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    res: float = RESOLUTION_M
    crs: str = UTM

    @property
    def width(self) -> int:
        return int(round((self.max_x - self.min_x) / self.res))

    @property
    def height(self) -> int:
        return int(round((self.max_y - self.min_y) / self.res))

    @property
    def transform(self):
        from rasterio.transform import from_origin
        return from_origin(self.min_x, self.max_y, self.res, self.res)

    def bounds_wgs84(self) -> tuple[float, float, float, float]:
        from pyproj import Transformer
        t = Transformer.from_crs(self.crs, WGS84, always_xy=True)
        xs, ys = t.transform([self.min_x, self.max_x, self.min_x, self.max_x],
                             [self.min_y, self.min_y, self.max_y, self.max_y])
        return min(xs), min(ys), max(xs), max(ys)


def osm_mine_polygons():
    """Return {way_id: (shapely Polygon in WGS84, tags)} for OSM quarry ways in the AOI."""
    from shapely.geometry import Polygon
    d = json.loads(OSM_MINE_FILE.read_text(encoding="utf8"))
    out = {}
    for e in d["elements"]:
        pts = [(g["lon"], g["lat"]) for g in e["geometry"]]
        out[e["id"]] = (Polygon(pts), e.get("tags", {}))
    return out


@lru_cache
def aoi_utm():
    """AOI v2 = OSM Bharveli mine polygon buffered by 5 km, in UTM 44N."""
    from pyproj import Transformer
    from shapely.ops import transform
    poly, _ = osm_mine_polygons()[OSM_BHARVELI_WAY_ID]
    t = Transformer.from_crs(WGS84, UTM, always_xy=True).transform
    return transform(t, poly).buffer(BUFFER_M)


@lru_cache
def analysis_grid() -> Grid:
    minx, miny, maxx, maxy = aoi_utm().bounds
    r = RESOLUTION_M
    # snap outward to the resolution so every module shares identical pixel edges
    import math
    return Grid(math.floor(minx / r) * r, math.floor(miny / r) * r,
                math.ceil(maxx / r) * r, math.ceil(maxy / r) * r, r)


# Where an analysis can run: Sentinel-2 / Copernicus DEM coverage and a sensible UTM grid.
LAT_RANGE = (-60.0, 72.0)
LON_RANGE = (-180.0, 180.0)


def in_india(lat: float, lon: float) -> bool:
    """Rough India box - the model's training region (Bharweli). Outside it results are a weaker transfer."""
    return 5 < lat < 38 and 66 < lon < 99


def check_point(lat: float, lon: float):
    if not (LAT_RANGE[0] <= lat <= LAT_RANGE[1] and LON_RANGE[0] <= lon <= LON_RANGE[1]):
        raise ValueError(f"point must be within latitude {LAT_RANGE[0]:g} to {LAT_RANGE[1]:g} "
                         "(Sentinel-2 land coverage) and longitude -180 to 180")


def utm_epsg_for(lon: float, lat: float) -> str:
    """WGS84 UTM zone EPSG code for a point (India spans zones 42-47; works worldwide)."""
    zone = min(int((lon + 180) // 6) + 1, 60)
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def grid_around(lon: float, lat: float, half_size_m: float, res: float = RESOLUTION_M) -> Grid:
    """Square analysis grid centred on a WGS84 point, in that point's UTM zone, snapped to `res`."""
    import math
    from pyproj import Transformer
    crs = utm_epsg_for(lon, lat)
    x, y = Transformer.from_crs(WGS84, crs, always_xy=True).transform(lon, lat)
    return Grid(math.floor((x - half_size_m) / res) * res, math.floor((y - half_size_m) / res) * res,
                math.ceil((x + half_size_m) / res) * res, math.ceil((y + half_size_m) / res) * res, res, crs)


AREAS = DATA / "areas"

for _p in (RAW, RASTERS, TABLES, VECTORS, MANIFESTS, QA, REFERENCE, MODELS, AREAS):
    _p.mkdir(parents=True, exist_ok=True)
