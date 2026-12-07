"""Developer 1 - acquire REAL public satellite data onto the shared 20 m UTM grid.

Sources (all anonymous / open):
  * Sentinel-2 L2A  - Element84 Earth Search STAC (AWS open data, COGs)
  * Sentinel-1 RTC  - Microsoft Planetary Computer (radiometrically terrain-corrected gamma0)
  * Copernicus DEM GLO-30 - Earth Search STAC (AWS open data)

Only the AOI window is streamed from each COG, so the download stays small
(tens of MB) instead of full scenes (~1 GB each).

Run:  python -m mn_platform.d1_data.acquire
"""
from __future__ import annotations

import json
import logging
import os
import time

# Public AWS Open Data buckets (Copernicus DEM) need unsigned requests; also speed up COG reads.
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
# a dead connection must fail (and be retried) instead of hanging a download forever
os.environ.setdefault("GDAL_HTTP_TIMEOUT", "90")
os.environ.setdefault("GDAL_HTTP_CONNECTTIMEOUT", "20")
os.environ.setdefault("GDAL_HTTP_LOW_SPEED_TIME", "60")
os.environ.setdefault("GDAL_HTTP_LOW_SPEED_LIMIT", "1")
# GDAL caches a failed read as "file does not exist" for the whole process, so a retry after an intermittent
# TLS error (seen on this PC) would fail instantly. Don't cache the public archives we read from.
os.environ.setdefault("CPL_VSIL_CURL_NON_CACHED",
                      "/vsicurl/https://sentinel-cogs.s3.us-west-2.amazonaws.com/:"
                      "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/")
from datetime import datetime, timezone

import numpy as np
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.stac import load as stac_load
from pystac_client import Client

from ..shared.config import (MANIFESTS, RAW, S1_WINDOW, S2_WINDOW, UTM, analysis_grid)
from ..shared.rasterio_io import sha256, write_layer

EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
PLANETARY = "https://planetarycomputer.microsoft.com/api/stac/v1"

S2_BANDS = {"blue": "B02", "green": "B03", "red": "B04", "nir": "B08",
            "rededge1": "B05", "swir16": "B11", "swir22": "B12"}
# SCL classes to drop: 0 no data, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus, 11 snow
SCL_BAD = [0, 1, 3, 8, 9, 10, 11]


def _geobox(grid=None) -> GeoBox:
    g = grid or analysis_grid()
    from affine import Affine
    return GeoBox((g.height, g.width), Affine(g.res, 0, g.min_x, 0, -g.res, g.max_y), g.crs)


class _ReadFailures(logging.Handler):
    """Counts tile reads that odc-stac skipped (it logs them instead of raising when fail_on_error=False)."""
    def __init__(self):
        super().__init__(logging.WARNING)
        self.n, self.last = 0, ""

    def emit(self, record):
        if "Ignoring read failure" in record.getMessage():
            self.n += 1
            self.last = record.getMessage()[-160:]


def _robust_load(items, bands, grid, attempts: int = 4, **kw):
    """stac_load that survives occasional failed tile reads.

    On this PC some HTTPS handshakes to AWS fail intermittently under parallel load (Windows schannel:
    CERT_TRUST_IS_UNTRUSTED_ROOT), and odc-stac's default aborts the WHOLE download on one bad tile. Here a
    failed tile is skipped, the load is retried while tiles are still failing, and the attempt with the
    fewest skipped tiles is kept. A scene missing from one attempt only lowers the number of observations in
    the per-pixel median; a band that is missing entirely is caught by the callers' checks."""
    log = logging.getLogger("odc.loader._rio")
    best, best_n = None, None
    for a in range(attempts):
        h = _ReadFailures()
        log.addHandler(h)
        try:
            ds = stac_load(items, bands=bands, geobox=_geobox(grid), chunks={}, fail_on_error=False, **kw)
            ds = ds.compute(scheduler="threads", num_workers=4)     # fewer simultaneous TLS handshakes
        finally:
            log.removeHandler(h)
        if best is None or h.n < best_n:
            best, best_n = ds, h.n
        if h.n == 0:
            break
        print(f"[load] attempt {a + 1}: {h.n} tile read(s) failed ({h.last}); retrying")
        time.sleep(2 * (a + 1))
    if best_n:
        print(f"[load] kept the attempt with {best_n} skipped tile read(s) out of many; median uses the rest")
    return best


def _bbox_wgs84(grid=None):
    return list((grid or analysis_grid()).bounds_wgs84())


def _scale_offset(item, asset_key):
    rb = item.assets[asset_key].extra_fields.get("raster:bands", [{}])[0]
    scale, offset = rb.get("scale", 1.0), rb.get("offset", 0.0)
    # Earth Search already removes the processing-baseline >=04.00 BOA offset (-1000 DN) from the
    # pixels but still advertises offset=-0.1 in raster:bands. Applying it again would bias every
    # reflectance by -0.1 (caught by the D1 QC range check).
    if item.properties.get("earthsearch:boa_offset_applied"):
        offset = 0.0
    return scale, offset


def acquire_sentinel2(max_cloud: float = 20.0, grid=None, out_dir=RAW, window: str | None = None,
                      max_items: int | None = None) -> dict:
    """window/max_items: used by the multi-site detector (a whole-year composite of the clearest scenes)."""
    cat = Client.open(EARTH_SEARCH)
    window = window or S2_WINDOW
    items = list(cat.search(collections=["sentinel-2-l2a"], bbox=_bbox_wgs84(grid),
                            datetime=window, query={"eo:cloud_cover": {"lt": max_cloud}}).items())
    if max_items and len(items) > max_items:     # clearest scenes, spread over the window
        items = sorted(items, key=lambda i: i.properties.get("eo:cloud_cover", 100))[:max_items]
    # Earth Search sometimes holds duplicate reprocessed items (_0_ / _1_); keep the latest per date+tile
    latest = {}
    for it in items:
        key = (it.properties.get("grid:code"), it.datetime.date())
        if key not in latest or it.id > latest[key].id:
            latest[key] = it
    items = sorted(latest.values(), key=lambda i: i.datetime)
    print(f"[S2] {len(items)} scenes in {window} with cloud < {max_cloud}%")

    ds = _robust_load(items, list(S2_BANDS) + ["scl"], grid,
                      resampling={"scl": "nearest", "*": "bilinear"}, groupby="solar_day")
    valid = ~ds["scl"].isin(SCL_BAD)
    out, qa = {}, {}
    for key, code in S2_BANDS.items():
        scale, offset = _scale_offset(items[0], key)
        dn = ds[key].where(valid & (ds[key] > 0))
        refl = dn * scale + offset
        med = refl.median("time", skipna=True).values.astype("float32")
        out[code] = np.clip(med, 0, 1.5)
        qa[code] = {"scale": scale, "offset": offset}
    n_valid = valid.sum("time").values
    out["S2_valid_obs"] = n_valid.astype("float32")
    seen = n_valid > 0                     # every band must have arrived wherever there was a clear view
    for code in S2_BANDS.values():
        if seen.any() and np.isfinite(out[code][seen]).mean() < 0.95:
            raise RuntimeError(f"Sentinel-2 band {code} incomplete after retries (network read failures)")
    for code, arr in out.items():
        units = "count" if code == "S2_valid_obs" else "surface_reflectance"
        write_layer(f"raw_s2_{code}", arr, units=units, out_dir=out_dir, grid=grid,
                    description=f"Sentinel-2 L2A {code} Q4-2025 SCL-masked median")
    return {"source_id": "SRC_S2_L2A_Q4_2025", "provider": "Element84 Earth Search (AWS Open Data)",
            "catalog": EARTH_SEARCH, "collection": "sentinel-2-l2a", "window": window,
            "item_ids": [i.id for i in items], "scl_masked_classes": SCL_BAD,
            "composite": "per-pixel median of valid observations", "scale_offset": qa,
            "valid_obs_min": int(n_valid.min()), "valid_obs_median": float(np.median(n_valid)),
            "licence": "Copernicus Sentinel data, free & open (CC-BY-SA 3.0 IGO terms)"}


def acquire_sentinel1(grid=None, out_dir=RAW, window: str | None = None, max_items: int | None = None) -> dict:
    import planetary_computer as pc
    cat = Client.open(PLANETARY, modifier=pc.sign_inplace)
    items = list(cat.search(collections=["sentinel-1-rtc"], bbox=_bbox_wgs84(grid),
                            datetime=window or S1_WINDOW).items())
    items = [it for it in items if "vv" in it.assets and "vh" in it.assets]   # some regions are VV-only
    if not items:
        raise ValueError("no dual-polarisation (VV+VH) Sentinel-1 RTC scenes for this area and window")
    # use a single orbit direction so geometry is consistent
    dirs = {}
    for it in items:
        dirs.setdefault(it.properties.get("sat:orbit_state"), []).append(it)
    orbit, items = max(dirs.items(), key=lambda kv: len(kv[1]))
    if max_items and len(items) > max_items:     # spread evenly through the window
        step = len(items) / max_items
        items = [sorted(items, key=lambda i: i.datetime)[int(k * step)] for k in range(max_items)]
    print(f"[S1] {len(items)} RTC scenes ({orbit}) in {window or S1_WINDOW}")
    ds = _robust_load(items, ["vv", "vh"], grid, resampling="bilinear", groupby="solar_day")
    out = {}
    for pol in ("vv", "vh"):
        lin = ds[pol].where(ds[pol] > 0).median("time", skipna=True)
        out[pol] = (10 * np.log10(lin)).values.astype("float32")
        write_layer(f"raw_s1_{pol}_db", out[pol], units="dB (gamma0 RTC)", out_dir=out_dir, grid=grid,
                    description=f"Sentinel-1 RTC {pol.upper()} gamma0 Q4-2025 temporal median (dB)")
    return {"source_id": "SRC_S1_RTC_Q4_2025", "provider": "Microsoft Planetary Computer",
            "catalog": PLANETARY, "collection": "sentinel-1-rtc", "window": window or S1_WINDOW,
            "orbit_state": orbit, "item_ids": [i.id for i in items],
            "composite": "temporal median of linear gamma0, converted to dB",
            "licence": "Copernicus Sentinel data; RTC processing by Catalyst/PC, see collection licence"}


def acquire_dem(grid=None, out_dir=RAW) -> dict:
    cat = Client.open(EARTH_SEARCH)
    items = list(cat.search(collections=["cop-dem-glo-30"], bbox=_bbox_wgs84(grid)).items())
    ds = _robust_load(items, ["data"], grid, resampling="bilinear")
    dem = ds["data"].max("time").values.astype("float32")
    if not np.isfinite(dem).any() or (dem == 0).all():
        raise RuntimeError("Copernicus DEM came back empty (network read failures) - retrying")
    write_layer("raw_dem_elevation_m", dem, units="m (EGM2008)", out_dir=out_dir, grid=grid,
                description="Copernicus DEM GLO-30 resampled bilinear to 20 m")
    return {"source_id": "SRC_COP_DEM_GLO30", "provider": "Element84 Earth Search (AWS Open Data)",
            "catalog": EARTH_SEARCH, "collection": "cop-dem-glo-30", "item_ids": [i.id for i in items],
            "licence": "Copernicus DEM licence (free, attribution required)"}


def main():
    g = analysis_grid()
    print(f"Grid {g.width}x{g.height} @ {g.res} m, UTM bounds {g.min_x, g.min_y, g.max_x, g.max_y}")
    sources = []
    for fn in (acquire_dem, acquire_sentinel2, acquire_sentinel1):
        t0 = time.time()
        for attempt in range(3):
            try:
                sources.append(fn())
                break
            except Exception as e:  # network hiccups on public endpoints are common
                print(f"  {fn.__name__} attempt {attempt + 1} failed: {e}")
                time.sleep(5)
        else:
            raise RuntimeError(f"{fn.__name__} failed after retries")
        print(f"  {fn.__name__} done in {time.time() - t0:.0f}s")
    files = {p.name: sha256(p) for p in sorted(RAW.glob("raw_*.tif"))}
    log = {"acquired_at": datetime.now(timezone.utc).isoformat(), "sources": sources, "files_sha256": files}
    (MANIFESTS / "acquisition_log.json").write_text(json.dumps(log, indent=2))
    print("Wrote", MANIFESTS / "acquisition_log.json")


if __name__ == "__main__":
    main()
