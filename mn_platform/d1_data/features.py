"""Developer 1 - derive analysis features from the real raw layers and publish the dataset.

Outputs
  data/processed/rasters/<feature>.tif    georeferenced float32 layers on the shared grid
  data/processed/tables/feature_table.parquet   one row per pixel (row, col, x, y, lon, lat, features)
  data/manifests/dataset_manifest.json    DatasetManifest contract (sources, layers, QC, licences)
  data/qa_reports/d1_qc_report.json       QC checks that actually test the data (and can FAIL)

Feature notes (important for honest interpretation)
  * Spectral ratios are standard broadband proxies. Sentinel-2 cannot identify Mn-oxide
    minerals or their concentration; the indices flag iron/Mn-oxide-rich, clay-altered or
    dark-oxide surfaces that MAY relate to gondite / ore-band outcrop or simply to mine dumps.
  * No public 1:50k geology/fault vector was obtainable without a GSI Bhukosh account.
    `lineament_density` is a DEM-derived structural PROXY, not a mapped fault layer.
    Drop official GSI layers into data/reference/geology/ and re-run to add lithology.

Run:  python -m mn_platform.d1_data.features
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy import ndimage as ndi

from ..shared.config import (AOI_VERSION, DATASET_VERSION, MANIFESTS, QA, RAW, RASTERS,
                             RESOLUTION_M, STUDY_AREA_ID, TABLES, UTM, WGS84, analysis_grid,
                             aoi_utm, osm_mine_polygons)
from ..shared.rasterio_io import read_layer, sha256, write_layer

EPS = 1e-6

# name -> (modality, units, description)
FEATURE_DEFS: dict[str, tuple[str, str, str]] = {
    "B02": ("optical", "reflectance", "S2 blue"),
    "B03": ("optical", "reflectance", "S2 green"),
    "B04": ("optical", "reflectance", "S2 red"),
    "B05": ("optical", "reflectance", "S2 red-edge 1"),
    "B08": ("optical", "reflectance", "S2 NIR"),
    "B11": ("optical", "reflectance", "S2 SWIR-1 (1610 nm)"),
    "B12": ("optical", "reflectance", "S2 SWIR-2 (2190 nm)"),
    "ndvi": ("optical", "index", "(B08-B04)/(B08+B04) vegetation"),
    "albedo": ("optical", "reflectance", "mean of B02..B12; Mn-oxides & gondite outcrops are dark"),
    "ferric_iron": ("optical", "ratio", "B04/B02 ferric-iron (Fe3+) proxy"),
    "ferrous_iron": ("optical", "ratio", "(B12/B08)+(B03/B04) ferrous-iron proxy"),
    "clay_hydroxyl": ("optical", "ratio", "B11/B12 Al-OH/Mg-OH clay alteration proxy"),
    "oxide_dark_index": ("optical", "index", "(B11-B12)/(B11+B12) * B04/B03 dark-oxide proxy (unvalidated)"),
    "bsi": ("optical", "index", "bare-soil index ((B11+B04)-(B08+B02))/((B11+B04)+(B08+B02))"),
    "vv_db": ("sar", "dB", "S1 RTC VV gamma0"),
    "vh_db": ("sar", "dB", "S1 RTC VH gamma0"),
    "vh_vv_db": ("sar", "dB", "VH - VV cross-pol ratio"),
    "sar_texture": ("sar", "dB", "local std of VV in 5x5 window (surface roughness)"),
    "elevation_m": ("terrain", "m", "Copernicus GLO-30"),
    "slope_deg": ("terrain", "deg", "slope from DEM"),
    "tpi_m": ("terrain", "m", "topographic position index (elev - mean in 500 m)"),
    "roughness_m": ("terrain", "m", "std of elevation in 3x3"),
    "lineament_density": ("structure", "fraction", "DEM multi-azimuth edge density in 500 m (structural proxy)"),
    "ene_lineament_density": ("structure", "fraction",
                              "density of edges trending N45-75E (regional Sausar strike) in 500 m"),
}


def _focal_mean(a, size):
    m = np.isfinite(a)
    num = ndi.uniform_filter(np.where(m, a, 0), size)
    den = ndi.uniform_filter(m.astype(float), size)
    return np.where(den > 0, num / np.maximum(den, EPS), np.nan)


def _focal_std(a, size):
    mu = _focal_mean(a, size)
    mu2 = _focal_mean(a * a, size)
    return np.sqrt(np.clip(mu2 - mu * mu, 0, None))


def compute_features(raw_dir=RAW) -> dict[str, np.ndarray]:
    """Derive the 24 features from raw layers in `raw_dir` (any grid; resolution is RESOLUTION_M)."""
    RAW = raw_dir  # noqa: N806 - shadow the module default so every read below uses raw_dir
    b = {c: read_layer(f"raw_s2_{c}", RAW) for c in ("B02", "B03", "B04", "B05", "B08", "B11", "B12")}
    f = dict(b)
    f["ndvi"] = (b["B08"] - b["B04"]) / (b["B08"] + b["B04"] + EPS)
    f["albedo"] = np.mean(np.stack([b[c] for c in ("B02", "B03", "B04", "B08", "B11", "B12")]), axis=0)
    f["ferric_iron"] = b["B04"] / (b["B02"] + EPS)
    f["ferrous_iron"] = b["B12"] / (b["B08"] + EPS) + b["B03"] / (b["B04"] + EPS)
    f["clay_hydroxyl"] = b["B11"] / (b["B12"] + EPS)
    f["oxide_dark_index"] = (b["B11"] - b["B12"]) / (b["B11"] + b["B12"] + EPS) * (b["B04"] / (b["B03"] + EPS))
    f["bsi"] = ((b["B11"] + b["B04"]) - (b["B08"] + b["B02"])) / ((b["B11"] + b["B04"]) + (b["B08"] + b["B02"]) + EPS)

    vv, vh = read_layer("raw_s1_vv_db", RAW), read_layer("raw_s1_vh_db", RAW)
    f["vv_db"], f["vh_db"], f["vh_vv_db"] = vv, vh, vh - vv
    f["sar_texture"] = _focal_std(vv, 5)

    dem_raw = read_layer("raw_dem_elevation_m", RAW)
    r = RESOLUTION_M
    # GLO-30 rows (~31 m) resampled to 20 m leave periodic row steps that dominate derivatives in flat
    # terrain (visible as horizontal striping). Light smoothing before differencing removes them.
    fill = np.nan_to_num(dem_raw, nan=float(np.nanmean(dem_raw)))
    dem = ndi.gaussian_filter(fill, 1.2).astype("float32")
    dz_dy, dz_dx = np.gradient(dem, r, r)
    f["elevation_m"] = dem_raw
    f["slope_deg"] = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    win = int(500 / r) | 1
    f["tpi_m"] = dem - _focal_mean(dem, win)
    f["roughness_m"] = _focal_std(dem, 3)

    # Structural proxy: edges in a lightly smoothed DEM; orientation from gradient direction.
    sm = ndi.gaussian_filter(dem, 1.0)
    gx, gy = ndi.sobel(sm, 1), ndi.sobel(sm, 0)
    mag = np.hypot(gx, gy)
    edges = mag > np.nanpercentile(mag, 85)
    # an edge's trend is perpendicular to the gradient; gradient azimuth measured from north
    grad_az = (np.degrees(np.arctan2(gx, -gy)) + 360) % 180
    trend = (grad_az + 90) % 180
    ene = edges & (trend >= 45) & (trend <= 75)
    sigma = win / 4  # Gaussian window ~ 500 m wide, avoids blocky box-filter artefacts
    f["lineament_density"] = ndi.gaussian_filter(edges.astype(float), sigma)
    f["ene_lineament_density"] = ndi.gaussian_filter(ene.astype(float), sigma)
    return {k: f[k].astype("float32") for k in FEATURE_DEFS}


def aoi_mask() -> np.ndarray:
    from rasterio.features import geometry_mask
    g = analysis_grid()
    return ~geometry_mask([aoi_utm()], (g.height, g.width), g.transform)


def mine_masks() -> dict[int, np.ndarray]:
    """Rasterise each OSM mined polygon (UTM) -> boolean mask keyed by OSM way id."""
    from rasterio.features import geometry_mask
    from shapely.ops import transform
    g = analysis_grid()
    t = Transformer.from_crs(WGS84, UTM, always_xy=True).transform
    return {wid: ~geometry_mask([transform(t, poly)], (g.height, g.width), g.transform, all_touched=True)
            for wid, (poly, _) in osm_mine_polygons().items()}


def qc_checks(feats: dict[str, np.ndarray], inside: np.ndarray) -> dict:
    """Checks that can genuinely fail, unlike hard-coded PASS flags."""
    checks = {}

    def add(name, ok, detail):
        checks[name] = {"status": "PASS" if ok else "FAIL", "detail": detail}

    valid_obs = read_layer("raw_s2_S2_valid_obs", RAW)
    add("s2_min_valid_observations", float(np.nanmin(valid_obs[inside])) >= 3,
        f"min valid S2 obs in AOI = {np.nanmin(valid_obs[inside]):.0f} (need >= 3)")
    for c in ("B02", "B03", "B04", "B08", "B11", "B12"):
        v = feats[c][inside]
        add(f"s2_{c}_range", np.nanpercentile(v, 1) > 0 and np.nanpercentile(v, 99) < 0.8,
            f"p1={np.nanpercentile(v, 1):.4f} p99={np.nanpercentile(v, 99):.4f} (expect 0-0.8)")
    nd = feats["ndvi"][inside]
    add("ndvi_plausible", -0.2 < np.nanmedian(nd) < 0.9, f"median NDVI={np.nanmedian(nd):.3f}")
    vv = feats["vv_db"][inside]
    add("s1_vv_range", -30 < np.nanpercentile(vv, 1) and np.nanpercentile(vv, 99) < 5,
        f"VV p1={np.nanpercentile(vv, 1):.1f} p99={np.nanpercentile(vv, 99):.1f} dB")
    dem = feats["elevation_m"][inside]
    add("dem_range", 150 < np.nanmin(dem) and np.nanmax(dem) < 900,
        f"elevation {np.nanmin(dem):.0f}-{np.nanmax(dem):.0f} m")
    for k, a in feats.items():
        frac = float(np.isfinite(a[inside]).mean())
        if frac < 0.99:
            add(f"coverage_{k}", False, f"{frac:.3%} finite in AOI")
    add("all_layers_coverage_ge_99pct",
        all(np.isfinite(a[inside]).mean() >= 0.99 for a in feats.values()), "finite fraction >= 99% for every layer")
    add("geology_vectors_present", False,
        "No GSI 1:50k lithology/fault vectors available - structural features are DEM proxies only")
    n_fail = sum(c["status"] == "FAIL" for c in checks.values())
    return {"overall": "PASS_WITH_GAPS" if n_fail else "PASS", "n_fail": n_fail, "checks": checks}


def main():
    g = analysis_grid()
    feats = compute_features()
    inside = aoi_mask()
    layers = []
    for name, arr in feats.items():
        modality, units, desc = FEATURE_DEFS[name]
        arr = np.where(inside, arr, np.nan)
        p = write_layer(name, arr, units=units, description=desc)
        layers.append({"layer_id": f"LAYER_{name.upper()}", "layer_name": name, "modality": modality,
                       "units": units, "description": desc, "resolution_m": g.res, "crs": UTM,
                       "file_path": str(p.relative_to(p.parents[3])).replace("\\", "/"), "sha256": sha256(p)})
    write_layer("aoi_mask", inside.astype("float32"), units="bool", description="AOI v2 mask")
    mines = mine_masks()
    mine_any = np.zeros_like(inside)
    for m in mines.values():
        mine_any |= m
    write_layer("known_workings_mask", mine_any.astype("float32"), units="bool",
                description="OSM mapped manganese workings (landuse=quarry)")

    # pixel feature table
    rows, cols = np.nonzero(inside)
    xs = g.min_x + (cols + 0.5) * g.res
    ys = g.max_y - (rows + 0.5) * g.res
    lon, lat = Transformer.from_crs(UTM, WGS84, always_xy=True).transform(xs, ys)
    df = pd.DataFrame({"row": rows, "col": cols, "x": xs, "y": ys, "lon": lon, "lat": lat})
    for name, arr in feats.items():
        df[name] = arr[rows, cols]
    for wid, m in mines.items():
        df[f"in_osm_way_{wid}"] = m[rows, cols]
    df.to_parquet(TABLES / "feature_table.parquet", index=False)

    qc = qc_checks(feats, inside)
    (QA / "d1_qc_report.json").write_text(json.dumps(qc, indent=2))
    acq = json.loads((MANIFESTS / "acquisition_log.json").read_text())
    manifest = {
        "dataset_version": DATASET_VERSION, "study_area_id": STUDY_AREA_ID, "aoi_version": AOI_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(), "crs": UTM, "geometry_interchange_crs": WGS84,
        "spatial_extent": {"utm_bounds": [g.min_x, g.min_y, g.max_x, g.max_y],
                           "wgs84_bounds": list(g.bounds_wgs84()),
                           "grid": {"width": g.width, "height": g.height, "resolution_m": g.res}},
        "aoi_definition": "OSM way 101272720 'Bharveli Manganese Mines Balaghat' (operator MOIL) buffered 5 km",
        "sources": acq["sources"] + [
            {"source_id": "SRC_OSM_WORKINGS", "provider": "OpenStreetMap contributors (Overpass API)",
             "content": "landuse=quarry polygons in AOI", "licence": "ODbL 1.0"}],
        "layers": layers,
        "feature_schema": {k: {"modality": v[0], "units": v[1], "description": v[2]} for k, v in FEATURE_DEFS.items()},
        "qc_summary": {"overall": qc["overall"], "n_fail": qc["n_fail"]},
        "known_gaps": ["No GSI 1:50k geology / fault vectors (Bhukosh login required)",
                       "No public geochemistry, geophysics or borehole data for the lease",
                       "Spectral indices are broadband proxies; not mineral identification"],
        "n_pixels_in_aoi": int(inside.sum()),
    }
    (MANIFESTS / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Features: {len(feats)} layers, {len(df):,} pixels. QC: {qc['overall']} ({qc['n_fail']} fail)")
    for k, c in qc["checks"].items():
        print(f"  {c['status']:4s} {k}: {c['detail']}")


if __name__ == "__main__":
    main()
