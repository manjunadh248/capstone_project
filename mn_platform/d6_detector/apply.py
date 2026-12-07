"""Apply the validated manganese detector to a place and HIGHLIGHT where manganese is likely.

Two ways in, one scoring core (detect_raw):
  * from the images of an analysed area / your image package / your upload (data/areas/<id>/raw)
  * for the Bharweli study area, a whole-year composite is downloaded first

Scoring: a 3 x 3 km window slides over the area every 500 m (windows are cut at the edges); each window
gets a calibrated probability of manganese. Cells at or above the detector's 'likely' threshold (chosen on
held-out regions during training) are merged into outlined areas = the highlights.

Output: data/detector/locations/<location_id>/{result.json, mn_probability.tif, highlights.geojson}
Used by the dashboard only when the detector card says passes=True (see detector.py).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..shared.config import AREAS, RESOLUTION_M, analysis_grid, grid_around
from ..shared.rasterio_io import write_layer
from .dataset import DET, PATCH_HALF_M, WINDOW, summarise

LOC_DIR = DET / "locations"
STRIDE_M = 500.0


def result(lid: str) -> dict | None:
    p = LOC_DIR / lid / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


def highlights(lid: str) -> dict:
    p = LOC_DIR / lid / "highlights.geojson"
    return json.loads(p.read_text()) if p.exists() else {"type": "FeatureCollection", "features": []}


def detect_raw(raw: Path, grid, out: Path, lid: str, progress=print, source: str = "") -> dict:
    """Score every 500 m of `grid` from the raw layers in `raw` (any grid that contains it)."""
    import rasterio
    from pyproj import Transformer
    from rasterio.features import shapes
    from shapely.geometry import mapping, shape
    from shapely.ops import transform, unary_union
    from ..d1_data.features import compute_features
    from .detector import load, predict_features
    bundle, card = load()
    if bundle is None:
        raise RuntimeError("detector not trained yet")
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    progress("Detector - computing the 24 layers and scoring a 3 x 3 km window every 500 m")
    feats = compute_features(raw)
    with rasterio.open(raw / "raw_s2_B04.tif") as r:            # the raw layers' own grid
        rtr, rh, rw = r.transform, r.height, r.width
    res = rtr.a
    w = int(round(PATCH_HALF_M / res))
    step = int(round(STRIDE_M / res))
    off_r = int(round((rtr.f - grid.max_y) / res))               # grid offset inside the raw raster
    off_c = int(round((grid.min_x - rtr.c) / res))
    centres, rows = [], []
    for rr in range(step // 2, grid.height, step):
        for cc in range(step // 2, grid.width, step):
            R, C = rr + off_r, cc + off_c
            r0, r1, c0, c1 = max(R - w, 0), min(R + w, rh), max(C - w, 0), min(C + w, rw)
            if r1 - r0 < w or c1 - c0 < w:                          # less than a quarter window: skip
                continue
            sub = {k: a[r0:r1, c0:c1] for k, a in feats.items()}
            s = summarise(sub, res, centre_rc=(R - r0, C - c0))
            if len(s) >= 60:
                centres.append((rr, cc))
                rows.append(s)
    if not rows:
        raise RuntimeError("no valid windows (no satellite coverage)")
    p = predict_features(rows)
    prob = np.full((grid.height, grid.width), np.nan, np.float32)
    h = step // 2
    for (rr, cc), v in zip(centres, p):
        prob[max(rr - h, 0):rr + step - h, max(cc - h, 0):cc + step - h] = v
    write_layer("mn_probability", prob, units="probability", out_dir=out, grid=grid,
                description=f"calibrated manganese probability ({card['detector_version']}), 3 km windows every 500 m")
    # highlights: merge neighbouring 'likely' cells into outlined areas
    thr = card.get("thresholds", {}).get("likely", 0.5)
    to_wgs = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform
    mask = np.nan_to_num(prob) >= thr
    feats_out = []
    if mask.any():
        polys = [shape(g) for g, v in shapes(mask.astype("uint8"), mask=mask, transform=grid.transform) if v == 1]
        merged = unary_union(polys)
        parts = list(getattr(merged, "geoms", [merged]))
        from rasterio.features import geometry_mask
        for k, poly in enumerate(sorted(parts, key=lambda g: -g.area), 1):
            m = ~geometry_mask([poly], (grid.height, grid.width), grid.transform)
            vals = prob[m & np.isfinite(prob)]
            c = transform(to_wgs, poly.centroid)
            feats_out.append({"type": "Feature", "geometry": mapping(transform(to_wgs, poly)),
                              "properties": {"id": f"MN_{k:02d}", "max_probability": float(vals.max()),
                                             "mean_probability": float(vals.mean()),
                                             "area_ha": round(poly.area / 1e4, 1),
                                             "centroid": [round(c.x, 5), round(c.y, 5)]}})
    gj = {"type": "FeatureCollection", "features": feats_out}
    (out / "highlights.geojson").write_text(json.dumps(gj))
    best = int(np.argmax(p))
    bx, by = grid.min_x + (centres[best][1] + 0.5) * res, grid.max_y - (centres[best][0] + 0.5) * res
    blon, blat = to_wgs(bx, by)
    summ = {"location_id": lid, "created_at": datetime.now(timezone.utc).isoformat(),
            "detector_version": card["detector_version"], "detector_passes": card["passes"],
            "images": source, "likely_threshold": thr,
            "verdict": "likely present" if p.max() >= thr else "not likely",
            "n_windows": len(p), "max_probability": float(p.max()), "mean_probability": float(p.mean()),
            "fraction_area_likely": float((p >= thr).mean()), "n_highlights": len(feats_out),
            "most_likely_point": {"lat": round(blat, 5), "lon": round(blon, 5), "probability": float(p[best])},
            "wgs84_bounds": list(grid.bounds_wgs84()), "runtime_s": round(time.time() - t0, 1)}
    (out / "result.json").write_text(json.dumps(summ, indent=2))
    progress(f"Detector done - {len(feats_out)} highlighted area(s); highest manganese probability {p.max():.0%}")
    return summ


def detect(lid: str, progress=print) -> dict:
    """Run on a location: from its own images if it is an analysed area, else download a composite."""
    from .. import locations as L
    out = LOC_DIR / lid
    if lid != L.PILOT and (AREAS / lid / "raw" / "raw_s2_B04.tif").exists():
        s = json.loads((AREAS / lid / "summary.json").read_text())
        grid = grid_around(s["centre"]["lon"], s["centre"]["lat"], s["half_size_km"] * 1000, RESOLUTION_M)
        return detect_raw(AREAS / lid / "raw", grid, out, lid, progress,
                          source="this area's own images" if s.get("input_mode") == "user_upload"
                          else "this area's downloaded satellite images")
    # Bharweli study area: download a whole-year composite with a margin
    from ..d1_data import acquire
    g = analysis_grid()
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(g.crs, "EPSG:4326", always_xy=True).transform((g.min_x + g.max_x) / 2, (g.min_y + g.max_y) / 2)
    half = max(g.max_x - g.min_x, g.max_y - g.min_y) / 2
    big = grid_around(lon, lat, half + PATCH_HALF_M, RESOLUTION_M)
    if not (raw / "raw_dem_elevation_m.tif").exists():
        progress("Detector - downloading elevation (Copernicus DEM)")
        acquire.acquire_dem(grid=big, out_dir=raw)
    if not (raw / "raw_s2_B12.tif").exists():
        progress("Detector - downloading a whole-year Sentinel-2 composite")
        acquire.acquire_sentinel2(max_cloud=20, grid=big, out_dir=raw, window=WINDOW, max_items=12)
    if not (raw / "raw_s1_vh_db.tif").exists():
        progress("Detector - downloading Sentinel-1 radar")
        acquire.acquire_sentinel1(grid=big, out_dir=raw, window=WINDOW, max_items=6)
    area = grid_around(lon, lat, half, RESOLUTION_M)
    return detect_raw(raw, area, out, lid, progress, source="whole-year satellite composite")
