"""Scan a NEW area with the Bharweli-trained prospectivity ensemble (model transfer).

What this does
  1. Builds a square 20 m grid around any WGS84 point (its own UTM zone).
  2. Streams the same real Sentinel-2 / Sentinel-1 / Copernicus DEM windows (D1 acquire).
  3. Computes the same 24 features (D1 features).
  4. Scores every pixel with the 30 fitted Bharweli models and expresses each score as a
     percentile OF THE BHARWELI REFERENCE DISTRIBUTION. So 0.97 means "as high as Bharweli's top 3 %".
     This avoids the trap of within-area ranking, where every area would always get "hot spots".
  5. Flags pixels whose features fall outside the Bharweli training range (domain shift / novelty).
  6. Extracts hotspots (combined score >= the Bharweli target threshold) with SHAP drivers.
  7. Looks up OSM-mapped quarries in the new area; any tagged manganese become a free sanity check.

What it cannot do
  * It cannot say how much manganese is present. Tonnage needs drillholes (see d3_resources).
  * The model scored WEAK in spatial validation at Bharweli; transfer to other geology is unvalidated.
"""
from __future__ import annotations

import gc
import json
import os
import re
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ..shared.config import AREAS, MODELS, RESOLUTION_M, TABLES, WGS84, check_point, grid_around, in_india
from ..shared.rasterio_io import write_layer
from .model import FEATURE_SETS, MODALITY, MODEL_VERSION

TRANSFER_SEMANTICS = ("percentile of the Bharweli reference score distribution (0-1); "
                      "0.97 = as high as Bharweli's top 3 %; model transfer, unvalidated")
REF_FILE = MODELS / "bharweli_reference_scores.npz"
PARTS_DIR = MODELS / "prospectivity_parts"
QGRID = np.linspace(0, 1, 1001)
MAX_HALF_KM = 8.0


def area_id_for(lat: float, lon: float, half_km: float) -> str:
    return f"AREA_{lat:.4f}N_{lon:.4f}E_{half_km:g}km".replace(".", "p").replace("-", "m")


def _ensemble():
    ens_path = MODELS / "prospectivity_ensemble.joblib"
    if ens_path.exists():
        return joblib.load(ens_path)
    if PARTS_DIR.exists():
        return {
            fs: [joblib.load(p) for p in sorted(PARTS_DIR.glob(f"{fs}__*.joblib"))]
            for fs in FEATURE_SETS
        }
    raise FileNotFoundError(f"Missing model artifacts: neither {ens_path} nor {PARTS_DIR} exists")


def _trim_memory():
    """Run Python GC and nudge glibc malloc_trim on Linux so container RSS drops immediately."""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _iter_models(fs: str, fitted_sets=None):
    """Yield (index, model) one at a time; loads and frees sharded files when fitted_sets is None."""
    if fitted_sets is not None:
        for k, (_, m) in enumerate(fitted_sets[fs]):
            yield k, m
        return
    if PARTS_DIR.exists():
        paths = sorted(PARTS_DIR.glob(f"{fs}__*.joblib"))
        if paths:
            for k, p in enumerate(paths):
                _, m = joblib.load(p)
                try:
                    yield k, m
                finally:
                    del m
                    _trim_memory()
            return
    for k, (_, m) in enumerate(_ensemble()[fs]):
        yield k, m


def _xgb_only(fitted_sets=None) -> dict:
    """Return just the single XGBoost explainer model per feature set (~3 MB total vs ~250 MB full ensemble)."""
    if fitted_sets is not None:
        return {fs: [("xgb", [m for nm, m in f if nm == "xgb"][0])] for fs, f in fitted_sets.items()}
    if PARTS_DIR.exists():
        out = {}
        for fs in FEATURE_SETS:
            paths = sorted(PARTS_DIR.glob(f"{fs}__*__xgb.joblib"))
            if paths:
                out[fs] = [joblib.load(paths[0])]
        if len(out) == len(FEATURE_SETS):
            return out
    return _xgb_only(_ensemble())


def reference(fitted_sets=None) -> dict:
    """Per-model raw-probability quantiles over all Bharweli pixels, plus feature ranges (cached)."""
    if REF_FILE.exists():
        z = np.load(REF_FILE, allow_pickle=True)
        return z["ref"].item()
    fitted_sets = fitted_sets or _ensemble()
    df = pd.read_parquet(TABLES / "feature_table.parquet").dropna(subset=FEATURE_SETS["surface_analogue"])
    way_cols = [c for c in df.columns if c.startswith("in_osm_way_")]
    pos = df[way_cols].any(axis=1).values
    ref = {"quantiles": {}, "feature_p005_p995": {}, "known_working_scores": {}}
    for fs, fitted in fitted_sets.items():
        X = df[FEATURE_SETS[fs]].values
        qs, pct = [], []
        for _, m in fitted:
            p = m.predict_proba(X)[:, 1]
            q = np.quantile(p, QGRID)
            qs.append(q)
            pct.append(np.interp(p[pos], q, QGRID))
        ref["quantiles"][fs] = np.vstack(qs)
        ref["known_working_scores"][fs] = float(np.mean(pct))
    for f in FEATURE_SETS["surface_analogue"]:
        ref["feature_p005_p995"][f] = [float(np.quantile(df[f], 0.005)), float(np.quantile(df[f], 0.995))]
    card = json.loads((MODELS / "prospectivity_model_card.json").read_text())
    ref["target_threshold"] = float(card["target_threshold_percentile_score"])
    ref["validation_verdict"] = card["validation_verdict"]
    ref["best_mean_heldout_auc"] = card["best_mean_heldout_auc"]
    np.savez(REF_FILE, ref=np.array(ref, dtype=object))
    return ref


def _osm_quarries(bbox):
    """OSM landuse=quarry polygons inside (w,s,e,n). Returns GeoJSON; empty on network failure."""
    import requests
    w, s, e, n = bbox
    q = f'[out:json][timeout:40];(way["landuse"="quarry"]({s},{w},{n},{e}););out geom;'
    try:
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, timeout=60,
                          headers={"User-Agent": "mn-platform/1.0"})
        r.raise_for_status()
        els = r.json().get("elements", [])
    except Exception as ex:  # Overpass is often busy; the scan must not fail because of it
        return {"type": "FeatureCollection", "features": [], "error": str(ex)}
    feats = []
    for el in els:
        if "geometry" not in el or len(el["geometry"]) < 3:
            continue
        tags = el.get("tags", {})
        txt = " ".join(str(v) for v in tags.values()).lower()
        feats.append({"type": "Feature",
                      "properties": {"osm_id": el["id"], "name": tags.get("name"),
                                     "resource": tags.get("resource"),
                                     "is_manganese": ("manganese" in txt) or tags.get("resource") == "manganese"},
                      "geometry": {"type": "Polygon",
                                   "coordinates": [[[g["lon"], g["lat"]] for g in el["geometry"]]]}})
    return {"type": "FeatureCollection", "features": feats}


def score_features(feats: dict[str, np.ndarray], fitted_sets=None, ref=None) -> dict:
    """Transfer-score a feature stack (any grid). Returns 2-D arrays."""
    ref = ref or reference(fitted_sets)
    shape = next(iter(feats.values())).shape
    all_f = FEATURE_SETS["surface_analogue"]
    stack = np.stack([feats[f].ravel() for f in all_f], 1)
    valid = np.isfinite(stack).all(1)
    out = {}
    low_mem = os.getenv("MN_LOW_MEM") == "1"
    for fs in FEATURE_SETS:
        cols = [all_f.index(f) for f in FEATURE_SETS[fs]]
        X = stack[valid][:, cols]
        P = []
        batch_sz = 200000 if low_mem else len(X)
        for k, m in _iter_models(fs, fitted_sets):
            if low_mem and hasattr(m, "n_jobs") and getattr(m, "n_jobs", 1) == -1:
                m.n_jobs = min(2, os.cpu_count() or 1)
            if batch_sz and len(X) > batch_sz:
                probs = np.concatenate([m.predict_proba(X[i:i + batch_sz])[:, 1]
                                        for i in range(0, len(X), batch_sz)])
            else:
                probs = m.predict_proba(X)[:, 1]
            P.append(np.interp(probs, ref["quantiles"][fs][k], QGRID))
        P = np.vstack(P)
        for name, arr in (("score", P.mean(0)), ("std", P.std(0))):
            full = np.full(stack.shape[0], np.nan, np.float32)
            full[valid] = arr
            out[f"{fs}_{name}"] = full.reshape(shape)
    sa, gs = out["surface_analogue_score"], out["geologic_setting_score"]
    out["combined"] = (sa + gs) / 2
    out["uncertainty"] = np.sqrt((out["surface_analogue_std"] ** 2 + out["geologic_setting_std"] ** 2) / 2
                                 + ((sa - gs) / 2) ** 2)
    # novelty: how many features are outside the Bharweli 0.5-99.5 % range at this pixel
    nov = np.zeros(stack.shape[0], np.float32)
    per_feature = {}
    for j, f in enumerate(all_f):
        lo, hi = ref["feature_p005_p995"][f]
        o = (stack[:, j] < lo) | (stack[:, j] > hi)
        nov += o
        per_feature[f] = float(o[valid].mean())
    nov[~valid] = np.nan
    out["novelty"] = nov.reshape(shape)
    out["_per_feature_out_of_range"] = per_feature
    return out


def _hotspots(grid, S, U, N, fitted_sets, feats, thr, max_n=10, min_px=6):
    import xgboost as xgb
    from pyproj import Transformer
    from rasterio.features import shapes
    from shapely.geometry import mapping, shape
    from shapely.ops import transform, unary_union
    hot = np.nan_to_num(S) >= thr
    lab, n = ndi.label(hot, structure=np.ones((3, 3)))
    to_wgs = Transformer.from_crs(grid.crs, WGS84, always_xy=True).transform
    all_f = FEATURE_SETS["surface_analogue"]
    boosters = {fs: [m for nm, m in f if nm == "xgb"][0].get_booster() for fs, f in fitted_sets.items()}
    out = []
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < min_px:
            continue
        out.append((float(np.nanmean(S[m])), m))
    out.sort(key=lambda t: -t[0])
    res = []
    for i, (score, m) in enumerate(out[:max_n], 1):
        geom = unary_union([shape(s) for s, v in shapes(m.astype("uint8"), mask=m, transform=grid.transform) if v == 1])
        c = transform(to_wgs, geom.centroid)
        rows, cols = np.nonzero(m)
        if len(rows) > 400:
            sel = np.random.default_rng(0).choice(len(rows), 400, replace=False)
            rows, cols = rows[sel], cols[sel]
        contrib = pd.Series(0.0, index=all_f)
        for fs, booster in boosters.items():
            X = np.stack([feats[f][rows, cols] for f in FEATURE_SETS[fs]], 1)
            sv = booster.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
            contrib = contrib.add(pd.Series(sv.mean(0), index=FEATURE_SETS[fs]), fill_value=0)
        res.append({"type": "Feature", "geometry": mapping(transform(to_wgs, geom)),
                    "properties": {"hotspot_id": f"HS_{i:02d}", "score": round(score, 4),
                                   "uncertainty": round(float(np.nanmean(U[m])), 4),
                                   "novelty_mean_features_out_of_range": round(float(np.nanmean(N[m])), 2),
                                   "area_ha": round(float(m.sum() * grid.res ** 2 / 1e4), 2),
                                   "centroid": [round(c.x, 6), round(c.y, 6)],
                                   "top_positive_drivers": [{"feature": f, "shap": round(float(v), 4), "modality": MODALITY[f]}
                                                            for f, v in contrib.sort_values(ascending=False).head(5).items()],
                                   "top_negative_drivers": [{"feature": f, "shap": round(float(v), 4), "modality": MODALITY[f]}
                                                            for f, v in contrib.sort_values().head(3).items()]}})
    return res


def scan_area(lat: float, lon: float, half_km: float = 4.0, name: str | None = None, progress=print) -> dict:
    """Run the full transfer scan. Writes data/areas/<area_id>/ and returns the summary."""
    from ..d1_data import acquire
    check_point(lat, lon)
    half_km = float(min(max(half_km, 1.0), MAX_HALF_KM))
    aid = area_id_for(lat, lon, half_km)
    base = AREAS / aid
    raw, rasters = base / "raw", base / "rasters"
    raw.mkdir(parents=True, exist_ok=True); rasters.mkdir(parents=True, exist_ok=True)
    grid = grid_around(lon, lat, half_km * 1000, RESOLUTION_M)
    t0 = time.time()
    progress(f"Step 1/6 - set up a {half_km * 2:g} x {half_km * 2:g} km box ({grid.width} x {grid.height} pixels of "
             f"{grid.res:g} m, map projection {grid.crs})")
    sources = []
    cached = base / "sources.json"
    have_raw = cached.exists() and len(list(raw.glob("raw_*.tif"))) >= 10
    if have_raw:
        progress("Steps 2-4/6 - satellite images for this box were downloaded before; re-using them "
                 f"(saved in data/areas/{aid}/raw)")
        sources = json.loads(cached.read_text())
    steps = (
        ("Step 2/6 - downloading elevation (Copernicus DEM, 30 m) from Element84 Earth Search on AWS Open Data",
         acquire.acquire_dem, "Copernicus DEM"),
        ("Step 3/6 - downloading Sentinel-2 optical images (Oct-Dec 2025, < 20 % cloud) from Element84 Earth Search "
         "on AWS Open Data", acquire.acquire_sentinel2, "Sentinel-2"),
        ("Step 4/6 - downloading Sentinel-1 radar images (Oct-Dec 2025) from Microsoft Planetary Computer",
         acquire.acquire_sentinel1, "Sentinel-1"))
    for msg, fn, label in [] if have_raw else steps:
        progress(f"{msg} - free public data, only your box is read (a few MB), saved in data/areas/{aid}/raw")
        last = None
        for attempt in range(3):
            try:
                sources.append(fn(grid=grid, out_dir=raw))
                break
            except Exception as e:
                last = e
                time.sleep(4)
        else:
            raise RuntimeError(f"{label} download failed: {last}")
    if not have_raw:
        cached.write_text(json.dumps(sources))
    return analyse_raw(aid, base, grid, lat, lon, half_km, name, sources, progress, t0)


def analyse_raw(aid, base, grid, lat, lon, half_km, name, sources, progress=print, t0=None, extra=None) -> dict:
    """Features -> transfer scores -> hotspots -> summary, from raw_*.tif layers already in base/raw.

    Shared by the automatic scan (satellite data streamed from public archives) and the user-upload
    flow (image_upload.py), so both produce identical outputs and are rendered the same way."""
    from ..d1_data.features import compute_features
    t0 = t0 or time.time()
    raw, rasters = base / "raw", base / "rasters"
    rasters.mkdir(parents=True, exist_ok=True)
    progress("Step 5/6 - computing 24 map layers (reflectance ratios, radar, slope, lineaments) and comparing "
             "every pixel with the Bharweli manganese ground (30 models)")
    feats = compute_features(raw)
    for f, arr in feats.items():
        write_layer(f, arr, units="", description=f, out_dir=rasters, grid=grid)
    gc.collect()
    ref = reference()
    sc = score_features(feats, ref=ref)
    xgb_only = _xgb_only()
    gc.collect()
    layer_desc = {"prospectivity_transfer": TRANSFER_SEMANTICS,
                  "prospectivity_transfer_uncertainty": "spread between models and between the two feature sets",
                  "prospectivity_transfer_surface": "surface-analogue model, Bharweli-referenced percentile",
                  "prospectivity_transfer_geologic": "terrain/structure model, Bharweli-referenced percentile",
                  "novelty": "number of features outside the Bharweli 0.5-99.5 % range (0 = familiar ground)"}
    for nm, key in (("prospectivity_transfer", "combined"), ("prospectivity_transfer_uncertainty", "uncertainty"),
                    ("prospectivity_transfer_surface", "surface_analogue_score"),
                    ("prospectivity_transfer_geologic", "geologic_setting_score"), ("novelty", "novelty")):
        write_layer(nm, sc[key], units="", description=layer_desc[nm], out_dir=rasters, grid=grid)
    progress("Step 6/6 - outlining look-alike areas and checking OpenStreetMap for mines already mapped here")
    thr = ref["target_threshold"]
    hs = _hotspots(grid, sc["combined"], sc["uncertainty"], sc["novelty"], xgb_only, feats, thr)
    del xgb_only, feats
    gc.collect()
    (base / "hotspots.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": hs}))
    wq = _osm_quarries(grid.bounds_wgs84())
    # sanity check: score of OSM manganese workings inside the new area
    checks = []
    if wq["features"]:
        from pyproj import Transformer
        from rasterio.features import geometry_mask
        from shapely.geometry import shape
        from shapely.ops import transform
        t = Transformer.from_crs(WGS84, grid.crs, always_xy=True).transform
        for f in wq["features"]:
            m = ~geometry_mask([transform(t, shape(f["geometry"]))], (grid.height, grid.width), grid.transform,
                               all_touched=True)
            if m.any():
                f["properties"]["transfer_score"] = round(float(np.nanmean(sc["combined"][m])), 4)
                if f["properties"]["is_manganese"]:
                    checks.append(f["properties"])
    (base / "workings.geojson").write_text(json.dumps(wq))

    C, N = sc["combined"], sc["novelty"]
    fin = np.isfinite(C)
    frac_hot = float((C[fin] >= thr).mean())
    frac_novel = float((N[fin] >= 3).mean())
    reliability = ("LOW - much of this ground is unlike Bharweli; scores are extrapolations" if frac_novel > 0.25 else
                   "LOW - transfer of a WEAK model; treat hotspots as hypotheses only")
    if not in_india(lat, lon):
        reliability = ("VERY LOW - outside India. The model learned from one Indian deposit (Bharweli, Sausar belt); "
                       "elsewhere it only measures similarity to that ground, and the satellite season it expects "
                       "(Oct-Dec, post-monsoon) may not suit this place")
    summary = {
        "area_id": aid, "name": name or aid, "created_at": datetime.now(timezone.utc).isoformat(),
        "centre": {"lat": lat, "lon": lon}, "half_size_km": half_km,
        "grid": {"crs": grid.crs, "width": grid.width, "height": grid.height, "resolution_m": grid.res,
                 "wgs84_bounds": list(grid.bounds_wgs84())},
        "model_version": MODEL_VERSION, "score_semantics": TRANSFER_SEMANTICS,
        "bharweli_reference": {"target_threshold": thr, "known_working_mean_score": ref["known_working_scores"],
                               "validation_verdict": ref["validation_verdict"],
                               "best_mean_heldout_auc": ref["best_mean_heldout_auc"]},
        "results": {"median_score": float(np.nanmedian(C)), "p99_score": float(np.nanquantile(C, 0.99)),
                    "fraction_above_bharweli_target_threshold": frac_hot,
                    "bharweli_fraction_above_threshold": 0.03,
                    "n_hotspots": len(hs), "fraction_pixels_novel_ge3_features": frac_novel,
                    "most_out_of_range_features": dict(sorted(sc["_per_feature_out_of_range"].items(),
                                                              key=lambda kv: -kv[1])[:6])},
        "osm_quarries_found": len(wq["features"]), "osm_manganese_workings_check": checks,
        "osm_error": wq.get("error"),
        "reliability": reliability,
        "how_much_manganese": ("Not estimable from satellite data. Tonnage and grade need drillhole collar, "
                               "survey and assay tables - upload them on the Resources page."),
        "sources": [{k: s.get(k) for k in ("source_id", "provider", "collection", "window")} | {"n_items": len(s.get("item_ids", []))}
                    for s in sources],
        "runtime_s": round(time.time() - t0, 1),
        "input_mode": "public_archive",
        "inside_training_country": in_india(lat, lon),
    }
    summary.update(extra or {})
    (base / "summary.json").write_text(json.dumps(summary, indent=2))
    # the validated manganese detector (if it passed its test) predicts from THESE images and highlights
    # where manganese is likely; a detector problem never breaks the analysis itself
    try:
        from ..d6_detector.apply import LOC_DIR, detect_raw
        from ..d6_detector.detector import load
        _, card = load()
        if card and card.get("passes"):
            detect_raw(raw, grid, LOC_DIR / aid, aid, progress,
                       source="your images" if (extra or {}).get("input_mode") == "user_upload"
                       else "downloaded satellite images")
    except Exception as e:
        progress(f"(manganese detector skipped: {str(e)[:120]})")
    progress(f"Done - results saved in data/areas/{aid}")
    return summary


def list_areas() -> list[dict]:
    out = []
    for p in sorted(AREAS.glob("AREA_*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        s = json.loads(p.read_text())
        out.append({k: s[k] for k in ("area_id", "name", "centre", "half_size_km", "created_at")} |
                   {"n_hotspots": s["results"]["n_hotspots"],
                    "fraction_above_threshold": s["results"]["fraction_above_bharweli_target_threshold"],
                    "input_mode": s.get("input_mode", "public_archive")})
    return out


def safe_area_id(aid: str) -> str:
    if not re.fullmatch(r"AREA_[A-Za-z0-9_]+", aid):
        raise ValueError("bad area id")
    return aid


if __name__ == "__main__":
    import sys
    lat, lon = float(sys.argv[1]), float(sys.argv[2])
    half = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
    print(json.dumps(scan_area(lat, lon, half), indent=2))
