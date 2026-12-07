"""Locations: one interface for the Bharweli pilot and every analysed area, so all dashboard modules
(exploration data, prospectivity, resources, agents, production) can follow the searched location.

  location_id = "pilot"            -> the Bharweli study area (full D1-D5 pipeline outputs)
  location_id = "AREA_..."         -> an area analysed by "Scan a new area" or "Find Mn from your images"

  list_locations()        pilot + every finished area
  meta(lid)               name, centre, bounds, CRS, country / state (offline, Natural Earth), India flag
  overview(lid)           Exploration-data panel: sources, QC checks, known gaps, known deposits nearby, workings
  layers(lid)             layer catalogue in the same format for both kinds
  targets(lid)            prospectivity targets as GeoJSON with one common property set
                          (area hotspots are enriched: model sub-scores, feature means, nearest known working)
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .shared.config import (AREAS, MANIFESTS, MODELS, QA, RASTERS, REFERENCE, STUDY_AREA_ID, VECTORS, in_india)

PILOT = "pilot"
SAUSAR_BOX = (21.0, 79.0, 22.6, 81.0)          # lat0, lon0, lat1, lon1: Balaghat-Nagpur Sausar Mn belt
MODEL_LAYERS = {"prospectivity_transfer": "transfer prospectivity (percentile of Bharweli scores)",
                "prospectivity_transfer_uncertainty": "spread between models and feature sets",
                "prospectivity_transfer_surface": "surface-analogue model",
                "prospectivity_transfer_geologic": "terrain/structure model",
                "novelty": "features outside the Bharweli 0.5-99.5 % range (0 = familiar ground)"}


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf8"))


def _area_dir(lid: str) -> Path:
    import re
    if not re.fullmatch(r"AREA_[A-Za-z0-9_]+", lid or ""):      # same rule as area_scan.safe_area_id
        raise ValueError("bad location id")
    d = AREAS / lid
    if not (d / "summary.json").exists():
        raise FileNotFoundError(lid)
    return d


def _km(a_lat, a_lon, b_lat, b_lon) -> float:
    p = math.pi / 180
    h = (math.sin((b_lat - a_lat) * p / 2) ** 2 +
         math.cos(a_lat * p) * math.cos(b_lat * p) * math.sin((b_lon - a_lon) * p / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(h))


# ------------------------------------------------------------------ where is it? (offline admin lookup)
@lru_cache(maxsize=1)
def _admin1():
    """Natural Earth states/provinces. The 40 MB GeoJSON is parsed once into a compact simplified cache."""
    import pickle

    import shapely
    from shapely import STRtree
    from shapely.geometry import shape
    src = REFERENCE / "mn_sources" / "ne_10m_admin_1_states_provinces.geojson"
    cache = REFERENCE / "mn_sources" / "admin1_compact.pkl"
    if cache.exists():
        wkb, names = pickle.loads(cache.read_bytes())
        geoms = list(shapely.from_wkb(wkb))
    elif src.exists():
        feats = _j(src)["features"]
        geoms = [shape(f["geometry"]).simplify(0.005, preserve_topology=True) for f in feats]
        names = [(f["properties"].get("name"), f["properties"].get("admin")) for f in feats]
        cache.write_bytes(pickle.dumps((shapely.to_wkb(geoms), names)))
    else:
        return None
    return STRtree(geoms), geoms, names


@lru_cache(maxsize=256)
def admin_at(lat: float, lon: float) -> dict:
    """{'state', 'country'} for a point from Natural Earth admin-1 (None when not available)."""
    from shapely.geometry import Point
    a = _admin1()
    if a is None:
        return {"state": None, "country": "India" if in_india(lat, lon) else None}
    tree, geoms, names = a
    pt = Point(lon, lat)
    hits = [int(i) for i in tree.query(pt, predicate="intersects")]
    i = hits[0] if hits else int(tree.nearest(pt))
    state, country = names[i]
    return {"state": state, "country": country}


# ------------------------------------------------------------------ catalogue of locations
def meta(lid: str) -> dict:
    if lid == PILOT:
        m = _j(MANIFESTS / "dataset_manifest.json")
        lat, lon = 21.848, 80.226
        from .shared.config import analysis_grid
        g = analysis_grid()
        return {"location_id": PILOT, "kind": "pilot", "name": "Bharweli, Balaghat",
                "short_name": "Bharweli", "centre": {"lat": lat, "lon": lon}, "bounds": list(g.bounds_wgs84()),
                "crs": m["crs"], "resolution_m": g.res, "in_india": True, "country": "India",
                "state": "Madhya Pradesh", "input_mode": "pilot_pipeline", "dataset_version": m["dataset_version"],
                "study_area_id": STUDY_AREA_ID}
    d = _area_dir(lid)
    s = _j(d / "summary.json")
    c = s["centre"]
    adm_cache = d / "admin.json"                      # state / country never change for an area
    if adm_cache.exists():
        adm = _j(adm_cache)
    else:
        adm = admin_at(round(c["lat"], 4), round(c["lon"], 4))
        adm_cache.write_text(json.dumps(adm))
    name = " ".join(str(s["name"]).split())
    coords = name == lid or not name
    if coords:
        name = f"{c['lat']:.4f}, {c['lon']:.4f}"
    return {"location_id": lid, "kind": "area", "name": name,
            "short_name": name if coords else name.split(",")[0][:40],
            "centre": c, "bounds": s["grid"]["wgs84_bounds"], "crs": s["grid"]["crs"],
            "resolution_m": s["grid"]["resolution_m"], "half_size_km": s["half_size_km"],
            "in_india": in_india(c["lat"], c["lon"]), "country": adm["country"], "state": adm["state"],
            "input_mode": s.get("input_mode", "public_archive"), "dataset_version": f"area:{lid}",
            "created_at": s["created_at"], "reliability": s["reliability"], "model_version": s["model_version"]}


def list_locations() -> list[dict]:
    out = [meta(PILOT)]
    for p in sorted(AREAS.glob("AREA_*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            m = meta(p.parent.name)
        except Exception:
            continue
        s = _j(p)
        m["n_hotspots"] = s["results"]["n_hotspots"]
        out.append(m)
    return out


# ------------------------------------------------------------------ layers
def layers(lid: str) -> list[dict]:
    from .d1_data.features import FEATURE_DEFS
    if lid == PILOT:
        m = _j(MANIFESTS / "dataset_manifest.json")
        extra = [{"layer_name": n, "modality": "model_output", "units": "", "description": ""} for n in
                 ("prospectivity_combined", "prospectivity_surface_analogue", "prospectivity_geologic_setting",
                  "prospectivity_uncertainty") if (RASTERS / f"{n}.tif").exists()]
        return [{k: l[k] for k in ("layer_name", "modality", "units", "description")} for l in m["layers"]] + extra
    d = _area_dir(lid) / "rasters"
    out = [{"layer_name": n, "modality": "model_output", "units": "", "description": desc}
           for n, desc in MODEL_LAYERS.items() if (d / f"{n}.tif").exists()]
    out += [{"layer_name": n, "modality": mod, "units": u, "description": desc}
            for n, (mod, u, desc) in FEATURE_DEFS.items() if (d / f"{n}.tif").exists()]
    return out


# ------------------------------------------------------------------ QC for an analysed area
def _area_qc(d: Path) -> dict:
    """Checks on the area's real layers (same spirit as the D1 QC: they can FAIL). Cached in qc.json."""
    import rasterio
    cache = d / "qc.json"
    src = d / "rasters" / "B04.tif"
    if cache.exists() and src.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        return _j(cache)

    def med(name):
        with rasterio.open(d / "rasters" / f"{name}.tif") as r:
            a = r.read(1)
        v = a[np.isfinite(a)]
        return (float(np.median(v)) if v.size else float("nan")), float(np.isfinite(a).mean())
    checks = {}
    for b in ("B02", "B04", "B08", "B11", "B12"):
        m, cov = med(b)
        checks[f"s2_{b}_range"] = {"status": "PASS" if 0.0 < m < 0.6 else "FAIL",
                                   "detail": f"median reflectance {m:.3f} (expected 0-0.6)"}
    m, _ = med("ndvi")
    checks["ndvi_plausible"] = {"status": "PASS" if -0.2 < m < 0.9 else "FAIL", "detail": f"median NDVI {m:.2f}"}
    m, _ = med("vv_db")
    checks["s1_vv_range"] = {"status": "PASS" if -30 < m < 5 else "FAIL", "detail": f"median VV {m:.1f} dB (expected -30..5)"}
    m, _ = med("elevation_m")
    checks["dem_range"] = {"status": "PASS" if -100 < m < 6000 else "FAIL", "detail": f"median elevation {m:.0f} m"}
    covs = {}
    for n in ("B02", "B11", "vv_db", "vh_db", "elevation_m"):
        covs[n] = med(n)[1]
    worst = min(covs, key=covs.get)
    checks["all_layers_coverage_ge_99pct"] = {"status": "PASS" if covs[worst] >= 0.99 else "FAIL",
                                              "detail": f"lowest coverage {covs[worst]:.1%} ({worst})"}
    nov = _j(d / "summary.json")["results"]["fraction_pixels_novel_ge3_features"]
    checks["ground_familiar_to_model"] = {"status": "PASS" if nov <= 0.25 else "FAIL",
                                          "detail": f"{nov:.0%} of pixels have >=3 features outside the Bharweli range"}
    checks["geology_vectors_present"] = {"status": "FAIL", "detail": "no mapped lithology / fault layer for this area"}
    n_fail = sum(c["status"] == "FAIL" for c in checks.values())
    qc = {"overall": "PASS" if n_fail == 0 else "PASS_WITH_GAPS" if n_fail == 1 else "FAIL",
          "n_fail": n_fail, "checks": checks}
    cache.write_text(json.dumps(qc, indent=1))
    return qc


# ------------------------------------------------------------------ known deposits and workings
def known_deposits_near(lat: float, lon: float, bounds=None, buffer_km: float = 10.0, limit: int = 15) -> list[dict]:
    """USGS MRDS deposits (location-checked) inside the area or within buffer_km of it, nearest first."""
    from .d1_data.known_deposits import _public, catalogue
    try:
        recs = catalogue()["records"]
    except FileNotFoundError:
        return []
    w, s, e, n = bounds or (lon, lat, lon, lat)
    out = []
    for r in recs:
        if not r["selectable"] or abs(r["lat"] - lat) > 1 or abs(r["lon"] - lon) > 1.2:
            continue
        inside = w <= r["lon"] <= e and s <= r["lat"] <= n
        d = _km(lat, lon, r["lat"], r["lon"])
        edge = 0.0 if inside else min(_km(r["lat"], r["lon"], min(max(r["lat"], s), n), min(max(r["lon"], w), e)), d)
        if edge <= buffer_km:
            out.append(_public(r, d) | {"inside_area": inside})
    out.sort(key=lambda x: (not x["inside_area"], x["distance_km"]))
    from .d1_data.known_deposits import _base
    seen, uniq = [], []                         # MRDS often lists one deposit twice, ~1 km apart
    for x in out:
        if any(_base(x["name"]) == _base(s["name"]) and _km(x["lat"], x["lon"], s["lat"], s["lon"]) < 15 for s in seen):
            continue
        seen.append(x)
        uniq.append(x)
    return uniq[:limit]


def workings(lid: str) -> dict:
    """Mapped quarries/mines (OpenStreetMap) as GeoJSON with an is_manganese flag."""
    if lid == PILOT:
        d = _j(REFERENCE / "osm_quarries.json")
        feats = [{"type": "Feature", "properties": {"osm_id": e["id"], "name": e.get("tags", {}).get("name"),
                                                    "is_manganese": True,
                                                    "url": f"https://www.openstreetmap.org/way/{e['id']}"},
                  "geometry": {"type": "Polygon", "coordinates": [[[g["lon"], g["lat"]] for g in e["geometry"]]]}}
                 for e in d["elements"]]
        return {"type": "FeatureCollection", "features": feats}
    w = _j(_area_dir(lid) / "workings.geojson")
    for f in w["features"]:
        f["properties"]["url"] = f"https://www.openstreetmap.org/way/{f['properties'].get('osm_id')}"
    return w


def overview(lid: str) -> dict:
    m = meta(lid)
    c, b = m["centre"], m["bounds"]
    deposits = known_deposits_near(c["lat"], c["lon"], b)
    if lid == PILOT:
        man, qc = _j(MANIFESTS / "dataset_manifest.json"), _j(QA / "d1_qc_report.json")
        return {"location": m, "n_layers": len(man["layers"]), "n_pixels": man["n_pixels_in_aoi"],
                "sources": man["sources"], "source_note": man["aoi_definition"], "qc": qc,
                "known_gaps": man["known_gaps"], "known_deposits": deposits, "mn_status": mn_status(lid),
                "control_test": control_test()}
    d = _area_dir(lid)
    s = _j(d / "summary.json")
    gaps = ["No public 1:50k geology / fault map loaded for this area; lineament density is a DEM proxy.",
            "No geochemistry, geophysics or drilling data - tonnage and grade cannot be estimated.",
            "Scores are a transfer of the Bharweli model: they measure similarity to Bharweli ground, "
            "not proof of manganese."]
    if not m["in_india"]:
        gaps.insert(0, "Outside India: the model was trained on one Indian deposit; reliability is very low.")
    if s.get("osm_error"):
        gaps.append("OpenStreetMap quarry lookup failed during the scan; mapped workings may be missing.")
    return {"location": m, "n_layers": len(layers(lid)), "n_pixels": s["grid"]["width"] * s["grid"]["height"],
            "sources": [x | {"item_ids": [None] * x.get("n_items", 0)} for x in s["sources"]],
            "source_note": f"{s['half_size_km'] * 2:g} x {s['half_size_km'] * 2:g} km around "
                           f"{c['lat']:.4f}, {c['lon']:.4f} ({'your uploaded images' if s.get('input_mode') == 'user_upload' else 'public satellite archives'})",
            "qc": _area_qc(d), "known_gaps": gaps, "known_deposits": deposits, "summary": s,
            "mn_status": mn_status(lid), "control_test": control_test()}


# ------------------------------------------------------------------ is there manganese here? (honest answer)
CONTROL_PREFIX = "CONTROL no-Mn"     # areas scanned on purpose where no manganese is known (negative controls)


def mn_status(lid: str) -> dict:
    """Answer 'is there manganese here?' ONLY from recorded evidence - never from the model."""
    m = meta(lid)
    c = m["centre"]
    deps = known_deposits_near(c["lat"], c["lon"], m["bounds"], buffer_km=10, limit=60)
    inside = [d for d in deps if d["inside_area"]]
    mn_workings = [f["properties"].get("name") or "mapped manganese working"
                   for f in workings(lid)["features"] if f["properties"].get("is_manganese")]
    if inside or mn_workings:
        names = list(dict.fromkeys([d["name"] for d in inside] + mn_workings))
        status, text = "recorded", (f"Manganese is recorded here: {len(names)} known deposit(s)/working(s) inside the "
                                    f"area ({', '.join(names[:5])}{'...' if len(names) > 5 else ''}). Sources: USGS MRDS, "
                                    "OpenStreetMap.")
    elif deps:
        status, text = "nearby", (f"No manganese is recorded inside this area. The nearest recorded deposit is "
                                  f"{deps[0]['name']} ({deps[0]['development_status'].lower()}), "
                                  f"{deps[0]['distance_km']:.1f} km from the centre.")
    else:
        status, text = "none_recorded", "No manganese deposit or working is recorded inside this area or within 10 km."
    try:
        from .d6_detector.presence import presence
        pr = presence(c["lat"], c["lon"])
        if status == "recorded":                  # recorded inside the area beats a centre-point answer
            pr = pr | {"answer": "present", "text": "Manganese is present here (recorded)."}
    except Exception:
        pr = None
    return {"status": status, "text": text, "n_inside": len(inside), "n_nearby": len(deps), "presence": pr,
            "note": "Satellite similarity alone cannot confirm or rule out manganese (see the control test)."}


@lru_cache(maxsize=4)
def _control_test(stamp: tuple) -> dict:
    ctrl, mn = [], []
    for p in sorted(AREAS.glob("AREA_*/summary.json")):
        s = _j(p)
        frac = s["results"]["fraction_above_bharweli_target_threshold"]
        name = " ".join(str(s["name"]).split())
        if name.startswith(CONTROL_PREFIX):
            ctrl.append({"name": name.split(": ", 1)[-1], "fraction_flagged": frac})
            continue
        c = s["centre"]
        if any(d["inside_area"] for d in known_deposits_near(c["lat"], c["lon"], s["grid"]["wgs84_bounds"],
                                                              buffer_km=0, limit=5)):
            mn.append({"name": name, "fraction_flagged": frac})
    passes = bool(ctrl and mn) and max(x["fraction_flagged"] for x in ctrl) < min(x["fraction_flagged"] for x in mn)
    if not ctrl:
        text = "No negative-control areas analysed yet, so the model's ability to separate manganese ground is untested."
    elif passes:
        text = "In every control area without manganese the model flagged less ground than in every manganese area."
    else:
        c_rng = f"{min(x['fraction_flagged'] for x in ctrl):.0%}-{max(x['fraction_flagged'] for x in ctrl):.0%}"
        m_rng = (f"{min(x['fraction_flagged'] for x in mn):.0%}-{max(x['fraction_flagged'] for x in mn):.0%}" if mn else "n/a")
        text = (f"FAILED: in {len(ctrl)} places with no manganese ({', '.join(x['name'] for x in ctrl)}) the model "
                f"flagged {c_rng} of the ground - as much as or more than in places with recorded manganese "
                f"({m_rng}). So that model cannot tell manganese ground from other ground and is not used in answers.")
    return {"passes": passes, "text": text, "controls": ctrl, "manganese_areas": mn}


def control_test() -> dict:
    """Negative-control test of the model: does it flag less ground where there is NO manganese?"""
    return _control_test(tuple(sorted((p.parent.name, p.stat().st_mtime) for p in AREAS.glob("AREA_*/summary.json"))))


# ------------------------------------------------------------------ what is at this point? (map hover)
@lru_cache(maxsize=64)
def _raster(path: str):
    import rasterio
    return rasterio.open(path)


def _pixel(path: Path, lon: float, lat: float):
    from pyproj import Transformer
    if not path.exists():
        return None
    r = _raster(str(path))
    x, y = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True).transform(lon, lat)
    row, col = r.index(x, y)
    if not (0 <= row < r.height and 0 <= col < r.width):
        return None
    from rasterio.windows import Window
    v = float(r.read(1, window=Window(col, row, 1, 1))[0, 0])
    return v if math.isfinite(v) else None


@lru_cache(maxsize=32)
def _hover_context(lid: str, stamp: float):
    """Known deposits + mapped Mn workings + targets for a location (cached per location version)."""
    from shapely.geometry import shape
    m = meta(lid)
    c = m["centre"]
    deps = known_deposits_near(c["lat"], c["lon"], m["bounds"], buffer_km=10, limit=60)
    wk = [(f["properties"].get("name") or "Mapped quarry", shape(f["geometry"]), bool(f["properties"].get("is_manganese")))
          for f in workings(lid)["features"]]
    tg = [(f["properties"]["target_id"], shape(f["geometry"])) for f in targets(lid)["features"]]
    return m, deps, wk, tg


def point_info(lid: str, lat: float, lon: float) -> dict:
    """Everything known about one point - used by the map hover readout."""
    from shapely.geometry import Point
    stamp = (AREAS / lid / "summary.json").stat().st_mtime if lid != PILOT else 0.0
    m, deps, wk, tg = _hover_context(lid, stamp)
    w, s, e, n = m["bounds"]
    inside = w <= lon <= e and s <= lat <= n
    out = {"inside_area": inside, "lat": lat, "lon": lon}
    pt = Point(lon, lat)
    mn_working = next((nm for nm, g, is_mn in wk if is_mn and g.contains(pt)), None)
    other_quarry = next((nm for nm, g, is_mn in wk if not is_mn and g.contains(pt)), None)
    nearest = min(deps, key=lambda d: _km(lat, lon, d["lat"], d["lon"]), default=None)
    near_m = _km(lat, lon, nearest["lat"], nearest["lon"]) * 1000 if nearest else None
    out["recorded_manganese"] = (
        {"name": mn_working, "source": "OpenStreetMap", "status": "mapped manganese working", "distance_m": 0}
        if mn_working else
        {"name": nearest["name"], "source": "USGS MRDS", "status": nearest["development_status"],
         "distance_m": round(near_m), "url": nearest["url"], "lat": nearest["lat"], "lon": nearest["lon"]}
        if nearest and near_m <= 500 else None)
    out["nearest_recorded_manganese"] = ({"name": nearest["name"], "status": nearest["development_status"],
                                          "distance_m": round(near_m)} if nearest else None)
    out["in_other_quarry"] = other_quarry
    out["in_target"] = next((tid for tid, g in tg if g.contains(pt)), None)
    out["detector_probability"] = None             # only from a detector that PASSED validation
    try:
        from .d6_detector.apply import LOC_DIR
        from .d6_detector.detector import CARD
        if CARD.exists() and _j(CARD).get("passes") and inside:
            out["detector_probability"] = _pixel(LOC_DIR / lid / "mn_probability.tif", lon, lat)
    except Exception:
        pass
    try:
        from .d6_detector.presence import presence
        out["presence"] = presence(lat, lon, out["detector_probability"])
    except Exception:
        out["presence"] = None
    if inside:
        if lid == PILOT:
            out["similarity"] = _pixel(RASTERS / "prospectivity_combined.tif", lon, lat)
            out["novelty"] = None
        else:
            d = AREAS / lid / "rasters"
            out["similarity"] = _pixel(d / "prospectivity_transfer.tif", lon, lat)
            out["novelty"] = _pixel(d / "novelty.tif", lon, lat)
    return out


# ------------------------------------------------------------------ targets
def _priority(score, novelty):
    if novelty is not None and novelty >= 3:
        return "low"
    return "high" if score >= 0.95 else "medium" if score >= 0.92 else "low"


def _enrich_area_targets(lid: str) -> dict:
    """Hotspots + per-target model sub-scores, feature means and the nearest known working (cached)."""
    import rasterio
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from shapely.geometry import shape
    from shapely.ops import transform
    d = _area_dir(lid)
    cache, src = d / "targets.json", d / "hotspots.geojson"
    if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        return _j(cache)
    s = _j(d / "summary.json")
    hs = _j(src)
    crs = s["grid"]["crs"]
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    rast = {}
    for n in ("prospectivity_transfer_surface", "prospectivity_transfer_geologic", "B02", "B03", "B04", "B05",
              "B08", "B11", "B12", "albedo", "bsi", "clay_hydroxyl", "ene_lineament_density", "ferric_iron",
              "ferrous_iron", "lineament_density", "ndvi", "oxide_dark_index", "roughness_m", "sar_texture",
              "slope_deg", "tpi_m", "vh_db", "vh_vv_db", "vv_db"):
        p = d / "rasters" / f"{n}.tif"
        if p.exists():
            with rasterio.open(p) as r:
                rast[n] = r.read(1)
                tr, shp = r.transform, (r.height, r.width)
    # known workings: OSM manganese-tagged quarries in the area + USGS deposits near it
    known = []
    for f in _j(d / "workings.geojson")["features"]:
        g = shape(f["geometry"])
        known.append({"name": f["properties"].get("name") or "OSM-mapped quarry", "geom_utm": transform(to_utm, g),
                      "lon": g.centroid.x, "lat": g.centroid.y,
                      "source": "OpenStreetMap", "url": f"https://www.openstreetmap.org/way/{f['properties'].get('osm_id')}",
                      "is_manganese": bool(f["properties"].get("is_manganese")), "status": None})
    c = s["centre"]
    for k in known_deposits_near(c["lat"], c["lon"], s["grid"]["wgs84_bounds"], buffer_km=15, limit=40):
        from shapely.geometry import Point
        known.append({"name": k["name"], "geom_utm": transform(to_utm, Point(k["lon"], k["lat"])), "source": "USGS MRDS",
                      "lon": k["lon"], "lat": k["lat"],
                      "url": k["url"], "is_manganese": True, "status": k["development_status"]})
    feats = []
    for f in hs["features"]:
        p = f["properties"]
        geom_utm = transform(to_utm, shape(f["geometry"]))
        mask = ~geometry_mask([geom_utm], shp, tr, all_touched=True) if rast else None
        means = {n: float(np.nanmean(a[mask])) for n, a in rast.items() if mask is not None and mask.any()}
        mn = [k for k in known if k["is_manganese"]]
        if mn:
            near = min(mn, key=lambda k: k["geom_utm"].distance(geom_utm))
            dist = float(near["geom_utm"].distance(geom_utm))
            near_info = {k: near[k] for k in ("name", "source", "url", "status", "lon", "lat")}
        else:
            dist, near_info = None, None
        score = p["score"]
        prop = {"target_id": p["hotspot_id"], "score": score, "uncertainty": p["uncertainty"],
                "surface_analogue_score": means.pop("prospectivity_transfer_surface", score),
                "geologic_setting_score": means.pop("prospectivity_transfer_geologic", score),
                "area_ha": p["area_ha"], "centroid": p["centroid"],
                "dist_to_known_working_m": dist, "nearest_known_working": near_info,
                "novelty_mean_features_out_of_range": p["novelty_mean_features_out_of_range"],
                "priority": _priority(score, p["novelty_mean_features_out_of_range"]),
                "top_positive_drivers": p["top_positive_drivers"], "top_negative_drivers": p["top_negative_drivers"],
                "feature_means": means, "model_version": s["model_version"], "dataset_version": f"area:{lid}",
                "score_semantics": s["score_semantics"], "study_area_id": lid,
                "model_confidence": "low - transfer of the Bharweli model, unvalidated here"}
        feats.append({"type": "Feature", "geometry": f["geometry"], "properties": prop})
    out = {"type": "FeatureCollection", "features": feats}
    cache.write_text(json.dumps(out))
    return out


def targets(lid: str) -> dict:
    if lid == PILOT:
        g = _j(VECTORS / "prospectivity_targets.geojson")
        card = _j(MODELS / "prospectivity_model_card.json")
        osm = workings(PILOT)["features"]
        for f in g["features"]:
            f["properties"]["nearest_known_working"] = {
                "name": "Bharveli / MOIL Balaghat workings (OpenStreetMap)", "source": "OpenStreetMap",
                "url": osm[0]["properties"]["url"] if osm else None, "status": "Producer"}
        g["validation"] = {"verdict": card["validation_verdict"], "auc": card["best_mean_heldout_auc"],
                           "kind": "pilot",
                           "text": "With one known working held out, the best mean AUC is " +
                                   ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in card["best_mean_heldout_auc"].items()) +
                                   ". Treat targets as hypotheses for field checking."}
        ct = control_test()
        if not ct["passes"] and ct["controls"]:
            g["validation"]["text"] += " " + ct["text"]
        g["validation"]["control_test"] = ct
        return g
    g = _enrich_area_targets(lid)
    s = _j(_area_dir(lid) / "summary.json")
    ct = control_test()
    g["validation"] = {"verdict": "WEAK - transfer, unvalidated here" if ct["passes"] else "WEAK - failed the no-manganese control test",
                       "kind": "transfer", "control_test": ct,
                       "text": (ct["text"] + " " if not ct["passes"] else "") +
                               f"{s['results']['fraction_pixels_novel_ge3_features']:.0%} of this ground is unfamiliar to the model."}
    return g
