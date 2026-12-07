"""Unified FastAPI gateway for all five modules + the dashboard.

Run:  uvicorn mn_platform.api:app --port 8000      then open http://127.0.0.1:8000/
"""
from __future__ import annotations

import io
import json
import os
import threading
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .shared.config import (AREAS, DATASET_VERSION, MANIFESTS, MODELS, QA, RASTERS, REFERENCE, ROOT, STUDY_AREA_ID,
                            VECTORS)

app = FastAPI(title="Manganese Exploration Intelligence Platform - Bharweli pilot", version="1.0.0",
              description="D1 data - D2 prospectivity - D3 resources - D4 agents - D5 production")


@app.on_event("startup")
def _warm_caches():
    """Load the known-deposit catalogues and boundary index in the background, so the first search is fast."""
    def warm():
        try:
            from .d1_data.known_deposits import catalogue, suggest
            from .locations import _admin1
            catalogue()
            suggest("ba")
            _admin1()
        except Exception:
            pass                                   # caches fill lazily on first use instead
    threading.Thread(target=warm, daemon=True).start()


def _clean(o):
    """Recursively replace NaN/inf (not valid JSON) with None and numpy scalars with Python types."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _json(p):
    if not p.exists():
        raise HTTPException(404, f"{p.name} not built yet - run the pipeline (python run_pipeline.py)")
    return json.loads(p.read_text())


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(ROOT / "dashboard" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "study_area_id": STUDY_AREA_ID, "dataset_version": DATASET_VERSION,
            "built": {"dataset": (MANIFESTS / "dataset_manifest.json").exists(),
                      "prospectivity": (VECTORS / "prospectivity_targets.geojson").exists()}}


# ------------------------------------------------------------------ Offline World & India Vector Basemap
@app.get("/v1/basemap/world.geojson")
def basemap_world():
    """Serve simplified offline World country boundaries from Natural Earth for reliable map rendering."""
    cache_p = REFERENCE / "mn_sources" / "world_basemap_cache.json"
    if cache_p.exists():
        return Response(cache_p.read_bytes(), media_type="application/geo+json")
    src_p = REFERENCE / "mn_sources" / "ne_10m_admin_0_countries.geojson"
    if not src_p.exists():
        return {"type": "FeatureCollection", "features": []}
    from shapely.geometry import mapping, shape
    raw = json.loads(src_p.read_text(encoding="utf8"))
    feats = []
    for f in raw.get("features", []):
        try:
            geom = shape(f["geometry"]).simplify(0.10, preserve_topology=True)
            feats.append({
                "type": "Feature",
                "properties": {"name": f["properties"].get("ADMIN") or f["properties"].get("NAME") or ""},
                "geometry": mapping(geom),
            })
        except Exception:
            continue
    out_bytes = json.dumps({"type": "FeatureCollection", "features": feats}).encode("utf8")
    cache_p.write_bytes(out_bytes)
    return Response(out_bytes, media_type="application/geo+json")


@app.get("/v1/basemap/india-states.geojson")
def basemap_india_states():
    """Serve simplified offline Indian state & UT boundaries from Natural Earth."""
    cache_p = REFERENCE / "mn_sources" / "india_states_cache.json"
    if cache_p.exists():
        return Response(cache_p.read_bytes(), media_type="application/geo+json")
    src_p = REFERENCE / "mn_sources" / "ne_10m_admin_1_states_provinces.geojson"
    if not src_p.exists():
        return {"type": "FeatureCollection", "features": []}
    from shapely.geometry import mapping, shape
    raw = json.loads(src_p.read_text(encoding="utf8"))
    feats = []
    for f in raw.get("features", []):
        if (f.get("properties", {}).get("admin") or "").lower() != "india":
            continue
        try:
            geom = shape(f["geometry"]).simplify(0.02, preserve_topology=True)
            feats.append({
                "type": "Feature",
                "properties": {"name": f["properties"].get("name") or ""},
                "geometry": mapping(geom),
            })
        except Exception:
            continue
    out_bytes = json.dumps({"type": "FeatureCollection", "features": feats}).encode("utf8")
    cache_p.write_bytes(out_bytes)
    return Response(out_bytes, media_type="application/geo+json")


# ------------------------------------------------------------------ D1 exploration data
@app.get("/v1/exploration/datasets/{dataset_version}")
def dataset(dataset_version: str):
    m = _json(MANIFESTS / "dataset_manifest.json")
    if dataset_version not in (m["dataset_version"], "latest"):
        raise HTTPException(404, "unknown dataset_version")
    return m


@app.get("/v1/exploration/qc")
def qc():
    return _json(QA / "d1_qc_report.json")


@app.get("/v1/exploration/layers")
def layers():
    m = _json(MANIFESTS / "dataset_manifest.json")
    extra = [{"layer_name": n, "modality": "model_output"} for n in
             ("prospectivity_combined", "prospectivity_surface_analogue", "prospectivity_geologic_setting",
              "prospectivity_uncertainty") if (RASTERS / f"{n}.tif").exists()]
    return [{k: l[k] for k in ("layer_name", "modality", "units", "description")} for l in m["layers"]] + extra


@lru_cache(maxsize=64)
def _render(name: str, cmap: str, folder: str | None = None):
    """Reproject a UTM layer to EPSG:4326 and render as a transparent PNG for web-map overlay."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from rasterio.warp import Resampling, calculate_default_transform, reproject
    if folder and folder.startswith("detector:"):          # manganese detector output of a location
        from .d6_detector.apply import LOC_DIR
        path = LOC_DIR / folder.split(":", 1)[1] / f"{name}.tif"
    else:
        path = (RASTERS if folder is None else AREAS / folder / "rasters") / f"{name}.tif"
    if not path.exists():
        raise HTTPException(404, f"layer {name} not found")
    with rasterio.open(path) as src:
        tr, w, h = calculate_default_transform(src.crs, "EPSG:4326", src.width, src.height, *src.bounds)
        dst = np.full((h, w), np.nan, np.float32)
        reproject(rasterio.band(src, 1), dst, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=tr, dst_crs="EPSG:4326", resampling=Resampling.bilinear, dst_nodata=np.nan)
    finite = np.isfinite(dst)
    lo, hi = np.nanpercentile(dst, [2, 98]) if finite.any() else (0, 1)
    if name.startswith("prospectivity_") and "uncertainty" not in name:
        lo, hi = 0.5, 1.0
    if name == "novelty":
        lo, hi = 0.0, 6.0
    if name == "mn_probability":
        lo, hi = 0.0, 1.0
    norm = np.clip((dst - lo) / (hi - lo + 1e-12), 0, 1)
    rgba = plt.get_cmap(cmap)(np.nan_to_num(norm))
    rgba[..., 3] = np.where(finite, 0.8, 0)
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    west, north = tr.c, tr.f
    east, south = west + tr.a * w, north + tr.e * h
    return buf.getvalue(), [[south, west], [north, east]], [float(lo), float(hi)]


@app.get("/v1/exploration/layers/{name}.png")
def layer_png(name: str, cmap: str = "viridis"):
    png, _, _ = _render(name, cmap)
    return Response(png, media_type="image/png")


@app.get("/v1/exploration/layers/{name}/meta")
def layer_meta(name: str, cmap: str = "viridis"):
    _, bounds, rng = _render(name, cmap)
    return {"bounds": bounds, "range": rng, "cmap": cmap}


@app.get("/v1/exploration/workings")
def workings():
    d = json.loads((REFERENCE / "osm_quarries.json").read_text(encoding="utf8"))
    feats = [{"type": "Feature", "properties": {"osm_id": e["id"], **e.get("tags", {})},
              "geometry": {"type": "Polygon", "coordinates": [[[g["lon"], g["lat"]] for g in e["geometry"]]]}}
             for e in d["elements"]]
    return {"type": "FeatureCollection", "features": feats}


# ------------------------------------------------------------------ D2 prospectivity
@app.get("/v1/prospectivity/targets")
def targets():
    return _json(VECTORS / "prospectivity_targets.geojson")


@app.get("/v1/prospectivity/explain/{target_id}")
def explain(target_id: str):
    for f in targets()["features"]:
        if f["properties"]["target_id"] == target_id:
            p = f["properties"]
            return {k: p[k] for k in ("target_id", "score", "uncertainty", "surface_analogue_score",
                                      "geologic_setting_score", "top_positive_drivers", "top_negative_drivers",
                                      "feature_means", "score_semantics", "model_confidence")}
    raise HTTPException(404, "unknown target")


@app.get("/v1/prospectivity/metrics/{model_version}")
def metrics(model_version: str):
    card = _json(MODELS / "prospectivity_model_card.json")
    if model_version not in (card["model_version"], "latest"):
        raise HTTPException(404, "unknown model_version")
    return card


# ------------------------------------------------------------------ D3 resources
class ResourceRequest(BaseModel):
    cutoff_pct: float = Field(10.0, ge=0, le=45)
    spacing_u: float = Field(100.0, ge=25, le=400, description="drill spacing along strike (m)")
    spacing_v: float = Field(80.0, ge=20, le=300, description="drill spacing down dip (m)")
    n_real: int = Field(60, ge=10, le=300)


@app.post("/v1/resources/estimate")
def resources(req: ResourceRequest):
    from .d3_resources.estimate import estimate
    return _clean(estimate(cutoff_pct=req.cutoff_pct, spacing_u=req.spacing_u, spacing_v=req.spacing_v, n_real=req.n_real))


@app.get("/v1/resources/reference")
def resource_reference():
    return _json(REFERENCE / "resource_reference.json")


@app.get("/v1/resources/drilling-voi")
def voi():
    from .d4_agents.agents import _voi
    return _clean(_voi())


class DrillholeUpload(BaseModel):
    collar_csv: str = Field(..., description="hole_id,x,y,z[,azimuth,dip,depth]  (or lon,lat instead of x,y)")
    assay_csv: str = Field(..., description="hole_id,from_m,to_m,mn_pct[,density_t_m3]")
    survey_csv: str | None = Field(None, description="hole_id,depth_m,azimuth,dip (optional)")
    cutoff_pct: float = Field(10.0, ge=0, le=45)
    strike_az_deg: float | None = Field(None, description="leave empty to fit the ore plane from the data")
    dip_deg: float | None = None
    default_density_t_m3: float = Field(3.6, gt=1, lt=6)
    n_real: int = Field(60, ge=10, le=200)


@app.post("/v1/resources/estimate-drillholes")
def resources_from_drillholes(req: DrillholeUpload):
    """Real estimate from uploaded drillhole tables (same QA / kriging / simulation as the synthetic test)."""
    from .d3_resources.drillholes import read_tables, to_plane
    from .d3_resources.estimate import estimate
    try:
        c, a, s = read_tables(req.collar_csv, req.assay_csv, req.survey_csv)
        df, info = to_plane(c, a, s, req.cutoff_pct, req.strike_az_deg, req.dip_deg, req.default_density_t_m3)
        return _clean(estimate(df, cutoff_pct=req.cutoff_pct, n_real=req.n_real, source_info=info))
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/v1/resources/template/{table}.csv")
def drillhole_template(table: str):
    """Example tables (synthetic deposit placed at the Bharweli mine in UTM 44N) - shows the format."""
    from .d3_resources.drillholes import template_tables
    t = _template_cache()
    if table not in t:
        raise HTTPException(404, "table must be collar, survey or assay")
    return Response(t[table], media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="example_{table}.csv"'})


@lru_cache(maxsize=1)
def _template_cache():
    from .d3_resources.drillholes import template_tables
    return template_tables()


# ------------------------------------------------------------------ area scan (model transfer)
class ScanRequest(BaseModel):
    lat: float = Field(..., ge=-60, le=72)
    lon: float = Field(..., ge=-180, le=180)
    half_size_km: float = Field(4.0, ge=1, le=8)
    name: str | None = Field(None, max_length=80)


_JOBS: dict[str, dict] = {}


@app.post("/v1/areas/scan")
def scan(req: ScanRequest):
    """Start a background scan (2-4 min: real satellite download + scoring). Poll /v1/areas/jobs/{area_id}."""
    from .d2_prospectivity.area_scan import area_id_for, scan_area
    aid = area_id_for(req.lat, req.lon, min(max(req.half_size_km, 1.0), 8.0))
    job = _JOBS.get(aid)
    if job and job["status"] == "running":
        return job
    job = _JOBS[aid] = {"area_id": aid, "status": "running", "log": []}

    def run():
        try:
            scan_area(req.lat, req.lon, req.half_size_km, req.name, progress=job["log"].append)
            job["status"] = "done"
        except Exception as e:  # report, don't crash the server
            job["status"], job["error"] = "failed", str(e)
    threading.Thread(target=run, daemon=True).start()
    return job


@app.get("/v1/areas/jobs/{area_id}")
def scan_job(area_id: str):
    if area_id in _JOBS:
        return _JOBS[area_id]
    if (AREAS / area_id / "summary.json").exists():
        return {"area_id": area_id, "status": "done", "log": []}
    raise HTTPException(404, "unknown job")


@app.get("/v1/areas")
def areas():
    from .d2_prospectivity.area_scan import list_areas
    return list_areas()


def _area_dir(area_id: str):
    from .d2_prospectivity.area_scan import safe_area_id
    try:
        d = AREAS / safe_area_id(area_id)
    except ValueError:
        raise HTTPException(400, "bad area id")
    if not (d / "summary.json").exists():
        raise HTTPException(404, "area not scanned")
    return d


@app.get("/v1/areas/{area_id}")
def area_summary(area_id: str):
    d = _area_dir(area_id)
    return {"summary": json.loads((d / "summary.json").read_text()),
            "hotspots": json.loads((d / "hotspots.geojson").read_text()),
            "workings": json.loads((d / "workings.geojson").read_text())}


@app.get("/v1/areas/{area_id}/layers/{name}.png")
def area_layer_png(area_id: str, name: str, cmap: str = "viridis"):
    d = _area_dir(area_id)
    png, _, _ = _render(name, cmap, d.name)
    return Response(png, media_type="image/png")


@app.get("/v1/areas/{area_id}/layers/{name}/meta")
def area_layer_meta(area_id: str, name: str, cmap: str = "viridis"):
    d = _area_dir(area_id)
    _, bounds, rng = _render(name, cmap, d.name)
    return {"bounds": bounds, "range": rng, "cmap": cmap}


# ------------------------------------------------------------------ locations (pilot + analysed areas)
def _loc_call(fn, lid, *a):
    try:
        return _clean(fn(lid, *a))
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, f"unknown location {lid} - analyse it first")


@app.get("/v1/locations")
def locations_list():
    """The Bharweli pilot plus every analysed area; any of them can be the dashboard's active location."""
    from .locations import list_locations
    return _clean(list_locations())


@app.get("/v1/locations/{location_id}")
def location_meta(location_id: str):
    from .locations import meta
    return _loc_call(meta, location_id)


@app.get("/v1/locations/{location_id}/overview")
def location_overview(location_id: str):
    """Exploration-data panel for a location: sources, QC, known gaps, known deposits nearby."""
    from .locations import overview
    return _loc_call(overview, location_id)


@app.get("/v1/locations/{location_id}/layers")
def location_layers(location_id: str):
    from .locations import layers
    return _loc_call(layers, location_id)


@app.get("/v1/locations/{location_id}/targets")
def location_targets(location_id: str):
    """Prospectivity targets (pilot targets or area hotspots) with one common property set."""
    from .locations import targets
    return _loc_call(targets, location_id)


@app.get("/v1/locations/{location_id}/point")
def location_point(location_id: str, lat: float, lon: float):
    """What is at this point: recorded manganese (USGS / OpenStreetMap), model similarity, novelty."""
    from .locations import point_info
    return _loc_call(point_info, location_id, lat, lon)


@app.get("/v1/presence")
def presence_at(lat: float, lon: float):
    """'Can manganese be present here?' for any point on Earth (recorded deposits + validated screens)."""
    from .d6_detector.presence import presence
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise HTTPException(422, "lat/lon out of range")
    return _clean(presence(lat, lon))


@app.get("/v1/detector/geology")
def geology_card():
    """Validation report of the rock-type (geology) screen."""
    from .d6_detector.geology import CARD
    if not CARD.exists():
        raise HTTPException(404, "geology screen not built yet")
    return json.loads(CARD.read_text())


@app.get("/v1/detector")
def detector_card():
    """The multi-site manganese detector's validation report (pass criteria, metrics, India test)."""
    from .d6_detector.detector import CARD
    if not CARD.exists():
        return {"trained": False, "passes": False, "note": "detector not trained yet - its training data is being collected"}
    return json.loads(CARD.read_text()) | {"trained": True}


@app.get("/v1/locations/{location_id}/detector")
def location_detector(location_id: str):
    from .d6_detector.apply import highlights, result
    from .locations import meta
    _loc_call(meta, location_id)                       # 404 for unknown locations
    job = _JOBS.get(f"DET_{location_id}")
    return _clean({"result": result(location_id), "highlights": highlights(location_id), "job": job})


@app.post("/v1/locations/{location_id}/detector")
def location_detector_run(location_id: str):
    """Run the manganese detector on a location (background job, ~1-3 min). Refused unless validated."""
    from .d6_detector.apply import detect
    from .d6_detector.detector import CARD
    if not CARD.exists() or not json.loads(CARD.read_text()).get("passes"):
        raise HTTPException(409, "the manganese detector has not passed its validation test, so it is not used")
    from .locations import meta
    _loc_call(meta, location_id)                       # 404 for unknown locations
    key = f"DET_{location_id}"
    if _JOBS.get(key, {}).get("status") == "running":
        return _JOBS[key]
    job = _JOBS[key] = {"area_id": key, "status": "running", "log": []}

    def run():
        try:
            detect(location_id, progress=job["log"].append)
            job["status"] = "done"
        except Exception as e:
            job["status"], job["error"] = "failed", str(e)
    threading.Thread(target=run, daemon=True).start()
    return job


@app.get("/v1/locations/{location_id}/detector/layer.png")
def location_detector_png(location_id: str):
    png, _, _ = _render("mn_probability", "RdYlGn_r", f"detector:{location_id}")
    return Response(png, media_type="image/png")


@app.get("/v1/locations/{location_id}/detector/layer/meta")
def location_detector_meta(location_id: str):
    _, bounds, rng = _render("mn_probability", "RdYlGn_r", f"detector:{location_id}")
    return {"bounds": bounds, "range": rng}


@app.get("/v1/locations/{location_id}/workings")
def location_workings(location_id: str):
    from .locations import workings
    return _loc_call(workings, location_id)


# ------------------------------------------------------------------ known Mn locations by place name
@app.get("/v1/places/suggest")
def places_suggest(q: str = ""):
    """Autocomplete from the local catalogue of known Mn deposits (no external call per keystroke)."""
    from .d1_data.known_deposits import suggest
    try:
        return suggest(q)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.get("/v1/places/search")
def places_search(q: str):
    """Top 10 known manganese deposits (USGS MRDS, location-checked) for a district, state, mine or place."""
    from .d1_data.known_deposits import search
    try:
        return _clean(search(q))
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))


# ------------------------------------------------------------------ image packages (India): fetch -> folder -> zip
class PackageRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    lat: float = Field(..., ge=6, le=37.5)
    lon: float = Field(..., ge=68, le=98)
    half_size_km: float = Field(3.0, ge=1, le=8)


def _pkg_call(fn, *a):
    from .d1_data.packages import PackageError
    try:
        return _clean(fn(*a))
    except FileNotFoundError:
        raise HTTPException(404, "unknown package")
    except PackageError as e:
        raise HTTPException(422, str(e))


@app.get("/v1/packages")
def packages_list():
    """Image packages stored in the project folder image_packages/."""
    from .d1_data.packages import list_packages
    return _clean(list_packages())


@app.post("/v1/packages")
def packages_create(req: PackageRequest):
    """Fetch all images for a place in India into image_packages/<name>/ and zip them (background job)."""
    from .d1_data.packages import PACKAGES, PackageError, _in_india, create, safe_name
    try:
        n = safe_name(req.name)
    except PackageError as e:
        raise HTTPException(422, str(e))
    if (PACKAGES / n / "manifest.json").exists():
        raise HTTPException(422, f"a package called '{n}' already exists - choose another name")
    if not _in_india(req.lat, req.lon):
        raise HTTPException(422, "this feature is for places inside India - pick a point on the India map")
    key = f"PKG_{n}"
    if _JOBS.get(key, {}).get("status") == "running":
        return _JOBS[key]
    job = _JOBS[key] = {"area_id": key, "package": n, "status": "running", "log": []}

    def run():
        try:
            create(req.name, req.lat, req.lon, req.half_size_km, progress=job["log"].append)
            job["status"] = "done"
        except Exception as e:
            job["status"], job["error"] = "failed", str(e)
    threading.Thread(target=run, daemon=True).start()
    return job


@app.get("/v1/packages/{name}")
def packages_get(name: str):
    from .d1_data.packages import get
    return _pkg_call(get, name)


@app.get("/v1/packages/{name}/zip")
def packages_zip(name: str):
    from .d1_data.packages import zip_path
    p = _pkg_call(lambda n: str(zip_path(n)), name)
    return FileResponse(p, media_type="application/zip", filename=os.path.basename(p))


class PackageUse(BaseModel):
    name: str


@app.post("/v1/uploads/from-package")
def upload_from_package(req: PackageUse):
    """Start 'Find Mn from your images' with a package from the project folder - no browser upload needed."""
    from .d1_data.packages import get, zip_path
    from .d2_prospectivity.image_upload import add_file, load_session, new_session, session_status
    m = _pkg_call(get, req.name)
    zp = zip_path(req.name)
    s = _upload_call(new_session, m["centre"]["lat"], m["centre"]["lon"], min(m["half_size_km"], 8.0),
                     m.get("display_name") or m["name"])
    results = _upload_call(add_file, s["session_id"], zp, zp.name)
    return _clean({"results": results, "session": session_status(load_session(s["session_id"])), "package": m})


# ------------------------------------------------------------------ find Mn from the user's own images
class UploadSessionRequest(BaseModel):
    lat: float = Field(..., ge=-60, le=72)
    lon: float = Field(..., ge=-180, le=180)
    half_size_km: float = Field(3.0, ge=1, le=8)
    name: str | None = Field(None, max_length=80)


class AnalyseUploadRequest(BaseModel):
    auto_fill_missing: bool = Field(False, description="download any missing layer from the public archive")
    s2_boa_offset: str = Field("auto", pattern="^(auto|yes|no)$",
                               description="Sentinel-2 L2A baseline>=04.00 +1000 DN offset present in the uploads?")


MAX_UPLOAD_BYTES = 2_500_000_000


def _upload_call(fn, *a, **k):
    from .d2_prospectivity.image_upload import UploadError
    try:
        return _clean(fn(*a, **k))
    except FileNotFoundError:
        raise HTTPException(404, "unknown upload session")
    except UploadError as e:
        raise HTTPException(422, str(e))


@app.get("/v1/uploads/requirements")
def upload_requirements():
    """Which images are needed, how many, where to download them, and what cannot be used."""
    from .d2_prospectivity.image_upload import REQUIREMENTS, SLOTS
    return {"requirements": REQUIREMENTS, "slots": SLOTS}


@app.post("/v1/uploads")
def upload_session(req: UploadSessionRequest):
    """Step 1: the place. Returns the download box and the image checklist for it."""
    from .d2_prospectivity.image_upload import new_session
    return _upload_call(new_session, req.lat, req.lon, req.half_size_km, req.name)


def _unstick(session_id: str):
    """A session left 'running' by a server restart (no live job) becomes editable again."""
    from .d2_prospectivity.image_upload import _save, load_session
    s = load_session(session_id)
    if s["status"] == "running" and _JOBS.get(session_id, {}).get("status") != "running":
        s["status"] = "collecting"
        _save(s)


@app.get("/v1/uploads/{session_id}")
def upload_status(session_id: str):
    from .d2_prospectivity.image_upload import load_session, session_status
    _upload_call(_unstick, session_id)
    return _upload_call(lambda: session_status(load_session(session_id)))


@app.post("/v1/uploads/{session_id}/files")
def upload_files(session_id: str, files: list[UploadFile] = File(...), slot: str | None = Form(None)):
    """Step 2: upload one or more files (single bands, multi-band GeoTIFF, or a whole .zip product).
    Each is identified, checked and reprojected; the updated checklist is returned."""
    import re as _re

    from .d2_prospectivity.image_upload import UploadError, _base, add_file, load_session, session_status
    _upload_call(_unstick, session_id)
    up = _base(session_id) / "upload"
    up.mkdir(parents=True, exist_ok=True)
    results = []
    for f in files:
        name = _re.sub(r"[^A-Za-z0-9._()\-]", "_", (f.filename or "upload").replace("\\", "/").split("/")[-1])[:160]
        dest = up / name
        size = 0
        with open(dest, "wb") as out:
            while chunk := f.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"{name} is larger than 2.5 GB")
                out.write(chunk)
        try:
            results += add_file(session_id, dest, name, slot or None)
        except UploadError as e:
            results.append({"ok": False, "file": name, "error": str(e)})
    return _clean({"results": results, "session": session_status(load_session(session_id))})


@app.delete("/v1/uploads/{session_id}/slots/{slot}")
def upload_clear_slot(session_id: str, slot: str):
    from .d2_prospectivity.image_upload import clear_slot
    return _upload_call(clear_slot, session_id, slot)


@app.post("/v1/uploads/{session_id}/analyse")
def upload_analyse(session_id: str, req: AnalyseUploadRequest):
    """Step 3: run the model on the uploaded images (background job). Poll /v1/areas/jobs/{session_id};
    results are then served by the normal /v1/areas/{session_id} endpoints."""
    from .d2_prospectivity.image_upload import analyse, load_session, session_status
    st = _upload_call(lambda: session_status(load_session(session_id)))
    if st["missing"] and not req.auto_fill_missing:
        raise HTTPException(422, "missing required layers: " + ", ".join(st["missing"]))
    job = _JOBS.get(session_id)
    if job and job["status"] == "running":
        return job
    job = _JOBS[session_id] = {"area_id": session_id, "status": "running", "log": []}

    def run():
        try:
            analyse(session_id, req.auto_fill_missing, req.s2_boa_offset, progress=job["log"].append)
            job["status"] = "done"
        except Exception as e:
            job["status"], job["error"] = "failed", str(e)
    threading.Thread(target=run, daemon=True).start()
    return job


# ------------------------------------------------------------------ D4 agents
class RunRequest(BaseModel):
    target_id: str
    location_id: str = Field("pilot", max_length=120, description="'pilot' or an analysed AREA_... id")


class ReviewRequest(BaseModel):
    decision: str = Field(..., pattern="^(APPROVED|REJECTED|NEEDS_MORE_EVIDENCE)$")
    reviewer: str
    comment: str = ""


@app.post("/v1/agents/recommendations/run")
def run_agents(req: RunRequest):
    from .d4_agents.agents import run_recommendation
    try:
        return _clean(run_recommendation(req.target_id, req.location_id))
    except KeyError:
        raise HTTPException(404, "unknown target_id")
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "unknown location_id")


@app.get("/v1/agents/recommendations")
def list_recs(location_id: str | None = None):
    from .d4_agents.agents import list_recommendations
    return list_recommendations(location_id)


@app.get("/v1/agents/recommendations/{recommendation_id}")
def get_rec(recommendation_id: str):
    from .d4_agents.agents import get_recommendation
    try:
        return get_recommendation(recommendation_id)
    except FileNotFoundError:
        raise HTTPException(404, "unknown recommendation")


@app.post("/v1/agents/recommendations/{recommendation_id}/review")
def review_rec(recommendation_id: str, req: ReviewRequest):
    from .d4_agents.agents import review
    try:
        return review(recommendation_id, req.decision, req.reviewer, req.comment)
    except FileNotFoundError:
        raise HTTPException(404, "unknown recommendation")


# ------------------------------------------------------------------ D5 production
class ForecastRequest(BaseModel):
    scenario_ids: list[str] | None = None
    horizon_end: int = Field(2030, ge=2025, le=2040)


@app.post("/v1/production/forecast")
def forecast(req: ForecastRequest):
    from .d5_production.forecast import run_forecast
    try:
        return _clean(run_forecast(req.scenario_ids, req.horizon_end))
    except KeyError as e:
        raise HTTPException(404, f"unknown scenario {e}")


@app.get("/v1/production/scenarios")
def scenarios():
    from .d5_production.forecast import DEFAULT_SCENARIOS
    return [{"scenario_id": s.scenario_id, "label": s.label, "description": s.description,
             "assumptions": s.assumptions} for s in DEFAULT_SCENARIOS.values()]


# ──────────────────────────────────────────────────────────────────────────────
# D7  SPECTRAL MODEL PREDICT – trained 5-step pipeline for ANY new location
# ──────────────────────────────────────────────────────────────────────────────

class SpectralPredictRequest(BaseModel):
    lat:  float = Field(..., ge=-90,  le=90,  description="Latitude  (WGS84)")
    lon:  float = Field(..., ge=-180, le=180, description="Longitude (WGS84)")
    name: str   = Field("",  description="Optional site name")
    # Optional: caller can supply raw band reflectances directly (0–1 range).
    # If omitted the platform uses the nearest feature in the training catalogue
    # (offline) or fetches a live satellite patch (when rasterio/xarray are available).
    bands: dict | None = Field(
        None,
        description=(
            "Optional Sentinel-2 band reflectances to skip satellite fetch. "
            "Keys: B02, B03, B04, B05, B08, B11, B12 (0-1 float). "
            "All other statistics are estimated from these seven values."
        ),
    )
    force_download: bool = False


class SpectralPredictResponse(BaseModel):
    lat:             float
    lon:             float
    site_name:       str
    mn_probability:  float
    verdict:         str
    estimated_grade: str
    geology_class:   str
    step_scores:     dict
    evidence:        list[str]
    source:          str
    note:            str | None = None


def _load_spectral_bundle():
    """Cache the trained spectral model bundle in memory."""
    spectral_path = ROOT / "models" / "mn_spectral_model.joblib"
    if not spectral_path.exists():
        raise HTTPException(
            503,
            "Spectral model not trained yet. Run:  py mn_model_train.py --train",
        )
    import joblib
    return joblib.load(spectral_path)


_SPECTRAL_BUNDLE: dict | None = None
_SPECTRAL_LOCK = threading.Lock()


def _spectral_bundle() -> dict:
    global _SPECTRAL_BUNDLE
    if _SPECTRAL_BUNDLE is None:
        with _SPECTRAL_LOCK:
            if _SPECTRAL_BUNDLE is None:
                _SPECTRAL_BUNDLE = _load_spectral_bundle()
    return _SPECTRAL_BUNDLE


@app.post("/v1/spectral/predict", response_model=SpectralPredictResponse,
          summary="Predict manganese probability for any lat/lon using the 5-step spectral model",
          tags=["D7 Spectral Detector"])
def spectral_predict(req: SpectralPredictRequest):
    """
    **Predict whether a new location contains manganese.**

    The 5-step spectral pipeline (Band Ratios → PCA → SAM → CEM → Geology)
    trained on 70 % of 663 global MRDS known-deposit sites is applied to the
    requested coordinates.

    **Input options (in order of preference):**
    1. Supply `bands` dict (B02–B12 reflectances 0–1) for an instant offline prediction.
    2. Leave `bands` null and have satellite images already in `data/areas/` for the point.
    3. Leave `bands` null with no local images → platform fetches from Planetary Computer
       (requires the full geospatial stack: rasterio, xarray, pystac-client).
    4. Fallback: nearest known-deposit feature statistics are used as a proxy.

    **Returns:** probability, verdict (High / Moderate / Low / Unlikely),
    qualitative grade estimate, geology class, per-step scores, and key evidence.
    """
    import json, math
    from pathlib import Path

    bnd = _spectral_bundle()
    BANDS_LIST = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]
    EPS = 1e-6

    geo_cache_path = ROOT / "data" / "detector" / "geology_cache.json"
    geo_cache = json.loads(geo_cache_path.read_text()) if geo_cache_path.exists() else {}

    source = "unknown"

    # ── Option A: caller supplied raw band values ────────────────────────────
    if req.bands:
        missing = [b for b in BANDS_LIST if b not in req.bands]
        if missing:
            raise HTTPException(422, f"Missing band(s) in request: {missing}")
        # Build a minimal site_stats dict from band means only;
        # other statistics are estimated as 0.5 × mean (conservative approximation)
        site_stats = {}
        for band in BANDS_LIST:
            v = float(req.bands[band])
            site_stats[f"{band}__mean"]     = v
            site_stats[f"{band}__std"]      = v * 0.15     # typical CV ~15 %
            site_stats[f"{band}__p10"]      = v * 0.80
            site_stats[f"{band}__p90"]      = v * 1.20
            site_stats[f"{band}__contrast"] = 0.0           # unknown without neighbours
        source = "caller-supplied band values"

    # ── Option B: pre-downloaded images in data/areas/ ──────────────────────
    else:
        area_id = (f"AREA_{req.lat:.4f}N_{req.lon:.4f}E_1p5km"
                   .replace(".", "p").replace("-", "m"))
        area_raw = ROOT / "data" / "areas" / area_id / "raw"
        if area_raw.exists() and (area_raw / "raw_s2_B12.tif").exists():
            try:
                from mn_platform.d1_data.features import compute_features
                from mn_platform.d6_detector.dataset import summarise, PATCH_HALF_M, INNER_RADIUS_M
                from mn_platform.shared.config import grid_around, RESOLUTION_M
                grid = grid_around(req.lon, req.lat, PATCH_HALF_M, RESOLUTION_M)
                feats_dict = compute_features(area_raw)
                site_stats = summarise(feats_dict, grid.res)
                source = f"pre-downloaded images ({area_id})"
            except Exception as e:
                site_stats = None
                source = f"image read failed: {e}"
        else:
            site_stats = None

        # ── Option C: live satellite fetch ───────────────────────────────────
        if site_stats is None:
            try:
                from mn_platform.d6_detector.dataset import patch_features, PATCH_HALF_M
                site_stats = patch_features(req.lat, req.lon, half_m=PATCH_HALF_M)
                source = "live Planetary Computer satellite fetch"
            except Exception as e:
                site_stats = None
                _fetch_err = str(e)

        # ── Option D: nearest training site (offline fallback) ───────────────
        if site_stats is None:
            import pandas as pd
            feat_path = ROOT / "data" / "detector" / "features.parquet"
            df = pd.read_parquet(feat_path)
            dists = np.hypot(df["lat"] - req.lat, df["lon"] - req.lon)
            nearest = df.iloc[dists.argmin()]
            dist_km = float(dists.min() * 111)
            site_stats = nearest.to_dict()
            source = f"nearest training site proxy ({nearest['name']}, {dist_km:.0f} km away)"

    # ── Run the prediction ───────────────────────────────────────────────────
    import sys
    sys.path.insert(0, str(ROOT))
    from mn_model_train import predict_from_stats

    try:
        result = predict_from_stats(site_stats, req.lat, req.lon, geo_cache=geo_cache)
    except Exception as e:
        raise HTTPException(500, f"Prediction error: {e}")

    return SpectralPredictResponse(
        lat             = req.lat,
        lon             = req.lon,
        site_name       = req.name or f"({req.lat:.4f}°N, {req.lon:.4f}°E)",
        mn_probability  = result["mn_probability"],
        verdict         = result["verdict"],
        estimated_grade = result["estimated_grade"],
        geology_class   = result["geology_class"],
        step_scores     = result["step_scores"],
        evidence        = result["evidence"],
        source          = source,
        note            = result.get("note"),
    )


@app.get("/v1/spectral/model-info",
         summary="Trained spectral model metadata and performance metrics",
         tags=["D7 Spectral Detector"])
def spectral_model_info():
    """Return training metrics and configuration of the saved spectral model."""
    bnd = _spectral_bundle()
    return _clean({
        "version"       : bnd["version"],
        "bands"         : ["B02", "B03", "B04", "B05", "B08", "B11", "B12"],
        "steps"         : ["Band Ratios", "PCA (15 components)", "SAM", "CEM", "Geology LR"],
        "fusion"        : "HistGradientBoosting + logistic meta-learner + isotonic calibration",
        "metrics"       : bnd["metrics"],
        "endmember"     : dict(zip(["B02","B03","B04","B05","B08","B11","B12"],
                                   bnd["endmember"].tolist())),
        "cem_weights"   : dict(zip(["B02","B03","B04","B05","B08","B11","B12"],
                                   bnd["w_cem"].tolist())),
        "geology_lrs"   : bnd["lr_lith"],
    })


@app.get("/v1/spectral/predict",
         summary="Quick GET predict (pass lat/lon as query params)",
         tags=["D7 Spectral Detector"])
def spectral_predict_get(lat: float, lon: float, name: str = ""):
    """Convenience GET endpoint – same as POST but bands come from nearest training site."""
    return spectral_predict(SpectralPredictRequest(lat=lat, lon=lon, name=name))


# ------------------------------------------------------------------ D6 Machine Learning Manganese Detection
from .d6_manganese_ai.schemas import (
    DatasetSummaryResponse,
    TrainRequest,
    ModelCard,
    ModelComparisonResponse,
    SelectModelRequest,
    PrepareFeaturesResponse,
    PackagePredictRequest,
    PredictionRequest,
    PredictionResponse,
    FeatureImportanceResponse,
    LocationsHistoryResponse,
)
from .d6_manganese_ai import (
    load_ground_truth,
    get_ground_truth_summary,
    build_full_dataset,
    get_feature_columns,
    train_single_model,
    train_all_models,
    list_trained_models,
    select_model,
    get_selected_model_id,
    get_model_card,
    compare_all_models,
    get_feature_importance_breakdown,
    predict_manganese_location,
    get_prediction_result,
    predict_package,
    list_location_records,
    delete_location_record,
    export_location_records_csv,
)
from .d6_manganese_ai.predict import PREDICTIONS_DIR
from .d6_manganese_ai.train import AI_MODELS_DIR


@app.post("/v1/manganese/fetch-training-data",
          summary="Fetch and verify ground truth manganese and negative deposits",
          tags=["Manganese AI Detection"])
def fetch_training_data():
    """Fetch verified manganese deposits and background samples from GSI, NGDR, IBM, MOIL, USGS, and remote sensing literature."""
    try:
        load_ground_truth(force_refresh=True)
        return get_ground_truth_summary()
    except Exception as e:
        raise HTTPException(500, f"Error fetching training data: {e}")


@app.get("/v1/manganese/dataset-summary",
         response_model=DatasetSummaryResponse,
         summary="Get summary of compiled manganese and background training dataset",
         tags=["Manganese AI Detection"])
def dataset_summary():
    """Return counts of verified deposits, negatives, feature dimensions, and geological regions."""
    try:
        return get_ground_truth_summary()
    except Exception as e:
        raise HTTPException(500, f"Error retrieving dataset summary: {e}")


@app.post("/v1/manganese/prepare-features",
          response_model=PrepareFeaturesResponse,
          summary="Extract 5-step features (Bands, Ratios, PCA, SAM/CEM, Geological LRs)",
          tags=["Manganese AI Detection"])
def prepare_features():
    """Build or rebuild feature matrix from ground truth samples and satellite imagery."""
    try:
        df = build_full_dataset(force_rebuild=True)
        cols = get_feature_columns()
        return PrepareFeaturesResponse(
            status="success",
            total_samples=len(df),
            features_count=len(cols),
            feature_columns=cols,
            parquet_path="data/manganese_ai/dataset.parquet",
        )
    except Exception as e:
        raise HTTPException(500, f"Feature preparation error: {e}")


@app.post("/v1/manganese/train",
          response_model=ModelCard,
          summary="Train a single machine learning model architecture",
          tags=["Manganese AI Detection"])
def train_model(req: TrainRequest):
    """Train selected model (rf, xgb, logreg, svm, cnn, ensemble) using grouped spatial 70/30 split."""
    try:
        card, _ = train_single_model(
            model_id=req.model_id,
            spatial_split=req.spatial_split,
            test_size=req.test_size,
            random_state=req.random_state,
        )
        return card
    except Exception as e:
        raise HTTPException(500, f"Training error for {req.model_id}: {e}")


@app.post("/v1/manganese/train-all",
          response_model=List[ModelCard],
          summary="Train all 5 architectures + Stacking Ensemble with spatial evaluation",
          tags=["Manganese AI Detection"])
def train_all():
    """Train Random Forest, XGBoost, Logistic Regression, SVM, 1D-CNN, and Stacking Ensemble."""
    try:
        return train_all_models()
    except Exception as e:
        raise HTTPException(500, f"Error training all models: {e}")


@app.get("/v1/manganese/models",
         response_model=List[ModelCard],
         summary="List all supported models and their training status & metrics",
         tags=["Manganese AI Detection"])
def list_models():
    """List all model cards with evaluation metrics."""
    return list_trained_models()


@app.get("/v1/manganese/evaluation/{model_id}",
         response_model=ModelCard,
         summary="Get evaluation metrics and model card for a specific model",
         tags=["Manganese AI Detection"])
def model_evaluation(model_id: str):
    """Return model card containing confusion matrix, ROC-AUC, PR-AUC, and spatial transfer scores."""
    card = get_model_card(model_id)
    if card.status == "not_trained":
        raise HTTPException(404, f"Model '{model_id}' is not yet trained")
    return card


@app.post("/v1/manganese/compare-models",
          response_model=ModelComparisonResponse,
          summary="Compare all models on test set and select recommendation",
          tags=["Manganese AI Detection"])
def compare_models():
    """Return side-by-side performance metrics across all models."""
    return compare_all_models()


@app.post("/v1/manganese/select-model",
          summary="Select active model for predictions",
          tags=["Manganese AI Detection"])
def set_active_model(req: SelectModelRequest):
    """Set model to use for subsequent inference requests."""
    try:
        m_id = select_model(req.model_id)
        return {"status": "success", "selected_model_id": m_id}
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/v1/manganese/predict",
          response_model=PredictionResponse,
          summary="Predict manganese prospectivity for any coordinate or AOI",
          tags=["Manganese AI Detection"])
def predict_manganese(req: PredictionRequest):
    """Analyze a location using real multispectral Sentinel-2 imagery, band ratios, SAM/CEM, and geology."""
    try:
        return predict_manganese_location(req)
    except Exception as e:
        raise HTTPException(500, f"Prediction error: {e}")


@app.post("/v1/manganese/predict-package",
          response_model=PredictionResponse,
          summary="Analyze a downloaded satellite image package with the Manganese AI model",
          tags=["Manganese AI Detection"])
def predict_package_endpoint(req: PackagePredictRequest):
    """Extract real multispectral bands and DEM from an image package in image_packages/ and run AI detection."""
    try:
        return predict_package(package_name_or_dir=req.package_name, model_id=req.model_id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(500, f"Package prediction error: {e}")


@app.get("/v1/manganese/prediction/{prediction_id}",
         summary="Retrieve saved prediction result by ID",
         tags=["Manganese AI Detection"])
def get_prediction(prediction_id: str):
    """Retrieve full prediction JSON report."""
    try:
        return get_prediction_result(prediction_id)
    except FileNotFoundError:
        raise HTTPException(404, f"Prediction '{prediction_id}' not found")
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/v1/manganese/prediction/{prediction_id}/targets.geojson",
         summary="Download target areas GeoJSON for prediction",
         tags=["Manganese AI Detection"])
def download_prediction_targets(prediction_id: str):
    """Download GeoJSON containing prospective anomaly polygons/points."""
    p = PREDICTIONS_DIR / prediction_id / "targets.geojson"
    if not p.exists():
        raise HTTPException(404, "Targets GeoJSON not found")
    return FileResponse(p, media_type="application/geo+json", filename=f"{prediction_id}_targets.geojson")


@app.get("/v1/manganese/prediction/{prediction_id}/summary.csv",
         summary="Download summary CSV report for prediction",
         tags=["Manganese AI Detection"])
def download_prediction_csv(prediction_id: str):
    """Download CSV summary of detected targets and step scores."""
    p = PREDICTIONS_DIR / prediction_id / "summary.csv"
    if not p.exists():
        raise HTTPException(404, "Summary CSV not found")
    return FileResponse(p, media_type="text/csv", filename=f"{prediction_id}_summary.csv")


@app.get("/v1/manganese/feature-importance/{model_id}",
         response_model=FeatureImportanceResponse,
         summary="Get categorized feature importances for a model",
         tags=["Manganese AI Detection"])
def model_feature_importance(model_id: str):
    """Get top contributing features grouped into Bands, Ratios, and Geological Context."""
    try:
        return get_feature_importance_breakdown(model_id)
    except Exception as e:
        raise HTTPException(500, f"Error getting feature importance: {e}")


@app.get("/v1/manganese/locations-history",
         response_model=LocationsHistoryResponse,
         summary="List all stored location predictions and manganese details",
         tags=["Manganese AI Detection"])
def manganese_locations_history(region: str = "all", status: str = "all", q: str = ""):
    """Retrieve stored records of every clicked/tested Global and India location."""
    try:
        return _clean(list_location_records(region=region, status=status, q=q))
    except Exception as e:
        raise HTTPException(500, f"Error loading locations history: {e}")


@app.get("/v1/manganese/locations-history/export.csv",
         summary="Download stored location records table as CSV",
         tags=["Manganese AI Detection"])
def export_locations_history_csv():
    """Export all stored location predictions and diagnostic details as a CSV table."""
    try:
        p = export_location_records_csv()
        return FileResponse(p, media_type="text/csv", filename="manganese_locations_history.csv")
    except Exception as e:
        raise HTTPException(500, f"Error exporting CSV: {e}")


@app.delete("/v1/manganese/locations-history/{prediction_id}",
            summary="Delete a stored location record by prediction_id",
            tags=["Manganese AI Detection"])
def remove_location_history_record(prediction_id: str):
    """Delete one stored location record from the table."""
    deleted = delete_location_record(prediction_id)
    if not deleted:
        raise HTTPException(404, f"Location record '{prediction_id}' not found")
    return {"status": "deleted", "prediction_id": prediction_id}


