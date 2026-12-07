"""Find manganese from the user's OWN satellite images of a place (upload flow).

Flow (driven by the dashboard "Upload images" page):
  1. The user gives a location (lat/lon + size).          -> new_session()
  2. The platform tells them exactly which images it needs, how many, where to download them
     and the bounding box to download.                     -> REQUIREMENTS / session_status()
  3. The user uploads files (single bands, a whole Sentinel-2 .SAFE zip, Sentinel-1 VV/VH GeoTIFFs,
     a DEM). Each file is identified (which band?), checked (georeferenced? covers the place?
     right units? right season?) and reprojected onto the 20 m analysis grid.   -> add_file()
  4. When every required layer is present, the layers are converted to the units the model was
     trained on, multiple scenes are median-composited, and the SAME analysis as the automatic
     area scan runs (24 features -> 30 Bharweli models -> hotspots + SHAP drivers). -> analyse()

Why these images (and why ordinary photos cannot work)
  The prospectivity model was trained on Sentinel-2 surface reflectance (7 bands), Sentinel-1 radar
  backscatter (VV, VH) and a terrain model. Its 24 features are physical quantities (reflectance
  ratios, dB, slope), so the inputs must be calibrated, georeferenced rasters. A phone/drone RGB
  photo or a screenshot has no SWIR bands, no radar and no coordinates, so it cannot be scored.

What it cannot do: say how much manganese is present (tonnage needs drillholes - see d3_resources).
"""
from __future__ import annotations

import json
import re
import shutil
import time
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..shared.config import AREAS, RESOLUTION_M, WGS84, check_point, grid_around, in_india
from ..shared.rasterio_io import read_layer, write_layer

S2_BANDS = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]
SCL_BAD = [0, 1, 3, 8, 9, 10, 11]          # same cloud/shadow/snow classes as D1 acquire
RASTER_EXT = (".tif", ".tiff", ".jp2", ".img", ".vrt")
MAX_HALF_KM = 8.0

# ------------------------------------------------------------------ what the platform asks for
SLOTS: dict[str, dict] = {
    **{f"s2_{b}": {"group": "sentinel2", "required": True, "label": lbl}
       for b, lbl in zip(S2_BANDS, ["Blue - B02 (10 m)", "Green - B03 (10 m)", "Red - B04 (10 m)",
                                    "Red-edge 1 - B05 (20 m)", "Near-infrared - B08 (10 m)",
                                    "Short-wave infrared 1 - B11 (20 m)", "Short-wave infrared 2 - B12 (20 m)"])},
    "s2_SCL": {"group": "sentinel2", "required": False,
               "label": "Scene classification - SCL (optional cloud mask, comes inside L2A products)"},
    "s1_VV": {"group": "sentinel1", "required": True, "label": "VV polarisation backscatter"},
    "s1_VH": {"group": "sentinel1", "required": True, "label": "VH polarisation backscatter"},
    "dem": {"group": "dem", "required": True, "label": "Elevation model (Copernicus DEM GLO-30, SRTM or ALOS)"},
}

REQUIREMENTS = {
    "summary": ("3 products are needed: one Sentinel-2 L2A optical scene (7 bands), one Sentinel-1 radar "
                "image (VV + VH) and one elevation model - 10 raster layers in total. They must cover the "
                "whole download box shown for your location."),
    "groups": [
        {"group": "sentinel2", "title": "Sentinel-2 L2A optical (surface reflectance)",
         "why": "Iron/manganese-oxide, clay-alteration and dark-oxide indices come from the visible, red-edge, "
                "NIR and SWIR bands. SWIR (B11, B12) is essential - an RGB photo cannot replace it.",
         "how_many": "Minimum 1 cloud-free scene. Recommended 2-5 scenes from the local dry season (in India: "
                     "October-December, post-monsoon, like the training data); they are median-composited so "
                     "clouds drop out.",
         "accepted": "The whole downloaded product (.SAFE .zip) - bands are found automatically - or one "
                     "GeoTIFF/JP2 per band with the band name in the file name (e.g. ..._B04_....tif).",
         "where": [{"name": "Copernicus Browser (free account)", "url": "https://browser.dataspace.copernicus.eu"},
                   {"name": "USGS EarthExplorer", "url": "https://earthexplorer.usgs.gov"}],
         "tips": ["Choose processing level L2A (surface reflectance), not L1C.",
                  "Cloud cover below 20 % over your box.", "Download raw band values, not a visualised PNG/JPG."]},
        {"group": "sentinel1", "title": "Sentinel-1 radar (C-band backscatter)",
         "why": "Radar measures surface roughness and texture through haze and thin vegetation; four of the "
                "24 model features come from it.",
         "how_many": "Minimum 1 image with both VV and VH. Recommended 2-5 dates from the same dry season, same "
                     "orbit direction (median-composited).",
         "accepted": "Terrain-corrected GeoTIFFs (gamma0 or sigma0, linear power or dB) with VV / VH in the file "
                     "name, or a zip of them. Raw GRD .SAFE products are NOT accepted (they are in radar "
                     "geometry and uncalibrated) - process them to RTC first.",
         "where": [{"name": "ASF Vertex - On-demand RTC (free)", "url": "https://search.asf.alaska.edu"},
                   {"name": "Copernicus Browser - Sentinel-1 GRD, orthorectified gamma0 export",
                    "url": "https://browser.dataspace.copernicus.eu"}],
         "tips": ["Prefer radiometrically terrain-corrected (RTC) gamma0 - that is what the model was trained on.",
                  "IW mode, dual polarisation VV+VH."]},
        {"group": "dem", "title": "Digital elevation model",
         "why": "Slope, topographic position, roughness and the ENE lineament-density structural proxy are "
                "derived from terrain.",
         "how_many": "1 file covering the box.",
         "accepted": "GeoTIFF in metres. Put DEM, SRTM, GLO30, ALOS or ELEV in the file name, or pick the slot.",
         "where": [{"name": "OpenTopography - Copernicus GLO-30 / SRTM", "url": "https://portal.opentopography.org"},
                   {"name": "Copernicus Browser - COP-DEM", "url": "https://browser.dataspace.copernicus.eu"}],
         "tips": ["30 m resolution is enough; it is resampled to the 20 m grid."]},
    ],
    "not_usable": ("Ordinary photos (phone, camera, drone RGB, Google Earth screenshots, JPG/PNG previews) "
                   "cannot be used: they have no short-wave-infrared or radar bands, are not calibrated "
                   "and carry no map coordinates. The model measures physical reflectance, not colours."),
    "how_much_note": ("Satellite images show WHERE the ground resembles known manganese workings. They cannot "
                      "measure how much manganese is underground - that needs drillhole assays (Resources page)."),
}


class UploadError(ValueError):
    """A user-facing problem with an uploaded file (shown in the dashboard)."""


# ------------------------------------------------------------------ session bookkeeping
def _sid(lat, lon, half_km):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return (f"AREA_UP_{lat:.4f}N_{lon:.4f}E_{half_km:g}km_{stamp}").replace(".", "p").replace("-", "m")


def _base(sid: str) -> Path:
    if not re.fullmatch(r"AREA_UP_[A-Za-z0-9_]+", sid):
        raise UploadError("bad upload session id")
    return AREAS / sid


def load_session(sid: str) -> dict:
    p = _base(sid) / "session.json"
    if not p.exists():
        raise FileNotFoundError(sid)
    return json.loads(p.read_text())


def _save(s: dict):
    (_base(s["session_id"]) / "session.json").write_text(json.dumps(s, indent=2))


def _grid(s):
    return grid_around(s["centre"]["lon"], s["centre"]["lat"], s["half_size_km"] * 1000, RESOLUTION_M)


def new_session(lat: float, lon: float, half_km: float = 3.0, name: str | None = None) -> dict:
    try:
        check_point(lat, lon)
    except ValueError as e:
        raise UploadError(str(e))
    half_km = float(min(max(half_km, 1.0), MAX_HALF_KM))
    sid = _sid(lat, lon, half_km)
    base = _base(sid)
    for d in ("upload", "stage", "raw"):
        (base / d).mkdir(parents=True, exist_ok=True)
    g = grid_around(lon, lat, half_km * 1000, RESOLUTION_M)
    s = {"session_id": sid, "name": name or f"{lat:.4f}N, {lon:.4f}E", "centre": {"lat": lat, "lon": lon},
         "half_size_km": half_km, "created_at": datetime.now(timezone.utc).isoformat(),
         "grid": {"crs": g.crs, "width": g.width, "height": g.height, "resolution_m": g.res,
                  "wgs84_bounds": [round(v, 6) for v in g.bounds_wgs84()]},
         "entries": [], "status": "collecting"}
    _save(s)
    return session_status(s)


def session_status(s: dict) -> dict:
    """The checklist the dashboard renders: per slot, what has been received and what is missing."""
    slots = []
    for slot, spec in SLOTS.items():
        es = [e for e in s["entries"] if e["slot"] == slot]
        slots.append({"slot": slot, **spec, "received": len(es),
                      "scenes": sorted({e["scene"] for e in es}),
                      "coverage": round(max([e["coverage"] for e in es], default=0.0), 3),
                      "files": [{"file": e["file"], "member": e.get("member"), "date": e.get("date"),
                                 "coverage": e["coverage"], "warnings": e["warnings"]} for e in es]})
    missing = [x["slot"] for x in slots if x["required"] and not x["received"]]
    n_req = sum(1 for x in slots if x["required"])
    return {k: v for k, v in s.items() if k != "entries"} | {
        "slots": slots, "missing": missing, "n_required": n_req, "n_received": n_req - len(missing),
        "ready": not missing, "requirements": REQUIREMENTS}


# ------------------------------------------------------------------ identifying a file
def _tok(core):
    return re.compile(r"(?:^|[_\-.\s(\[])" + core + r"(?=[_\-.\s)\]]|$)", re.I)


_PATTERNS = [(f"s2_{b}", _tok(f"B0?{int(b[1:])}" if b[1] == "0" else b)) for b in S2_BANDS] + [
    ("s2_SCL", _tok("SCL")), ("s1_VV", _tok("VV")), ("s1_VH", _tok("VH")),
    ("dem", re.compile(r"DEM|DSM|ELEV|SRTM|GLO.?30|COP.?30|ALOS|GDEM|HEIGHT", re.I))]


def detect_slot(name: str) -> str | None:
    """Which layer is this file? Uses the band name in the file name (S2 product names, GEE, CB exports)."""
    base = re.split(r"[\\/]", name)[-1]
    stem = base.rsplit(".", 1)[0]
    hits = [slot for slot, rx in _PATTERNS if rx.search(stem)]
    return hits[0] if len(hits) == 1 else None    # none, or ambiguous (e.g. a VH/VV ratio product)


def _date_of(name: str) -> str | None:
    m = re.search(r"(20\d{2})-?(0[1-9]|1[0-2])-?([0-2]\d|3[01])", name)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


def _s2_baseline(name: str) -> int | None:
    m = re.search(r"_N(\d{4})_", name)
    return int(m.group(1)) if m else None


# ------------------------------------------------------------------ reading a raster onto the grid
def _warp(path: str, band: int, grid, categorical=False) -> tuple[np.ndarray, dict]:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds
    try:
        src = rasterio.open(path)
    except Exception as e:
        raise UploadError(f"not a readable raster ({e.__class__.__name__}). Upload GeoTIFF or JP2 files.")
    with src:
        if src.crs is None:
            raise UploadError("the file has no map coordinates (no CRS). Photos, screenshots and PNG/JPG previews "
                              "cannot be placed on the map - download the GeoTIFF/JP2 product instead.")
        w, s_, e, n = transform_bounds(src.crs, WGS84, *src.bounds)
        gw, gs, ge, gn = grid.bounds_wgs84()
        if e < gw or w > ge or n < gs or s_ > gn:
            raise UploadError(f"the image covers lon {w:.3f}-{e:.3f}, lat {s_:.3f}-{n:.3f}, which does not "
                              f"overlap your area (lon {gw:.3f}-{ge:.3f}, lat {gs:.3f}-{gn:.3f}).")
        dt = np.dtype(src.dtypes[band - 1])
        nod = src.nodata if src.nodata is not None else (0 if np.issubdtype(dt, np.integer) else None)
        res = abs(src.res[0]) * (111_000 if src.crs.is_geographic else 1)
        with WarpedVRT(src, crs=grid.crs, transform=grid.transform, width=grid.width, height=grid.height,
                       resampling=Resampling.nearest if categorical else Resampling.bilinear,
                       src_nodata=nod, nodata=np.nan, dtype="float32") as vrt:
            arr = vrt.read(band)
        info = {"crs": str(src.crs), "native_res_m": round(float(res), 1), "dtype": str(dt),
                "band_description": src.descriptions[band - 1] if src.descriptions else None}
    return arr, info


def _check_values(slot, arr, info, name, india=True) -> list[str]:
    """Unit / plausibility checks. Raises for impossible data, returns warnings for doubtful data."""
    w = []
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        raise UploadError("no valid pixels inside your area (all nodata).")
    med = float(np.median(v))
    if slot.startswith("s2_B"):
        if 1.5 < med < 20:
            raise UploadError(f"values look like a visualised image (median {med:.1f}), not reflectance. "
                              "Download the raw band data (16-bit DN or 0-1 reflectance).")
        if med > 20 and str(info["dtype"]) == "uint8":
            raise UploadError("8-bit image - this is a visual preview (PNG/JPG style), not calibrated band data.")
        if "L1C" in name.upper():
            w.append("Level-1C (top-of-atmosphere) data; the model expects Level-2A surface reflectance. "
                     "Scores may be biased.")
        if info["native_res_m"] > 65:
            w.append(f"coarse resolution ({info['native_res_m']} m) - the model uses 20 m.")
    elif slot.startswith("s1_"):
        if med > 50:
            raise UploadError(f"values look like uncalibrated digital numbers (median {med:.0f}). Upload "
                              "calibrated backscatter (gamma0/sigma0, linear power or dB).")
        if med < -40 or med > 5:
            w.append(f"unusual backscatter values (median {med:.2f}); check the units.")
    elif slot == "dem":
        if not (-100 < med < 9000):
            raise UploadError(f"elevation median {med:.0f} m is not plausible - is this a DEM in metres?")
    elif slot == "s2_SCL":
        if not np.all(np.isin(np.unique(v.astype(int)), np.arange(0, 12))):
            raise UploadError("SCL must contain class codes 0-11.")
    d = _date_of(name)
    if d and slot != "dem" and india and int(d[5:7]) in (6, 7, 8, 9):
        w.append(f"acquired {d} (monsoon): clouds and green vegetation hide the ground; the model was "
                 "trained on October-December data.")
    return w


def _ingest(s, path_for_gdal: str, display: str, member: str | None, slot: str, scene: str,
            band: int = 1, baseline: int | None = None) -> dict:
    grid = _grid(s)
    arr, info = _warp(path_for_gdal, band, grid, categorical=slot == "s2_SCL")
    cov = float(np.isfinite(arr).mean())
    if cov < 0.02:
        raise UploadError("the image barely touches your area (<2 % of pixels).")
    warn = _check_values(slot, arr, info, f"{display} {member or ''}", in_india(s["centre"]["lat"], s["centre"]["lon"]))
    if cov < 0.9:
        warn.append(f"covers only {cov:.0%} of your area - upload another scene or use auto-fill for the rest.")
    k = len(s["entries"])
    stage = f"{slot}__{k:03d}"
    write_layer(stage, arr, units="as uploaded", description=f"{display}:{member or ''} band {band}",
                out_dir=_base(s["session_id"]) / "stage", grid=grid)
    e = {"slot": slot, "file": display, "member": member, "band": band, "scene": scene,
         "date": _date_of(f"{display} {member or ''}"), "coverage": round(cov, 3), "stage": stage,
         "s2_baseline": baseline, "value_median": float(np.nanmedian(arr)), **info, "warnings": warn}
    s["entries"].append(e)
    return e


def add_file(sid: str, path: Path, original_name: str, slot_hint: str | None = None) -> list[dict]:
    """Identify, check and stage one uploaded file (or every usable raster inside a zip).

    Returns one result per layer found: {"ok": True, "slot", ...} or {"ok": False, "error"}."""
    s = load_session(sid)
    if s["status"] == "running":
        raise UploadError("analysis is running - wait for it to finish")
    if slot_hint and slot_hint not in SLOTS and slot_hint != "s2_stack":
        raise UploadError(f"unknown slot {slot_hint}")
    results = []

    def attempt(gdal_path, member, slot, scene, band=1, baseline=None):
        label = f"{original_name}" + (f" > {member}" if member else "") + (f" [band {band}]" if band > 1 else "")
        if not slot:
            results.append({"ok": False, "file": label, "error": "could not tell which band/layer this is from its "
                            "name - choose the slot for it in the checklist."})
            return
        try:
            e = _ingest(s, gdal_path, original_name, member, slot, scene, band, baseline)
            results.append({"ok": True, "file": label, "slot": slot, "coverage": e["coverage"],
                            "warnings": e["warnings"]})
        except UploadError as ex:
            results.append({"ok": False, "file": label, "slot": slot, "error": str(ex)})

    low = original_name.lower()
    if low.endswith(".zip"):
        try:
            names = zipfile.ZipFile(path).namelist()
        except zipfile.BadZipFile:
            raise UploadError("corrupt zip file")
        if any(re.search(r"measurement/.*\.tiff?$", n, re.I) for n in names):
            raise UploadError("this is a raw Sentinel-1 GRD .SAFE product (radar geometry, uncalibrated). Process it "
                              "to terrain-corrected backscatter first (ASF Vertex On-demand RTC, or the Copernicus "
                              "Browser orthorectified gamma0 export) and upload those GeoTIFFs.")
        rasters = [n for n in names if n.lower().endswith(RASTER_EXT) and "/QI_DATA/" not in n.upper()
                   and not re.search(r"PVI|TCI|preview|quicklook", n, re.I)]
        if any("IMG_DATA" in n for n in rasters):
            rasters = [n for n in rasters if "IMG_DATA" in n]
        rank = lambda n: (0 if "R20m" in n else 1 if "R10m" in n else 2 if "R60m" in n else 1)  # noqa: E731
        best: dict[str, str] = {}
        for n in rasters:
            slot = slot_hint if slot_hint and len(rasters) == 1 else detect_slot(n)
            if slot and (slot not in best or rank(n) < rank(best[slot])):
                best[slot] = n
        if not best:
            raise UploadError("no recognisable band files inside the zip (expected names containing B02..B12, "
                              "SCL, VV, VH or DEM).")
        scene = Path(original_name).stem
        baseline = _s2_baseline(original_name) or next((_s2_baseline(n) for n in names if _s2_baseline(n)), None)
        for slot, member in sorted(best.items()):
            attempt(f"/vsizip/{path.resolve().as_posix()}/{member}", member, slot, scene, 1, baseline)
    else:
        if not low.endswith(RASTER_EXT):
            if low.endswith((".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp", ".gif")):
                raise UploadError("this is a photo/picture format. Photos have no infrared or radar bands and no "
                                  "map coordinates, so the model cannot use them. Download the GeoTIFF/JP2 product.")
            raise UploadError("unsupported file type - upload .tif/.tiff/.jp2 rasters or a .zip product")
        import rasterio
        try:
            with rasterio.open(path) as src:
                count, descs = src.count, list(src.descriptions or [])
        except Exception:
            raise UploadError("not a readable raster file")
        scene = _date_of(original_name) or "scene"
        baseline = _s2_baseline(original_name)
        if count == 1:
            attempt(str(path), None, slot_hint or detect_slot(original_name), scene, 1, baseline)
        else:
            by_desc = {i + 1: detect_slot(d or "") for i, d in enumerate(descs)}
            if any(by_desc.values()):
                for b, slot in by_desc.items():
                    if slot:
                        attempt(str(path), None, slot, scene, b, baseline)
            elif slot_hint == "s2_stack" and count == len(S2_BANDS):
                for b, band in enumerate(S2_BANDS, 1):
                    attempt(str(path), None, f"s2_{band}", scene, b, baseline)
            else:
                raise UploadError(f"multi-band file with {count} unnamed bands. Name the bands (B02, B03 ...) "
                                  "in the GeoTIFF band descriptions, upload one file per band, or use the "
                                  "'7-band stack' slot with bands in order B02,B03,B04,B05,B08,B11,B12.")
    if any(r["ok"] for r in results):
        s["status"] = "collecting"        # new inputs -> previous result is out of date until re-run
    _save(s)
    return results


def clear_slot(sid: str, slot: str) -> dict:
    s = load_session(sid)
    if slot not in SLOTS:
        raise UploadError("unknown slot")
    stage = _base(sid) / "stage"
    for e in [e for e in s["entries"] if e["slot"] == slot]:
        (stage / f"{e['stage']}.tif").unlink(missing_ok=True)
    s["entries"] = [e for e in s["entries"] if e["slot"] != slot]
    s["status"] = "collecting"
    _save(s)
    return session_status(s)


# ------------------------------------------------------------------ building the model inputs
def _nanmedian(stack):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.stack(stack), axis=0).astype("float32")


def _build_raw(s, boa_offset: str, auto_fill: bool, progress) -> tuple[list, dict]:
    base = _base(s["session_id"])
    grid, stage, raw = _grid(s), base / "stage", base / "raw"
    raw.mkdir(exist_ok=True)
    for p in raw.glob("raw_*.tif"):
        p.unlink()
    by = {slot: [e for e in s["entries"] if e["slot"] == slot] for slot in SLOTS}
    qc: dict[str, dict] = {}
    sources = []

    # --- Sentinel-2: SCL mask per scene, DN -> reflectance, median across scenes
    scl = {e["scene"]: read_layer(e["stage"], stage) for e in by["s2_SCL"]}
    offsets = {}
    for e in by["s2_B02"]:
        if boa_offset in ("yes", "no"):
            offsets[e["scene"]] = boa_offset == "yes"
        elif e["s2_baseline"] is not None:
            offsets[e["scene"]] = e["s2_baseline"] >= 400        # processing baseline 04.00+ adds +1000 DN
        else:   # dark blue pixels are < 0.03 reflectance; with the offset they sit above ~1000 DN
            a = read_layer(e["stage"], stage)
            offsets[e["scene"]] = bool(np.nanpercentile(a, 1) >= 900) if np.nanmedian(a) > 2 else False
    for b in S2_BANDS:
        es = by[f"s2_{b}"]
        if not es:
            continue
        stack = []
        for e in es:
            a = read_layer(e["stage"], stage)
            if e["scene"] in scl:
                a[np.isin(np.nan_to_num(scl[e["scene"]], nan=0).astype(int), SCL_BAD)] = np.nan
            if np.nanmedian(a) > 2:                                # 16-bit DN, scale 1/10000
                a = np.where(a > 0, a, np.nan)
                a = (a - (1000.0 if offsets.get(e["scene"], False) else 0.0)) / 10000.0
            stack.append(np.clip(a, 0, 1.5))
        arr = _nanmedian(stack)
        write_layer(f"raw_s2_{b}", arr, units="surface_reflectance", out_dir=raw, grid=grid,
                    description=f"user-uploaded Sentinel-2 {b}, median of {len(es)} scene(s)")
        qc[b] = {"source": "uploaded", "n_scenes": len(es), "coverage": round(float(np.isfinite(arr).mean()), 3),
                 "median": round(float(np.nanmedian(arr)), 4)}
    if by["s2_B02"]:
        sources.append({"source_id": "USER_S2", "provider": "user upload", "collection": "Sentinel-2 (uploaded)",
                        "window": ", ".join(sorted({e["date"] or "?" for e in by["s2_B02"]})),
                        "item_ids": sorted({e["scene"] for e in by["s2_B02"]}),
                        "boa_offset_applied_per_scene": offsets, "cloud_mask": "SCL" if scl else "none uploaded"})

    # --- Sentinel-1: to linear power, median, back to dB
    for pol in ("VV", "VH"):
        es = by[f"s1_{pol}"]
        if not es:
            continue
        stack, units = [], []
        for e in es:
            a = read_layer(e["stage"], stage)
            is_db = np.nanmedian(a) < 0
            units.append("dB" if is_db else "linear")
            lin = 10 ** (a / 10) if is_db else a
            stack.append(np.where(lin > 0, lin, np.nan))
        arr = (10 * np.log10(_nanmedian(stack))).astype("float32")
        write_layer(f"raw_s1_{pol.lower()}_db", arr, units="dB", out_dir=raw, grid=grid,
                    description=f"user-uploaded Sentinel-1 {pol}, median of {len(es)} image(s)")
        qc[pol] = {"source": "uploaded", "n_scenes": len(es), "input_units": sorted(set(units)),
                   "coverage": round(float(np.isfinite(arr).mean()), 3), "median_db": round(float(np.nanmedian(arr)), 2)}
    if by["s1_VV"]:
        sources.append({"source_id": "USER_S1", "provider": "user upload", "collection": "Sentinel-1 (uploaded)",
                        "window": ", ".join(sorted({e["date"] or "?" for e in by["s1_VV"]})),
                        "item_ids": sorted({e["file"] for e in by["s1_VV"]})})

    # --- DEM
    if by["dem"]:
        arr = _nanmedian([read_layer(e["stage"], stage) for e in by["dem"]])
        write_layer("raw_dem_elevation_m", arr, units="m", out_dir=raw, grid=grid, description="user-uploaded DEM")
        qc["DEM"] = {"source": "uploaded", "n_scenes": len(by["dem"]), "coverage": round(float(np.isfinite(arr).mean()), 3)}
        sources.append({"source_id": "USER_DEM", "provider": "user upload", "collection": "DEM (uploaded)",
                        "item_ids": [e["file"] for e in by["dem"]]})

    # --- anything still missing: fetch from the public archive (only if the user allowed it)
    missing = [sl for sl, sp in SLOTS.items() if sp["required"] and not by[sl]]
    if missing and not auto_fill:
        raise UploadError("missing required layers: " + ", ".join(missing))
    if missing:
        from ..d1_data import acquire
        tmp = base / "autofill"
        tmp.mkdir(exist_ok=True)
        jobs = [("Sentinel-2", acquire.acquire_sentinel2, [s_ for s_ in missing if s_.startswith("s2_")]),
                ("Sentinel-1", acquire.acquire_sentinel1, [s_ for s_ in missing if s_.startswith("s1_")]),
                ("Copernicus DEM", acquire.acquire_dem, [s_ for s_ in missing if s_ == "dem"])]
        for label, fn, sl in jobs:
            if not sl:
                continue
            progress(f"auto-filling {', '.join(sl)} from the public {label} archive")
            src = fn(grid=grid, out_dir=tmp)
            sources.append(src | {"filled_slots": sl})
            for slot in sl:
                fname = ("raw_dem_elevation_m" if slot == "dem" else
                         f"raw_s1_{slot[3:].lower()}_db" if slot.startswith("s1_") else f"raw_{slot}")
                shutil.copy(tmp / f"{fname}.tif", raw / f"{fname}.tif")
                qc[slot.split("_")[-1].upper() if slot != "dem" else "DEM"] = {"source": "auto-filled (public archive)"}
    return sources, qc


def analyse(sid: str, auto_fill: bool = False, boa_offset: str = "auto", progress=print) -> dict:
    """Build the model inputs from the uploads and run the standard transfer analysis."""
    from .area_scan import analyse_raw
    s = load_session(sid)
    t0 = time.time()
    s["status"] = "running"
    _save(s)
    try:
        progress(f"combining {len(s['entries'])} uploaded layer(s) onto the 20 m grid")
        sources, qc = _build_raw(s, boa_offset, auto_fill, progress)
        warns = sorted({f"{e['slot']}: {w}" for e in s["entries"] for w in e["warnings"]})
        mixed = {v.get("source") for v in qc.values()}
        if len(mixed) > 1:
            warns.append("some layers were uploaded and some auto-filled from a different date - "
                         "features that mix them (e.g. indices) are less reliable.")
        grid = _grid(s)
        summary = analyse_raw(sid, _base(sid), grid, s["centre"]["lat"], s["centre"]["lon"], s["half_size_km"],
                              s["name"], sources, progress, t0,
                              extra={"input_mode": "user_upload",
                                     "upload_qc": {"layers": qc, "warnings": warns,
                                                   "n_files": len({e["file"] for e in s["entries"]}),
                                                   "n_layers": len(s["entries"])}})
        s["status"] = "done"
        return summary
    except Exception:
        s["status"] = "collecting"
        raise
    finally:
        _save(s)
