"""Image packages: fetch every image the manganese analysis needs for ANY place in India, store it in a
project folder under the user's name, and zip it - ready for "Find Mn from your images".

  image_packages/<name>/
      Sentinel-2_L2A_<tile>_<date>_B02.tif ... B12.tif, _SCL.tif   clearest scene, original values, clipped
      Sentinel-1_RTC_<date>_<orbit>_VV.tif, _VH.tif                  radar (gamma0, linear power), clipped
      Copernicus_DEM_GLO30_elevation.tif                             elevation (tiles merged if needed)
      manifest.json                                                  what, where from, which scenes
      <name>.zip                                                     all of the above, for upload / hand-over

Sources (free, no account): Element84 Earth Search on AWS Open Data (Sentinel-2 L2A, Copernicus DEM) and
Microsoft Planetary Computer (Sentinel-1 RTC). Files are cut to the box with their ORIGINAL pixel values -
nothing is resampled or invented. The file names follow the band-naming rules of image_upload.detect_slot,
so the zip is recognised automatically.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")

from ..shared.config import ROOT, in_india

PACKAGES = ROOT / "image_packages"
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
PLANETARY = "https://planetarycomputer.microsoft.com/api/stac/v1"
# India's clearest season (post-monsoon + winter); widened automatically if no clear scene is found
S2_WINDOWS = ["2025-10-01/2026-03-31", "2025-01-01/2025-12-31"]
S1_WINDOW = "2025-10-01/2026-03-31"
S2_ASSETS = [("blue", "B02"), ("green", "B03"), ("red", "B04"), ("rededge1", "B05"), ("nir", "B08"),
             ("swir16", "B11"), ("swir22", "B12"), ("scl", "SCL")]
MAX_HALF_KM = 8.0


class PackageError(ValueError):
    pass


def safe_name(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9_\- ]", "", (name or "").strip()).strip().replace(" ", "_")[:60]
    if not n:
        raise PackageError("give the package a name (letters, numbers, spaces, - or _)")
    return n


def _in_india(lat: float, lon: float) -> bool:
    try:
        from ..locations import admin_at
        return admin_at(round(lat, 4), round(lon, 4)).get("country") == "India"
    except Exception:
        return in_india(lat, lon)


def _bbox(lat, lon, half_km):
    import math
    dlat = half_km / 111.0
    dlon = half_km / (111.32 * max(math.cos(math.radians(lat)), 0.2))
    return [lon - dlon, lat - dlat, lon + dlon, lat + dlat]


GDAL_NET = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=5, GDAL_HTTP_RETRY_DELAY=2,
                GDAL_HTTP_TIMEOUT=60, GDAL_HTTP_CONNECTTIMEOUT=20)


def _fresh(href: str, attempt: int) -> str:
    """GDAL remembers a failed URL as 'does not exist' for the life of the process, so a retry of the SAME
    address fails instantly. A harmless extra query parameter makes every retry a genuinely new request
    (S3 and Azure ignore it; Planetary Computer URLs already carry a query string)."""
    if attempt == 0:
        return href
    return href + ("&" if "?" in href else "?") + f"retry={attempt}"


def _clip(href: str, bbox, out: Path, attempts: int = 5) -> dict:
    """Cut one Cloud-Optimized GeoTIFF to the box, keeping original values (retries transient TLS errors)."""
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    last = None
    for a in range(attempts):
        try:
            with rasterio.Env(**GDAL_NET), rasterio.open(_fresh(href, a)) as src:
                b = transform_bounds("EPSG:4326", src.crs, *bbox)
                win = from_bounds(*b, src.transform).round_offsets().round_lengths()
                arr = src.read(1, window=win, boundless=True, fill_value=src.nodata or 0)
                prof = src.profile.copy()
                prof.update(driver="GTiff", width=arr.shape[1], height=arr.shape[0],
                            transform=src.window_transform(win), compress="deflate", tiled=False)
                for k in ("blockxsize", "blockysize", "interleave"):
                    prof.pop(k, None)
            with rasterio.open(out, "w", **prof) as dst:
                dst.write(arr, 1)
            return {"file": out.name, "source": href.split("?")[0], "shape": list(arr.shape), "dtype": str(arr.dtype)}
        except Exception as e:                       # e.g. intermittent CERT_TRUST_IS_UNTRUSTED_ROOT on this PC
            last = e
            time.sleep(2 * (a + 1))
    raise RuntimeError(f"could not read {Path(href.split('?')[0]).name}: {last}")


def _dem(items, bbox, out: Path, attempts: int = 4) -> dict:
    """Copernicus DEM: clip each 1-degree tile and merge (an area can cross a tile edge)."""
    import rasterio
    from rasterio.merge import merge
    last = None
    for a in range(attempts):
        try:
            with rasterio.Env(**GDAL_NET):
                srcs = [rasterio.open(_fresh(i.assets["data"].href, a)) for i in items]
                try:
                    arr, tr = merge(srcs, bounds=tuple(bbox))
                    prof = srcs[0].profile.copy()
                finally:
                    for s in srcs:
                        s.close()
            prof.update(driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=1, transform=tr,
                        compress="deflate", tiled=False)
            for k in ("blockxsize", "blockysize", "interleave"):
                prof.pop(k, None)
            with rasterio.open(out, "w", **prof) as dst:
                dst.write(arr[0], 1)
            return {"file": out.name, "source": [i.id for i in items], "shape": list(arr.shape[1:])}
        except Exception as e:
            last = e
            time.sleep(2 * (a + 1))
    raise RuntimeError(f"could not read the Copernicus DEM: {last}")


def create(name: str, lat: float, lon: float, half_km: float = 3.0, progress=print) -> dict:
    """Fetch, store and zip all images for a place in India. Returns the manifest."""
    import planetary_computer as pc
    from pystac_client import Client
    n = safe_name(name)
    if not (6 < lat < 37.5 and 68 < lon < 98) or not _in_india(lat, lon):
        raise PackageError("this feature is for places inside India - pick a point on the India map")
    half_km = float(min(max(half_km, 1.0), MAX_HALF_KM))
    folder = PACKAGES / n
    if (folder / "manifest.json").exists():
        raise PackageError(f"a package called '{n}' already exists - choose another name")
    tmp = PACKAGES / f".{n}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    t0 = time.time()
    bbox = _bbox(lat, lon, half_km + 0.5)    # 0.5 km margin so the analysis grid is fully covered
    files = []
    try:
        es = Client.open(EARTH_SEARCH)
        # --- Sentinel-2: the clearest scene that covers the box (next-clearest if one cannot be read)
        cands = []
        for win in S2_WINDOWS:
            progress(f"1/4 Searching Sentinel-2 scenes ({win}) on Element84 Earth Search (AWS)")
            its = list(es.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=win,
                                 query={"eo:cloud_cover": {"lt": 15}}).items())
            from shapely.geometry import box, shape
            want = box(*bbox)
            its = [i for i in its if shape(i.geometry).contains(want)]          # whole box in one scene
            if its:
                cands = sorted(its, key=lambda i: (i.properties["eo:cloud_cover"], -i.datetime.timestamp()))[:3]
                break
        if not cands:
            raise PackageError("no clear Sentinel-2 scene covers this whole box - try a smaller size")
        item, s2_err = None, None
        for k, cand in enumerate(cands):
            d = cand.datetime.strftime("%Y%m%d")
            tile = str(cand.properties.get("grid:code", "")).replace("MGRS-", "T")
            progress(f"2/4 Downloading Sentinel-2 {cand.id} ({cand.properties['eo:cloud_cover']:.1f}% cloud): "
                     "7 bands + cloud mask" + (f" (trying scene {k + 1} of {len(cands)})" if k else ""))
            got = []
            try:
                for key, band in S2_ASSETS:
                    got.append(_clip(cand.assets[key].href, bbox, tmp / f"Sentinel-2_L2A_{tile}_{d}_{band}.tif")
                               | {"band": band})
                item = cand
                files += got
                break
            except RuntimeError as e:          # this scene could not be read after all retries: next one
                s2_err = e
                for f in tmp.glob("Sentinel-2_*"):
                    f.unlink()
                progress(f"   could not read this scene ({str(e)[:90]}); trying the next-clearest scene")
        if item is None:
            raise PackageError(f"Sentinel-2 could not be downloaded right now (network/certificate errors on this "
                               f"PC: {str(s2_err)[:160]}). Please try again in a minute.")
        s2 = {"item": item.id, "datetime": str(item.datetime), "cloud_cover_pct": item.properties["eo:cloud_cover"],
              "boa_offset_applied_by_provider": item.properties.get("earthsearch:boa_offset_applied")}
        # --- Sentinel-1 RTC radar (VV + VH)
        progress("3/4 Downloading Sentinel-1 radar (VV + VH) from Microsoft Planetary Computer")
        mpc = Client.open(PLANETARY, modifier=pc.sign_inplace)
        s1s = [i for i in mpc.search(collections=["sentinel-1-rtc"], bbox=bbox, datetime=S1_WINDOW).items()
               if "vv" in i.assets and "vh" in i.assets]
        if not s1s:
            raise PackageError("no dual-polarisation Sentinel-1 scene for this place")
        s1s = sorted(s1s, key=lambda i: i.datetime)
        mid = len(s1s) // 2
        order = [s1s[mid]] + [s for s in s1s[mid + 1:mid + 3] + s1s[max(mid - 2, 0):mid]]   # middle first, then neighbours
        s1, s1_err = None, None
        for cand in order[:3]:
            d1 = cand.datetime.strftime("%Y%m%d")
            orbit = cand.properties.get("sat:orbit_state", "")
            try:
                got = [_clip(cand.assets[pol].href, bbox, tmp / f"Sentinel-1_RTC_{d1}_{orbit}_{pol.upper()}.tif")
                       | {"band": pol.upper()} for pol in ("vv", "vh")]
                s1 = cand
                files += got
                break
            except RuntimeError as e:
                s1_err = e
                for f in tmp.glob("Sentinel-1_*"):
                    f.unlink()
                progress(f"   could not read this radar scene ({str(e)[:90]}); trying another date")
        if s1 is None:
            raise PackageError(f"Sentinel-1 could not be downloaded right now (network/certificate errors on this "
                               f"PC: {str(s1_err)[:160]}). Please try again in a minute.")
        # --- Copernicus DEM
        progress("4/4 Downloading elevation (Copernicus DEM GLO-30) and making the zip")
        dems = list(es.search(collections=["cop-dem-glo-30"], bbox=bbox).items())
        files.append(_dem(dems, bbox, tmp / "Copernicus_DEM_GLO30_elevation.tif") | {"band": "DEM"})
        manifest = {
            "name": n, "display_name": name.strip(), "created_at": datetime.now(timezone.utc).isoformat(),
            "centre": {"lat": round(lat, 6), "lon": round(lon, 6)}, "half_size_km": half_km,
            "bbox_wgs84": [round(v, 6) for v in bbox], "country": "India",
            "sentinel2": s2, "sentinel1": {"item": s1.id, "datetime": str(s1.datetime), "orbit": orbit,
                                           "units": "gamma0 RTC, linear power"},
            "dem": {"items": [i.id for i in dems]}, "files": files,
            "sources": {"sentinel2_and_dem": EARTH_SEARCH + " (AWS Open Data)", "sentinel1": PLANETARY},
            "note": "Original pixel values, only clipped to the box. Use with 'Find Mn from your images'.",
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2))
        zp = tmp / f"{n}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(tmp.iterdir()):
                if f.suffix in (".tif", ".json"):
                    z.write(f, f.name)
        manifest["zip"] = zp.name
        manifest["zip_mb"] = round(zp.stat().st_size / 1e6, 2)
        manifest["runtime_s"] = round(time.time() - t0, 1)
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2))
        tmp.rename(folder)
        progress(f"Done - saved in image_packages/{n}/ ({manifest['zip_mb']} MB zip)")
        return manifest
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def list_packages() -> list[dict]:
    out = []
    if not PACKAGES.exists():
        return out
    for m in sorted(PACKAGES.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        j = json.loads(m.read_text())
        out.append({k: j.get(k) for k in ("name", "display_name", "created_at", "centre", "half_size_km", "zip",
                                         "zip_mb")} | {"folder": f"image_packages/{j['name']}",
                                                       "n_files": len(j.get("files", []))})
    return out


def get(name: str) -> dict:
    n = safe_name(name)
    p = PACKAGES / n / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(n)
    return json.loads(p.read_text())


def zip_path(name: str) -> Path:
    m = get(name)
    return PACKAGES / m["name"] / m["zip"]
