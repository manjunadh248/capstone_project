"""Satellite Data Acquisition Interface for Sentinel-2, Copernicus DEM, and SAR.

Connects to local scanned areas, downloaded image packages, precomputed global/India
patches, and live STAC archives with transparent source provenance and ocean checks.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np

from ..shared.config import DATA, RESOLUTION_M, ROOT, grid_around

PATCHES_DIR = DATA / "detector" / "sites"
AREAS_DIR = DATA / "areas"
PACKAGES_DIR = ROOT / "image_packages"


def _haversine_km(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    p = math.pi / 180.0
    h = (
        math.sin((b_lat - a_lat) * p / 2.0) ** 2
        + math.cos(a_lat * p) * math.cos(b_lat * p) * math.sin((b_lon - a_lon) * p / 2.0) ** 2
    )
    return 2.0 * 6371.0 * math.asin(math.sqrt(min(1.0, h)))


def resolve_admin_and_land(lat: float, lon: float) -> Dict[str, Any]:
    """Return offline Natural Earth country, state, in_india flag, and land/ocean check."""
    from ..shared.config import in_india

    is_in_india = bool(in_india(lat, lon))
    country = "India" if is_in_india else "International"
    state = ""
    is_ocean = False

    try:
        from shapely.geometry import Point
        from ..locations import _admin1

        adm_index = _admin1()
        if adm_index is not None:
            tree, geoms, names = adm_index
            pt = Point(lon, lat)
            hits = [int(i) for i in tree.query(pt, predicate="intersects")]
            if hits:
                idx = hits[0]
                st, ctry = names[idx]
                state = str(st or "")
                country = str(ctry or country)
                is_in_india = is_in_india or (country.lower() == "india")
            else:
                nearest_idx = int(tree.nearest(pt))
                dist_deg = float(pt.distance(geoms[nearest_idx]))
                if dist_deg > 0.15:
                    is_ocean = True
                    country = "Ocean / Water"
                    state = ""
                else:
                    st, ctry = names[nearest_idx]
                    state = str(st or "")
                    country = str(ctry or country)
    except Exception:
        pass

    return {
        "country": country,
        "state": state,
        "region_scope": "India" if is_in_india and not is_ocean else "Global",
        "is_ocean": is_ocean,
    }


def _find_nearby_area(lat: float, lon: float, max_km: float = 2.5) -> Optional[Tuple[Path, float]]:
    """Find an already-scanned area in data/areas/ covering the clicked point."""
    if not AREAS_DIR.exists():
        return None
    best: Optional[Tuple[Path, float]] = None
    for summary_p in AREAS_DIR.glob("AREA_*/summary.json"):
        raw_dir = summary_p.parent / "raw"
        if not (raw_dir / "raw_s2_B12.tif").exists():
            continue
        try:
            s = json.loads(summary_p.read_text(encoding="utf8"))
            c = s.get("centre", {})
            d = _haversine_km(lat, lon, float(c["lat"]), float(c["lon"]))
            limit = max(max_km, float(s.get("half_size_km", 1.5)) * 0.85)
            if d <= limit and (best is None or d < best[1]):
                best = (raw_dir, d)
        except Exception:
            continue
    return best


def _find_nearby_package(lat: float, lon: float, max_km: float = 3.0) -> Optional[Tuple[Path, float]]:
    """Find a downloaded Sentinel-2 package in image_packages/ covering the point."""
    if not PACKAGES_DIR.exists():
        return None
    best: Optional[Tuple[Path, float]] = None
    for manifest_p in PACKAGES_DIR.glob("*/manifest.json"):
        try:
            m = json.loads(manifest_p.read_text(encoding="utf8"))
            c = m.get("centre", {})
            d = _haversine_km(lat, lon, float(c["lat"]), float(c["lon"]))
            limit = max(max_km, float(m.get("half_size_km", 2.0)) * 0.85)
            if d <= limit and (best is None or d < best[1]):
                best = (manifest_p.parent, d)
        except Exception:
            continue
    return best


def fetch_site_patch(
    lat: float,
    lon: float,
    half_km: float = 1.5,
    force_download: bool = False,
) -> Dict[str, Any]:
    """Acquire satellite features for any site (lat, lon) worldwide or in India.

    Returns dictionary of computed layer statistics plus provenance metadata keys
    `_data_source` and `_proxy_distance_km`.
    """
    half_m = half_km * 1000.0

    # 1. Check exact or nearby local analysed area cache
    area_id = f"AREA_{lat:.4f}N_{lon:.4f}E_{half_km:g}km".replace(".", "p").replace("-", "m")
    area_raw = AREAS_DIR / area_id / "raw"
    area_hit: Optional[Tuple[Path, float]] = (area_raw, 0.0) if (area_raw.exists() and (area_raw / "raw_s2_B12.tif").exists()) else _find_nearby_area(lat, lon)
    if area_hit and not force_download:
        raw_dir, dist_km = area_hit
        try:
            from ..d1_data.features import compute_features
            from ..d6_detector.dataset import summarise

            grid = grid_around(lon, lat, half_m, RESOLUTION_M)
            feats = compute_features(raw_dir)
            stats = summarise(feats, grid.res)
            stats["_data_source"] = f"Scanned Sentinel-2 + DEM Area ({raw_dir.parent.name}, {dist_km:.1f} km)"
            stats["_proxy_distance_km"] = round(dist_km, 2)
            return stats
        except Exception:
            pass

    # 2. Check nearby downloaded image package (image_packages/*)
    pkg_hit = _find_nearby_package(lat, lon)
    if pkg_hit and not force_download:
        pkg_dir, dist_km = pkg_hit
        try:
            from .predict import extract_features_from_package

            _, _, _, _, stats = extract_features_from_package(pkg_dir)
            stats["_data_source"] = f"Downloaded Sentinel-2 GeoTIFF Package ({pkg_dir.name}, {dist_km:.1f} km)"
            stats["_proxy_distance_km"] = round(dist_km, 2)
            return stats
        except Exception:
            pass

    # 3. Check local precomputed dataset (dataset.parquet preferred, fallback features.parquet)
    ds_path = DATA / "manganese_ai" / "dataset.parquet"
    feat_path = ds_path if ds_path.exists() else (DATA / "detector" / "features.parquet")

    if feat_path.exists() and not force_download:
        import pandas as pd

        df = pd.read_parquet(feat_path)
        d_km = np.array([_haversine_km(lat, lon, float(r_lat), float(r_lon)) for r_lat, r_lon in zip(df["lat"], df["lon"])])
        nearest_idx = int(np.argmin(d_km))
        nearest_dist = float(d_km[nearest_idx])
        nearest_row = df.iloc[nearest_idx].to_dict()

        # If within 18 km of a verified cached patch, return it directly
        if nearest_dist <= 18.0:
            nearest_row["_data_source"] = f"Cached Sentinel-2 + DEM Patch ({nearest_row.get('name', 'site')}, {nearest_dist:.1f} km)"
            nearest_row["_proxy_distance_km"] = round(nearest_dist, 2)
            return nearest_row

        # Check if there is a known recorded deposit right at the spot (<= 5 km)
        has_recorded_spot = False
        try:
            from ..d6_detector.presence import _recorded

            rec = _recorded(lat, lon)
            if rec.get("within_10km") and rec["within_10km"][0]["distance_km"] <= 5.0:
                has_recorded_spot = True
        except Exception:
            pass

        # Safety guard: if no cached patch is within 18 km and no deposit is recorded nearby,
        # NEVER borrow a distant positive mine's pixels as a proxy for an unmineralized place.
        if nearest_row.get("label", 0) == 1 and not has_recorded_spot:
            neg_mask = (df["label"] == 0).to_numpy()
            if neg_mask.any():
                neg_dists = np.where(neg_mask, d_km, 1e9)
                neg_idx = int(np.argmin(neg_dists))
                neg_row = df.iloc[neg_idx].to_dict()
                neg_dist = float(d_km[neg_idx])
                neg_row["_data_source"] = f"Regional background analog ({neg_row.get('name', 'background')}, {neg_dist:.0f} km away; no Mn recorded locally)"
                neg_row["_proxy_distance_km"] = round(neg_dist, 2)
                return neg_row

        nearest_row["_data_source"] = f"Regional satellite analog ({nearest_row.get('name', 'site')}, {nearest_dist:.0f} km away)"
        nearest_row["_proxy_distance_km"] = round(nearest_dist, 2)
        return nearest_row

    # 4. Online streaming via dataset.py's patch_features (if force_download or no local cache)
    try:
        from ..d6_detector.dataset import patch_features

        stats = patch_features(lat, lon, half_m=half_m)
        stats["_data_source"] = "Live Sentinel-2 + Copernicus DEM STAC Stream"
        stats["_proxy_distance_km"] = 0.0
        return stats
    except Exception as e:
        if feat_path.exists():
            import pandas as pd

            df = pd.read_parquet(feat_path)
            d_km = np.array([_haversine_km(lat, lon, float(r_lat), float(r_lon)) for r_lat, r_lon in zip(df["lat"], df["lon"])])
            nearest_idx = int(np.argmin(d_km))
            row = df.iloc[nearest_idx].to_dict()
            row["_data_source"] = f"Offline regional analog ({row.get('name', 'site')}, {float(d_km[nearest_idx]):.0f} km away)"
            row["_proxy_distance_km"] = round(float(d_km[nearest_idx]), 2)
            return row
        raise RuntimeError(f"Satellite acquisition failed and no local offline data found: {e}")
