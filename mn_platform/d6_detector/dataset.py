"""Build the multi-site training set for the manganese detector.

Sites (all from public, trusted records)
  positive  "mn"      USGS MRDS deposits whose PRIMARY commodity is manganese and that were mined
                      (Producer / Past Producer), location-checked (no "conflict" records)
  negative  "other"   mined deposits of OTHER commodities (no manganese at all) from the same regions,
                      >= 5 km from any manganese record. Forces the model to learn what is specific to
                      manganese, not "this looks like a mine".
  negative  "ground"  random land points 15-80 km from a positive and >= 5 km from any MRDS record
                      (ordinary farmland / forest / desert of the same region)
  eval      "india_check" fixed Indian checks never used for training decisions: known Mn mines
                      (Ukwa, Garbham, Bharweli, Tirodi ...) and no-manganese controls (Punjab, Thar,
                      Deccan, Jalandhar)

Features per site: a 3 x 3 km patch of a whole-year (2024) Sentinel-2 median of the clearest scenes,
Sentinel-1 radar and Copernicus DEM -> the same 24 layers as D1 -> statistics over the inner 1.5 km
and the whole patch. Each site is cached (data/detector/sites/<site_id>.json), so the build resumes.

Run:  python -m mn_platform.d6_detector.dataset  [--limit N] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ..shared.config import DATA, REFERENCE, RESOLUTION_M, grid_around

DET = DATA / "detector"
SITES_DIR = DET / "sites"
SITES_CSV = DET / "sites.csv"
FEATURES = DET / "features.parquet"
WINDOW = "2024-01-01/2024-12-31"          # a full year: works in both hemispheres and all climates
PATCH_HALF_M = 1500.0
INNER_RADIUS_M = 750.0
INDIA_CHECKS = [   # (name, lat, lon, label) - label 1 = manganese recorded, 0 = no manganese known
    ("Ukwa mine, Balaghat", 21.9661, 80.4670, 1), ("Bharweli mine, Balaghat", 21.8161, 80.1837, 1),
    ("Tirodi mine, Balaghat", 21.6828, 79.7503, 1), ("Kodur-Garbham mines, Vizianagaram", 18.2748, 83.5503, 1),
    ("Mansar mine, Nagpur", 21.3995, 79.2604, 1), ("Barbil, Keonjhar", 22.1161, 85.3502, 1),
    ("Punjab alluvial plain (Ludhiana)", 30.90, 75.85, 0), ("Thar desert (Jaisalmer)", 26.95, 70.85, 0),
    ("Deccan basalt plateau (Pune)", 18.62, 74.25, 0), ("Jalandhar farmland", 31.11, 75.67, 0),
    ("Ganga plain (Kanpur)", 26.45, 80.20, 0), ("Western Ghats forest (Kodagu)", 12.42, 75.74, 0),
]


def _km(a_lat, a_lon, b_lat, b_lon):
    p = math.pi / 180
    h = (math.sin((b_lat - a_lat) * p / 2) ** 2 +
         math.cos(a_lat * p) * math.cos(b_lat * p) * math.sin((b_lon - a_lon) * p / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(min(1.0, h)))


# ------------------------------------------------------------------ choosing the sites
def select_sites(n_pos: int = 240, seed: int = 0, out_csv: Path | None = None, caps=(90, 30),
                 with_other: bool = True) -> pd.DataFrame:
    from shapely import STRtree
    from shapely.geometry import Point, shape
    rng = np.random.default_rng(seed)
    z = zipfile.ZipFile(REFERENCE / "mn_sources" / "mrds-csv.zip")
    df = pd.read_csv(z.open("mrds.csv"), low_memory=False, encoding="latin-1").dropna(subset=["latitude", "longitude"])
    com = df[["commod1", "commod2", "commod3"]].fillna("").agg(";".join, axis=1).str.lower()
    mined = df["dev_stat"].isin(["Producer", "Past Producer"])
    has_mn = com.str.contains("manganese")
    # location check results (world + India catalogues): never train on a record whose point is wrong
    bad = set()
    for p in (REFERENCE / "mn_occurrences_world.json", REFERENCE / "mn_occurrences_india.json"):
        if p.exists():
            for r in json.loads(p.read_text(encoding="utf8"))["records"]:
                if r["location_status"] == "conflict" or r["is_region_summary"]:
                    bad.add(str(r["id"]))
    pos = df[mined & df["commod1"].fillna("").str.lower().str.contains("manganese") &
             ~df["dep_id"].astype(str).isin(bad) & (df["country"] != "India")].copy()
    # India positives come from the India catalogue's checked records, but India is kept for evaluation
    # (INDIA_CHECKS) - so Indian sites are excluded from training to keep the India test honest.
    # balance countries: the US dominates MRDS
    pos = pos.sample(frac=1, random_state=seed)
    pos = pd.concat([g.head(caps[0] if c == "United States" else caps[1]) for c, g in pos.groupby("country")])
    if len(pos) > n_pos:
        pos = pos.sample(n_pos, random_state=seed)
    mn_pts = df[has_mn][["latitude", "longitude"]].to_numpy()
    all_pts = df[["latitude", "longitude"]].to_numpy()

    def far_from(lat, lon, pts, km):
        near = pts[(np.abs(pts[:, 0] - lat) < km / 100) & (np.abs(pts[:, 1] - lon) < km / 60)]
        return all(_km(lat, lon, a, b) >= km for a, b in near)

    other = df[mined & ~has_mn & ~df["country"].eq("India")]
    other_xy = other[["latitude", "longitude"]].to_numpy()
    countries = json.loads((REFERENCE / "mn_sources" / "ne_10m_admin_0_countries.geojson").read_text(encoding="utf8"))["features"]
    cgeo = [shape(f["geometry"]) for f in countries]
    tree = STRtree(cgeo)
    rows = []
    for r in pos.itertuples(index=False):
        lat, lon = float(r.latitude), float(r.longitude)
        grp = f"{r.country}|{round(lat / 5)}_{round(lon / 5)}"
        rows.append(dict(site_id=f"MN_{r.dep_id}", lat=lat, lon=lon, label=1, kind="mn", country=r.country,
                         group=grp, name=r.site_name, ref=r.url))
        # hard negative: another commodity's mine 20-200 km away, >= 5 km from any Mn record
        d = np.hypot(other_xy[:, 0] - lat, (other_xy[:, 1] - lon) * math.cos(math.radians(lat))) * 111
        idx = np.where((d > 20) & (d < 200))[0] if with_other else np.array([], int)
        rng.shuffle(idx)
        for i in idx[:40]:
            o = other.iloc[i]
            if far_from(o.latitude, o.longitude, mn_pts, 5):
                rows.append(dict(site_id=f"OT_{o.dep_id}", lat=float(o.latitude), lon=float(o.longitude), label=0,
                                 kind="other", country=o.country, group=grp,
                                 name=f"{o.site_name} ({str(o.commod1).split(',')[0]})", ref=o.url))
                break
        # ordinary ground: random land point 15-80 km away, >= 5 km from any MRDS record
        for _ in range(30):
            ang, dist = rng.uniform(0, 2 * math.pi), rng.uniform(15, 80)
            la = lat + dist / 111 * math.cos(ang)
            lo = lon + dist / (111 * max(math.cos(math.radians(lat)), 0.2)) * math.sin(ang)
            if not [i for i in tree.query(Point(lo, la), predicate="intersects")]:
                continue                                       # sea
            if far_from(la, lo, all_pts, 5):
                rows.append(dict(site_id=f"GR_{r.dep_id}", lat=round(la, 5), lon=round(lo, 5), label=0, kind="ground",
                                 country=r.country, group=grp, name="random ground", ref=None))
                break
    for i, (nm, la, lo, lab) in enumerate(INDIA_CHECKS):
        rows.append(dict(site_id=f"IN_{i:02d}", lat=la, lon=lo, label=lab, kind="india_check", country="India",
                         group="India|check", name=nm, ref=None))
    out = pd.DataFrame(rows).drop_duplicates("site_id")
    DET.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv or SITES_CSV, index=False)
    return out


# ------------------------------------------------------------------ satellite patch -> features
def patch_features(lat: float, lon: float, half_m: float = PATCH_HALF_M, raw_dir: Path | None = None) -> dict:
    """Download a whole-year patch around a point and summarise its 24 layers (inner disc + whole patch)."""
    from ..d1_data import acquire
    from ..d1_data.features import FEATURE_DEFS, compute_features
    grid = grid_around(lon, lat, half_m, RESOLUTION_M)
    tmp = Path(raw_dir) if raw_dir else Path(tempfile.mkdtemp(prefix="mn_det_"))
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        if not (tmp / "raw_dem_elevation_m.tif").exists():
            acquire.acquire_dem(grid=grid, out_dir=tmp)
        if not (tmp / "raw_s2_B12.tif").exists():
            acquire.acquire_sentinel2(max_cloud=20, grid=grid, out_dir=tmp, window=WINDOW, max_items=12)
        if not (tmp / "raw_s1_vh_db.tif").exists():
            try:
                acquire.acquire_sentinel1(grid=grid, out_dir=tmp, window=WINDOW, max_items=6)
            except ValueError:                     # VV-only region: radar features left blank (NaN)
                from ..shared.rasterio_io import write_layer
                blank = np.full((grid.height, grid.width), np.nan, np.float32)
                for pol in ("vv", "vh"):
                    write_layer(f"raw_s1_{pol}_db", blank, units="dB", description="no dual-pol S1",
                                out_dir=tmp, grid=grid)
        feats = compute_features(tmp)
        return summarise(feats, grid.res)
    finally:
        if not raw_dir:
            shutil.rmtree(tmp, ignore_errors=True)


def summarise(feats: dict, res: float, centre_rc=None) -> dict:
    """Statistics of each layer over an inner disc (the site) and the whole window (its surroundings)."""
    shape = next(iter(feats.values())).shape
    r0, c0 = centre_rc or (shape[0] / 2, shape[1] / 2)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    inner = np.hypot(yy - r0, xx - c0) * res <= INNER_RADIUS_M
    out = {}
    for name, a in feats.items():
        a = a.astype("float64")
        v_in, v_all = a[inner & np.isfinite(a)], a[np.isfinite(a)]
        if v_in.size < 20 or v_all.size < 50:
            continue
        m_in, m_all = float(v_in.mean()), float(v_all.mean())
        out[f"{name}__mean"] = m_in
        out[f"{name}__std"] = float(v_in.std())
        out[f"{name}__p10"] = float(np.percentile(v_in, 10))
        out[f"{name}__p90"] = float(np.percentile(v_in, 90))
        out[f"{name}__contrast"] = m_in - m_all              # site vs its surroundings
    return out


ESSENTIAL = [f"{b}__mean" for b in ("B02", "B03", "B04", "B05", "B08", "B11", "B12", "elevation_m")]


def complete(features: dict) -> bool:
    """A site is only usable if every optical band and the DEM arrived (intermittent download errors -
    e.g. TLS certificate failures on this PC - can drop whole bands without raising)."""
    return all(k in features and features[k] is not None and math.isfinite(features[k]) for k in ESSENTIAL)


def _fetch_site(row: dict) -> dict:
    SITES_DIR.mkdir(parents=True, exist_ok=True)
    p = SITES_DIR / f"{row['site_id']}.json"
    if p.exists():
        rec = json.loads(p.read_text())
        if (rec.get("ok") and complete(rec.get("features", {}))) or "no scenes" in rec.get("error", "").lower():
            return rec                              # done, or permanently unavailable

    t0 = time.time()
    rec = {"site_id": row["site_id"]}
    for attempt in range(2):
        try:
            f = patch_features(row["lat"], row["lon"])
            if not complete(f):
                raise RuntimeError("incomplete download (missing optical bands or DEM)")
            rec = {"site_id": row["site_id"], "ok": True, "features": f}
            break
        except Exception as e:                                  # no scenes / network: record and move on
            rec |= {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
            time.sleep(3)
    rec["seconds"] = round(time.time() - t0, 1)
    p.write_text(json.dumps(rec))
    return rec


def build(limit: int | None = None, workers: int = 6, progress=print) -> pd.DataFrame:
    SITES_DIR.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(SITES_CSV) if SITES_CSV.exists() else select_sites()
    todo = sites.to_dict("records")[:limit] if limit else sites.to_dict("records")
    done, failed, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_site, r): r for r in todo}
        for f in as_completed(futs):
            rec = f.result()
            done += 1
            failed += not rec.get("ok")
            if done % 10 == 0 or done == len(todo):
                progress(f"{done}/{len(todo)} sites ({failed} failed) - {time.time() - t0:.0f} s")
    rows = []
    for r in sites.to_dict("records"):
        p = SITES_DIR / f"{r['site_id']}.json"
        if p.exists():
            rec = json.loads(p.read_text())
            if rec.get("ok") and complete(rec["features"]):
                rows.append(r | rec["features"])
    table = pd.DataFrame(rows)
    table.to_parquet(FEATURES, index=False)
    progress(f"features: {len(table)} sites x {table.shape[1]} columns -> {FEATURES}")
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--select", action="store_true", help="re-select the sites")
    a = ap.parse_args()
    if a.select or not SITES_CSV.exists():
        s = select_sites()
        print(s["kind"].value_counts().to_dict(), "countries:", s["country"].nunique())
    build(a.limit, a.workers)
