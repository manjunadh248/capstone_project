"""Real drillhole ingestion for D3: collar / survey / assay CSV -> pierce points on the ore plane.

Expected tables (column names are case-insensitive; common aliases are accepted)
  collar : hole_id, x, y, z [, azimuth, dip, depth]      x/y in metres (UTM) or lon/lat in degrees
  survey : hole_id, depth_m, azimuth, dip                 optional; straight holes from collar az/dip otherwise
  assay  : hole_id, from_m, to_m, mn_pct [, density_t_m3]

Conventions: azimuth clockwise from north (deg); dip below horizontal, -60 and 60 both mean 60 deg down.

Steps
  1. Desurvey each hole (tangent method between survey stations) -> 3-D position at any depth.
  2. For each hole, the ore intercept midpoint (length-weighted, Mn >= cutoff) is its pierce point.
  3. Ore plane: fitted by PCA through the pierce points (auto) or taken from the given strike/dip.
  4. Pierce points -> (u along strike, v down dip) on the plane; downhole lengths x |cos(angle to
     plane normal)| -> true thickness. The result has the same columns as synthetic_drillholes(),
     so the identical validation / compositing / kriging / simulation pipeline runs on it.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

ALIASES = {
    "hole_id": ["hole_id", "holeid", "hole", "bhid", "bh_id", "borehole", "borehole_id", "dhid", "id"],
    "x": ["x", "east", "easting", "x_m", "utm_e"], "y": ["y", "north", "northing", "y_m", "utm_n"],
    "z": ["z", "rl", "elev", "elevation", "z_m", "collar_rl"], "lon": ["lon", "long", "longitude"],
    "lat": ["lat", "latitude"], "azimuth": ["azimuth", "azi", "az", "bearing"], "dip": ["dip", "inclination", "incl"],
    "depth": ["depth", "max_depth", "total_depth", "eoh", "length", "depth_m_total"],
    "depth_m": ["depth_m", "depth", "at", "survey_depth"],
    "from_m": ["from_m", "from", "depth_from", "from_depth"], "to_m": ["to_m", "to", "depth_to", "to_depth"],
    "mn_pct": ["mn_pct", "mn", "mn%", "mn_percent", "mn_pc", "grade", "grade_mn"],
    "density_t_m3": ["density_t_m3", "density", "sg", "bulk_density", "bd"],
}


def _norm(df: pd.DataFrame, wanted: list[str], required: list[str], table: str) -> pd.DataFrame:
    cols = {c.strip().lower().replace(" ", "_"): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    for key in wanted:
        for a in ALIASES[key]:
            if a in cols:
                out[key] = df[cols[a]]
                break
    missing = [r for r in required if r not in out]
    if missing:
        raise ValueError(f"{table}: missing column(s) {missing}; found {list(df.columns)}")
    out["hole_id"] = out["hole_id"].astype(str).str.strip()
    for c in out.columns:
        if c != "hole_id":
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def read_tables(collar_csv: str, assay_csv: str, survey_csv: str | None = None):
    collar = _norm(pd.read_csv(io.StringIO(collar_csv)),
                   ["hole_id", "x", "y", "z", "lon", "lat", "azimuth", "dip", "depth"], ["hole_id"], "collar")
    if not ({"x", "y"} <= set(collar) or {"lon", "lat"} <= set(collar)):
        raise ValueError("collar: need x,y (metres) or lon,lat (degrees)")
    if "x" not in collar:
        from pyproj import Transformer
        from ..shared.config import utm_epsg_for
        crs = utm_epsg_for(float(collar.lon.mean()), float(collar.lat.mean()))
        collar["x"], collar["y"] = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
            collar.lon.values, collar.lat.values)
    if "z" not in collar:
        collar["z"] = 0.0
    collar["azimuth"] = collar.get("azimuth", pd.Series(0.0, index=collar.index)).fillna(0.0)
    collar["dip"] = collar.get("dip", pd.Series(-90.0, index=collar.index)).fillna(-90.0)
    assay = _norm(pd.read_csv(io.StringIO(assay_csv)),
                  ["hole_id", "from_m", "to_m", "mn_pct", "density_t_m3"], ["hole_id", "from_m", "to_m", "mn_pct"], "assay")
    survey = None
    if survey_csv and survey_csv.strip():
        survey = _norm(pd.read_csv(io.StringIO(survey_csv)), ["hole_id", "depth_m", "azimuth", "dip"],
                       ["hole_id", "depth_m", "azimuth", "dip"], "survey")
    unknown = sorted(set(assay.hole_id) - set(collar.hole_id))
    if unknown:
        raise ValueError(f"assay holes without a collar: {unknown[:10]}")
    return collar, assay, survey


def _dirvec(az, dip):
    az, d = np.radians(az), np.radians(abs(dip))
    return np.array([np.sin(az) * np.cos(d), np.cos(az) * np.cos(d), -np.sin(d)])


def _position(c, stations, depth):
    """Tangent desurvey: walk along station segments (each segment uses its top station's direction)."""
    p = np.array([c.x, c.y, c.z], float)
    prev_d, prev_v = 0.0, _dirvec(stations[0][1], stations[0][2])
    for sd, az, dip in stations[1:]:
        if depth <= sd:
            break
        p = p + prev_v * (sd - prev_d)
        prev_d, prev_v = sd, _dirvec(az, dip)
    return p + prev_v * (depth - prev_d), prev_v


def _stations(c, survey):
    st = [(0.0, c.azimuth, c.dip)]
    if survey is not None:
        s = survey[survey.hole_id == c.hole_id].sort_values("depth_m")
        st = [(0.0, s.azimuth.iloc[0], s.dip.iloc[0])] if len(s) else st
        st += [(float(r.depth_m), float(r.azimuth), float(r.dip)) for r in s.itertuples() if r.depth_m > 0]
    return st


def plane_from(strike_az: float, dip: float):
    """Unit strike vector, down-dip vector and normal for a plane dipping 90 deg clockwise... of strike
    using the right-hand rule (dip direction = strike + 90)."""
    s = np.array([np.sin(np.radians(strike_az)), np.cos(np.radians(strike_az)), 0.0])
    dd_az = np.radians(strike_az + 90)
    d = np.radians(dip)
    down = np.array([np.sin(dd_az) * np.cos(d), np.cos(dd_az) * np.cos(d), -np.sin(d)])
    n = np.cross(s, down)
    return s, down, n / np.linalg.norm(n)


def to_plane(collar, assay, survey=None, cutoff_pct=10.0, strike_az=None, dip=None,
             default_density=3.6) -> tuple[pd.DataFrame, dict]:
    pts, dirs, holes = [], [], []
    for c in collar.itertuples():
        a = assay[assay.hole_id == c.hole_id]
        if a.empty:
            continue
        st = _stations(c, survey)
        L = (a.to_m - a.from_m).clip(lower=0)
        ore = a.mn_pct >= cutoff_pct
        w = L * ore if (L * ore).sum() > 0 else L
        mid = float(((a.from_m + a.to_m) / 2 * w).sum() / max(w.sum(), 1e-9))
        p, v = _position(c, st, mid)
        pts.append(p); dirs.append(v); holes.append((c.hole_id, bool(ore.any())))
    if len(pts) < 6:
        raise ValueError(f"need at least 6 holes with assays, got {len(pts)}")
    P, V = np.array(pts), np.array(dirs)
    has_ore = np.array([h[1] for h in holes])
    info = {"n_holes": len(P), "n_holes_with_ore": int(has_ore.sum())}
    fitted = False
    if strike_az is None or dip is None:
        Q = P[has_ore] if has_ore.sum() >= 4 else P
        w_, vecs = np.linalg.eigh(np.cov((Q - Q.mean(0)).T))
        if w_[1] / max(w_[2], 1e-9) > 0.01:          # points span a plane (not a single line)
            n = vecs[:, 0]
            if n[2] < 0:
                n = -n
            dip = float(np.degrees(np.arccos(min(1.0, abs(n[2])))))
            dd_az = float(np.degrees(np.arctan2(n[0], n[1]))) % 360   # horizontal part of the upward normal
            strike_az = (dd_az - 90) % 360
            fitted = True
        else:
            strike_az, dip = 60.0, 75.0
            info["plane_warning"] = "pierce points are nearly collinear; used default strike N60E dip 75"
    s, down, n = plane_from(strike_az, dip)
    P0 = P.mean(0)
    u = (P - P0) @ s
    v = (P - P0) @ down
    u, v = u - u.min(), v - v.min()
    factor = np.abs(V @ n)                       # downhole length -> true thickness
    info.update({"plane": "fitted (PCA through ore pierce points)" if fitted else "given",
                 "strike_az_deg": round(float(strike_az), 1), "dip_deg": round(float(dip), 1),
                 "dip_direction_deg": round(float((strike_az + 90) % 360), 1),
                 "true_thickness_factor_median": round(float(np.median(factor)), 3),
                 "strike_extent_m": round(float(u.max()), 1), "dip_extent_m": round(float(v.max()), 1)})
    rows = []
    dens_assumed = "density_t_m3" not in assay or assay.density_t_m3.isna().all()
    for (hid, _), uu, vv, f in zip(holes, u, v, factor):
        a = assay[assay.hole_id == hid].copy()
        a["u_m"], a["v_m"] = uu, vv
        a["from_m"], a["to_m"] = a.from_m * f, a.to_m * f
        if dens_assumed:
            a["density_t_m3"] = default_density
        rows.append(a)
    df = pd.concat(rows, ignore_index=True)
    df["density_t_m3"] = df["density_t_m3"].fillna(default_density)
    info["density"] = f"assumed constant {default_density} t/m3 (no density column)" if dens_assumed else "from assay table"
    return df[["hole_id", "u_m", "v_m", "from_m", "to_m", "mn_pct", "density_t_m3"]], info


def template_tables(spacing_u=100.0, spacing_v=80.0) -> dict[str, str]:
    """Example collar/survey/assay CSVs in real UTM-44N coordinates at the Bharweli mine, generated from
    the synthetic test deposit. Uploading them reproduces the synthetic estimate (round-trip test)."""
    from pyproj import Transformer
    from ..shared.config import OSM_BHARVELI_WAY_ID, UTM, WGS84, osm_mine_polygons
    from .estimate import DepositSpec, synthetic_drillholes, synthetic_truth
    spec = DepositSpec()
    truth = synthetic_truth(spec)
    dh = synthetic_drillholes(truth, spacing_u, spacing_v)
    poly, _ = osm_mine_polygons()[OSM_BHARVELI_WAY_ID]
    ox, oy = Transformer.from_crs(WGS84, UTM, always_xy=True).transform(poly.centroid.x, poly.centroid.y)
    # Balaghat band: strike N60E dipping 75 to the NW -> right-hand-rule strike is 240
    s, down, n = plane_from(240.0, spec.dip_deg)
    surface_z, hole_az, hole_dip = 380.0, 150.0, -60.0       # holes drilled from the NW toward the SE
    hv = _dirvec(hole_az, hole_dip)
    f = abs(hv @ n)
    origin = np.array([ox, oy, surface_z - 30.0]) - s * spec.strike_len_m / 2
    collars, surveys, assays = [], [], []
    for hid, h in dh.groupby("hole_id", sort=False):
        pierce = origin + s * h.u_m.iloc[0] + down * h.v_m.iloc[0]
        L = (surface_z - pierce[2]) / abs(hv[2])
        col = pierce - hv * L
        depth = round(L + (h.to_m.max()) / f + 5, 1)
        collars.append({"hole_id": hid, "x": round(col[0], 2), "y": round(col[1], 2), "z": round(col[2], 2),
                        "azimuth": hole_az, "dip": hole_dip, "depth": depth})
        surveys += [{"hole_id": hid, "depth_m": 0.0, "azimuth": hole_az, "dip": hole_dip},
                    {"hole_id": hid, "depth_m": depth, "azimuth": hole_az, "dip": hole_dip}]
        for r in h.itertuples():
            assays.append({"hole_id": hid, "from_m": round(L + r.from_m / f, 3), "to_m": round(L + r.to_m / f, 3),
                           "mn_pct": r.mn_pct, "density_t_m3": r.density_t_m3})
    return {"collar": pd.DataFrame(collars).to_csv(index=False), "survey": pd.DataFrame(surveys).to_csv(index=False),
            "assay": pd.DataFrame(assays).to_csv(index=False)}
