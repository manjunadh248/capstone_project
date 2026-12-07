"""Developer 3 - manganese resource estimation workflow (grade, tonnage, uncertainty).

DATA STATUS - READ FIRST
  No public borehole / assay / density data exists for the Bharweli lease. This module therefore
  runs on a SYNTHETIC test deposit whose geometry follows the published geology of the Balaghat
  ore band (tabular, strike ~N60E, dip ~75 NW, grades 20-48 % Mn). Every output carries
  data_status="SYNTHETIC_TEST_DATA". Replace `synthetic_drillholes()` with real collar/survey/assay
  tables (same columns) and the identical pipeline produces a real estimate.

  Real, officially reported figures for the mine are surfaced separately (resource_reference.json)
  and are never mixed with these estimates.

Method (standard for thin, steep tabular orebodies)
  1. Validate assays (missing, duplicates, out-of-range, unit checks).
  2. Composite each hole's ore intercept (grade >= cutoff) -> pierce point (u,v) on the vein plane,
     true thickness T and accumulation A = grade x T.
  3. Experimental variograms of T and A on the vein plane; fit spherical models.
  4. Ordinary kriging of T and A onto a 2D block grid on the plane; grade = A/T.
  5. Tonnage = area x T x density ; contained Mn = tonnage x grade/100.
  6. Uncertainty: conditional Gaussian simulation (kriging + simulated kriging error), 200 realisations
     -> P10/P50/P90 of ore tonnes and contained Mn; illustrative confidence classes by kriging variance.
  7. Because the deposit is synthetic, the estimate is scored against the known truth.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial.distance import cdist

DATA_STATUS = "SYNTHETIC_TEST_DATA"
MODEL_VERSION = "d3-accumulation-ok-v1"


# --------------------------------------------------------------------------- synthetic deposit
@dataclass
class DepositSpec:
    strike_len_m: float = 1200.0
    dip_len_m: float = 450.0
    strike_az_deg: float = 60.0
    dip_deg: float = 75.0
    mean_thickness_m: float = 5.0
    mean_grade_pct: float = 34.0
    corr_range_m: float = 180.0
    cell_m: float = 10.0
    seed: int = 11


def _grf(nu, nv, cell, rng_m, rng):
    """Gaussian random field with ~spherical-like correlation via FFT filtering."""
    kx = np.fft.fftfreq(nu, d=cell)
    ky = np.fft.fftfreq(nv, d=cell)
    k2 = kx[None, :] ** 2 + ky[:, None] ** 2
    a = rng_m / 3.0
    spec = np.exp(-2 * (np.pi ** 2) * k2 * a * a)
    noise = rng.normal(size=(nv, nu))
    f = np.real(np.fft.ifft2(np.fft.fft2(noise) * np.sqrt(spec)))
    return (f - f.mean()) / f.std()


def synthetic_truth(spec: DepositSpec = DepositSpec()) -> dict:
    rng = np.random.default_rng(spec.seed)
    nu, nv = int(spec.strike_len_m / spec.cell_m), int(spec.dip_len_m / spec.cell_m)
    z1, z2 = _grf(nu, nv, spec.cell_m, spec.corr_range_m, rng), _grf(nu, nv, spec.cell_m, spec.corr_range_m, rng)
    thick = np.clip(spec.mean_thickness_m * np.exp(0.35 * z1 - 0.06), 0.0, None)
    # lens pinches out towards the edges
    uu, vv = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(-1, 1, nv))
    taper = np.clip(1.25 - (uu ** 4 + vv ** 4), 0, 1)
    thick = thick * taper
    grade = np.clip(spec.mean_grade_pct + 6.5 * (0.6 * z1 + 0.8 * z2), 12, 50)
    density = 2.9 + 0.022 * grade      # assumption: Mn-oxide ore denser than gondite host (t/m3)
    return {"spec": spec, "thickness": thick, "grade": grade, "density": density,
            "u": (np.arange(nu) + 0.5) * spec.cell_m, "v": (np.arange(nv) + 0.5) * spec.cell_m}


def truth_totals(truth, cutoff_pct=10.0):
    c = truth["spec"].cell_m
    ore = truth["grade"] >= cutoff_pct
    vol = (truth["thickness"] * ore).sum() * c * c
    tonnes = (truth["thickness"] * truth["density"] * ore).sum() * c * c
    mn = (truth["thickness"] * truth["density"] * truth["grade"] / 100 * ore).sum() * c * c
    return {"volume_m3": float(vol), "ore_tonnes": float(tonnes), "contained_mn_tonnes": float(mn),
            "mean_grade_pct": float(mn / tonnes * 100)}


def synthetic_drillholes(truth, spacing_u=100.0, spacing_v=80.0, lab_cv=0.04, seed=3) -> pd.DataFrame:
    """Pierce-point drilling on a regular fence pattern with jitter; returns 1 m assay intervals."""
    rng = np.random.default_rng(seed)
    s = truth["spec"]
    rows = []
    hid = 0
    for u0 in np.arange(spacing_u / 2, s.strike_len_m, spacing_u):
        for v0 in np.arange(spacing_v / 2, s.dip_len_m, spacing_v):
            u = np.clip(u0 + rng.normal(0, spacing_u * 0.1), 0, s.strike_len_m - 1)
            v = np.clip(v0 + rng.normal(0, spacing_v * 0.1), 0, s.dip_len_m - 1)
            iu, iv = int(u / s.cell_m), int(v / s.cell_m)
            T = truth["thickness"][iv, iu]
            g = truth["grade"][iv, iu]
            hid += 1
            hole = f"SYN-DH{hid:03d}"
            # ore zone [0, T) split into ~1 m intervals, 3 m of host rock on either side
            n_ore = int(np.ceil(T)) if T > 0.2 else 0
            edges = np.linspace(0, T, n_ore + 1) if n_ore else np.array([0.0])
            ivs = [(k, k + 1.0, False) for k in range(-3, 0)]
            ivs += [(edges[k], edges[k + 1], True) for k in range(n_ore)]
            top = edges[-1]
            ivs += [(top + k, top + k + 1.0, False) for k in range(3)]
            for a, b, ore in ivs:
                assay = g * (1 + rng.normal(0, lab_cv)) if ore else max(0.2, rng.normal(3, 1.5))
                rows.append({"hole_id": hole, "u_m": u, "v_m": v, "from_m": round(float(a), 3),
                             "to_m": round(float(b), 3), "mn_pct": round(float(assay), 2),
                             "density_t_m3": round(float(2.9 + 0.022 * assay + rng.normal(0, 0.05)), 3)
                             if ore else 2.75})
    df = pd.DataFrame(rows)
    # inject QA/QC issues a real dataset would have
    df.loc[df.sample(3, random_state=seed).index, "mn_pct"] = np.nan
    dup = df.sample(2, random_state=seed + 1)
    df = pd.concat([df, dup], ignore_index=True)
    df.loc[df.sample(1, random_state=seed + 2).index, "mn_pct"] = 112.0   # impossible value (unit error)
    return df


# --------------------------------------------------------------------------- pipeline
def validate_assays(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report = {"n_intervals_in": int(len(df))}
    dups = df.duplicated(subset=["hole_id", "from_m", "to_m"])
    report["duplicates_removed"] = int(dups.sum())
    df = df[~dups]
    bad = (df.mn_pct < 0) | (df.mn_pct > 70)
    report["out_of_range_flagged"] = df.loc[bad, ["hole_id", "from_m", "mn_pct"]].to_dict("records")
    df = df[~bad]
    miss = df.mn_pct.isna()
    report["missing_assays"] = int(miss.sum())
    report["missing_policy"] = "treated as 'not sampled' (excluded), never as zero grade"
    df = df[~miss]
    overlap = df.sort_values(["hole_id", "from_m"]).groupby("hole_id").apply(
        lambda h: bool((h.from_m.values[1:] < h.to_m.values[:-1]).any()), include_groups=False)
    report["holes_with_overlaps"] = int(overlap.sum())
    report["n_intervals_valid"] = int(len(df))
    return df, report


def composite_intercepts(df: pd.DataFrame, cutoff_pct: float) -> pd.DataFrame:
    out = []
    for hole, h in df.groupby("hole_id"):
        ore = h[h.mn_pct >= cutoff_pct]
        L = (ore.to_m - ore.from_m)
        T = float(L.sum())
        out.append({"hole_id": hole, "u_m": h.u_m.iloc[0], "v_m": h.v_m.iloc[0], "thickness_m": T,
                    "grade_pct": float((ore.mn_pct * L).sum() / T) if T > 0 else 0.0,
                    "density_t_m3": float((ore.density_t_m3 * L).sum() / T) if T > 0 else np.nan})
    c = pd.DataFrame(out)
    c["accumulation"] = c.thickness_m * c.grade_pct
    return c


def _sph(h, nugget, sill, rng_):
    h = np.asarray(h, float)
    g = np.where(h < rng_, nugget + (sill - nugget) * (1.5 * h / rng_ - 0.5 * (h / rng_) ** 3), sill)
    return np.where(h == 0, 0.0, g)


def fit_variogram(xy: np.ndarray, z: np.ndarray, n_lags=12) -> dict:
    d = cdist(xy, xy)
    iu = np.triu_indices(len(z), 1)
    h, g = d[iu], 0.5 * (z[:, None] - z[None, :])[iu] ** 2
    maxd = h.max() / 2
    edges = np.linspace(0, maxd, n_lags + 1)
    lag, gam, npairs = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (h > a) & (h <= b)
        if m.sum() >= 10:
            lag.append(h[m].mean()); gam.append(g[m].mean()); npairs.append(int(m.sum()))
    lag, gam = np.array(lag), np.array(gam)
    var = z.var()
    try:
        (nug, sill, r), _ = curve_fit(lambda hh, n, s, rr: _sph(hh, n, s, rr), lag, gam,
                                      p0=[0.1 * var, var, maxd / 2], bounds=([0, 1e-9, 10], [var * 2, var * 3, maxd * 2]),
                                      sigma=1 / np.sqrt(npairs))
    except Exception:
        nug, sill, r = 0.1 * var, var, maxd / 2
    return {"model": "spherical", "nugget": float(nug), "sill": float(sill), "range_m": float(r),
            "experimental": {"lag_m": lag.round(1).tolist(), "gamma": gam.round(4).tolist(), "pairs": npairs}}


def ordinary_kriging(xy, z, grid_xy, vg, max_n=24):
    nug, sill, r = vg["nugget"], vg["sill"], vg["range_m"]
    cov = lambda h: sill - _sph(h, nug, sill, r)
    D = cdist(grid_xy, xy)
    est, var = np.empty(len(grid_xy)), np.empty(len(grid_xy))
    for i in range(len(grid_xy)):
        nb = np.argsort(D[i])[:max_n]
        C = cov(cdist(xy[nb], xy[nb]))
        n = len(nb)
        A = np.ones((n + 1, n + 1)); A[:n, :n] = C; A[n, n] = 0
        b = np.ones(n + 1); b[:n] = cov(D[i, nb])
        w = np.linalg.solve(A + np.eye(n + 1) * 1e-9 * sill, b)
        est[i] = w[:n] @ z[nb]
        var[i] = sill - w[:n] @ b[:n] - w[n]
    return est, np.clip(var, 0, None)


def conditional_simulation(xy, z, grid_xy, vg, n_real=200, seed=0):
    """Exact conditioning: Zcs = Zk(data) + [Zuc - Zk(Zuc at data)], unconditional field via Cholesky."""
    rng = np.random.default_rng(seed)
    nug, sill, r = vg["nugget"], vg["sill"], vg["range_m"]
    allxy = np.vstack([grid_xy, xy])
    C = sill - _sph(cdist(allxy, allxy), nug, sill, r)
    np.fill_diagonal(C, sill)
    # symmetric square root via eigen-decomposition: robust when a node coincides with a sample
    w, V = np.linalg.eigh(C)
    L = V * np.sqrt(np.clip(w, 0, None))
    zk, _ = ordinary_kriging(xy, z, grid_xy, vg)
    # kriging weights are linear in data: precompute by kriging unit vectors would be costly;
    # instead krige each unconditional realisation's data values (same neighbourhoods).
    sims = np.empty((n_real, len(grid_xy)))
    ng = len(grid_xy)
    for k in range(n_real):
        u = L @ rng.normal(size=len(allxy))
        uk, _ = ordinary_kriging(xy, u[ng:], grid_xy, vg)
        sims[k] = zk + (u[:ng] - uk)
    return sims


def estimate(drillholes: pd.DataFrame | None = None, *, cutoff_pct: float = 10.0, spacing_u: float = 100.0,
             spacing_v: float = 80.0, block_m: float = 20.0, n_real: int = 120, seed: int = 0,
             source_info: dict | None = None) -> dict:
    """drillholes=None -> synthetic test deposit (scored against truth). Otherwise a table with the
    synthetic_drillholes() columns (e.g. from drillholes.to_plane) -> a real estimate, no truth check."""
    synthetic = drillholes is None
    truth = synthetic_truth()
    s = truth["spec"]
    if synthetic:
        drillholes = synthetic_drillholes(truth, spacing_u, spacing_v)
    clean, qa = validate_assays(drillholes)
    comp = composite_intercepts(clean, cutoff_pct)
    xy = comp[["u_m", "v_m"]].values
    if synthetic:
        u0, u1, v0, v1 = 0.0, s.strike_len_m, 0.0, s.dip_len_m
    else:
        if (comp.thickness_m > 0).sum() < 4:
            raise ValueError("fewer than 4 holes intersect ore at this cut-off; cannot estimate")
        nn = np.sort(cdist(xy, xy), 1)[:, 1]
        pad = 0.5 * float(np.median(nn))
        u0, u1 = xy[:, 0].min() - pad, xy[:, 0].max() + pad
        v0, v1 = max(0.0, xy[:, 1].min() - pad), xy[:, 1].max() + pad
        # keep the simulation tractable (<= ~2500 blocks)
        block_m = max(block_m, float(np.ceil(np.sqrt((u1 - u0) * (v1 - v0) / 2500))))
    gu = np.arange(u0 + block_m / 2, u1, block_m)
    gv = np.arange(v0 + block_m / 2, v1, block_m)
    GU, GV = np.meshgrid(gu, gv)
    gxy = np.c_[GU.ravel(), GV.ravel()]
    # real data: never report ore further than one typical hole spacing from the nearest hole
    near = np.ones(len(gxy), bool) if synthetic else cdist(gxy, xy).min(1) <= float(np.median(nn))

    vg_T = fit_variogram(xy, comp.thickness_m.values)
    vg_A = fit_variogram(xy, comp.accumulation.values)
    T_k, T_var = ordinary_kriging(xy, comp.thickness_m.values, gxy, vg_T)
    A_k, _ = ordinary_kriging(xy, comp.accumulation.values, gxy, vg_A)
    T_k = np.clip(T_k, 0, None)
    G_k = np.where(T_k > 0.3, np.clip(A_k / np.maximum(T_k, 1e-6), 0, 60), 0)
    ore_iv = clean[clean.mn_pct >= cutoff_pct]
    if ore_iv.density_t_m3.nunique() >= 2 and ore_iv.mn_pct.nunique() >= 2:
        dens_model = np.polyfit(ore_iv.mn_pct, ore_iv.density_t_m3, 1)
    else:
        dens_model = np.array([0.0, float(ore_iv.density_t_m3.mean())])
    D_k = np.polyval(dens_model, G_k)
    ore = (G_k >= cutoff_pct) & (T_k > 0.3) & near
    area = block_m * block_m
    tonnes_k = float((T_k * D_k * ore).sum() * area)
    mn_k = float((T_k * D_k * G_k / 100 * ore).sum() * area)

    # conditional simulation of thickness and grade (grade from ore intercepts only). Simulating
    # grade directly avoids the low bias of an A/T ratio built from independently simulated fields.
    sT = np.clip(conditional_simulation(xy, comp.thickness_m.values, gxy, vg_T, n_real, seed), 0, None)
    has = comp.thickness_m.values > 0
    vg_G = fit_variogram(xy[has], comp.grade_pct.values[has])
    sG = np.clip(conditional_simulation(xy[has], comp.grade_pct.values[has], gxy, vg_G, n_real, seed + 1), 0, 60)
    sD = np.polyval(dens_model, sG)
    s_ore = (sG >= cutoff_pct) & (sT > 0.3) & near
    sim_t = (sT * sD * s_ore).sum(1) * area
    sim_mn = (sT * sD * sG / 100 * s_ore).sum(1) * area

    # illustrative confidence classes from relative kriging std of thickness
    rel = np.sqrt(T_var) / max(comp.thickness_m.mean(), 1e-6)
    cls = np.where(rel < 0.35, "indicated_like", np.where(rel < 0.6, "inferred_like", "unclassified"))
    by_class = {c: float((T_k * D_k * ore * (cls == c)).sum() * area) for c in ("indicated_like", "inferred_like", "unclassified")}

    tt = truth_totals(truth, cutoff_pct)
    res = {
        "data_status": DATA_STATUS if synthetic else "USER_SUPPLIED_DRILLHOLES", "model_version": MODEL_VERSION,
        "parameters": {"cutoff_mn_pct": cutoff_pct, "drill_spacing_m": [spacing_u, spacing_v], "block_m": block_m,
                       "n_realisations": n_real, "density_model": f"rho = {dens_model[1]:.3f} + {dens_model[0]:.4f} x Mn%"},
        "deposit_geometry": ({"strike_az_deg": s.strike_az_deg, "dip_deg": s.dip_deg,
                              "strike_length_m": s.strike_len_m, "dip_extent_m": s.dip_len_m,
                              "basis": "Balaghat ore band geometry from published geology (strike ~N60E, dip ~75 NW)"}
                             if synthetic else {**(source_info or {}), "basis": "uploaded collar/survey/assay tables",
                                                "max_extrapolation_m": round(float(np.median(nn)), 1)}),
        "qa_report": qa, "n_holes": int(comp.shape[0]), "n_ore_intercepts": int((comp.thickness_m > 0).sum()),
        "variograms": {"thickness": vg_T, "accumulation": vg_A, "grade": vg_G},
        "estimate": {"ore_tonnes": tonnes_k, "contained_mn_tonnes": mn_k,
                     "mean_grade_mn_pct": mn_k / tonnes_k * 100 if tonnes_k else 0.0,
                     "mineralised_volume_m3": float((T_k * ore).sum() * area),
                     "tonnes_by_confidence_class": by_class},
        "uncertainty": {"ore_tonnes_p10_p50_p90": np.percentile(sim_t, [10, 50, 90]).tolist(),
                        "contained_mn_p10_p50_p90": np.percentile(sim_mn, [10, 50, 90]).tolist(),
                        "cv_ore_tonnes": float(sim_t.std() / sim_t.mean()),
                        "note": "thickness and grade simulated independently (simplification; ignores T-grade correlation)"},
        "validation_vs_synthetic_truth": None if not synthetic else {**{f"true_{k}": v for k, v in tt.items()},
                                          "ore_tonnes_error_pct": (tonnes_k - tt["ore_tonnes"]) / tt["ore_tonnes"] * 100,
                                          "contained_mn_error_pct": (mn_k - tt["contained_mn_tonnes"]) / tt["contained_mn_tonnes"] * 100,
                                          "truth_inside_p10_p90": bool(np.percentile(sim_t, 10) <= tt["ore_tonnes"] <= np.percentile(sim_t, 90))},
        "block_model": {"u_m": gu.tolist(), "v_m": gv.tolist(),
                        "thickness_m": T_k.reshape(GV.shape).round(2).tolist(),
                        "grade_mn_pct": G_k.reshape(GV.shape).round(1).tolist(),
                        "kriging_std_thickness": np.sqrt(T_var).reshape(GV.shape).round(2).tolist()},
        "intercepts": comp.round(3).to_dict("records"),
        "limitations": ([] if synthetic else [
                            "Single tabular ore plane assumed (no faults/folds/domains); check the fitted strike and dip",
                            "Not a JORC/NI 43-101/UNFC compliant estimate - needs a Competent Person's review"]) + [
                        "SYNTHETIC deposit - not a Bharweli resource; not JORC/NI 43-101/UNFC compliant"
                        if synthetic else "Grades from uploaded data are taken as given (check CRMs/duplicates)",
                        "Confidence classes are illustrative, based only on kriging variance"] + (
                        ["Real use needs collar/survey/assay/density data, geological domaining and QA/QC (CRMs, duplicates)"]
                        if synthetic else []),
    }
    return res


def drilling_value_of_information(spacings=((200, 160), (100, 80), (50, 40)), cutoff_pct=10.0) -> list[dict]:
    """How much does tighter drilling reduce tonnage uncertainty? (feeds the D4 agent)"""
    out = []
    for su, sv in spacings:
        r = estimate(cutoff_pct=cutoff_pct, spacing_u=su, spacing_v=sv, n_real=60)
        p10, p50, p90 = r["uncertainty"]["ore_tonnes_p10_p50_p90"]
        out.append({"spacing_m": [su, sv], "n_holes": r["n_holes"], "p50_ore_tonnes": p50,
                    "p90_p10_spread_pct": (p90 - p10) / p50 * 100,
                    "abs_error_vs_truth_pct": abs(r["validation_vs_synthetic_truth"]["ore_tonnes_error_pct"])})
    return out


if __name__ == "__main__":
    r = estimate()
    print(json.dumps({k: r[k] for k in ("data_status", "parameters", "qa_report", "n_holes", "estimate",
                                       "uncertainty", "validation_vs_synthetic_truth")}, indent=2, default=float))
    print("VOI:", json.dumps(drilling_value_of_information(), indent=1, default=float))
