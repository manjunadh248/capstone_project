"""Developer 2 - explainable manganese prospectivity mapping (positive-unlabelled learning).

Labels
  Positives : pixels inside OSM-mapped manganese workings (MOIL Bharveli/Balaghat mine + a second
              mapped quarry 1.5 km east). These are the ONLY openly verifiable occurrence locations.
  Background: random pixels > 1 km from any working. They are UNLABELLED, not verified barren
              (positive-unlabelled setting) - scores are therefore relative rankings.

Leakage risk & mitigation
  Mined ground (dumps, pits, plant) has a distinctive surface signature. A model on all features may
  learn "mine-like surface" instead of "favourable geology". We therefore train two feature sets:
    * surface_analogue : all optical + SAR + terrain + structure features
    * geologic_setting : terrain + DEM-structure only (no optical/SAR surface reflectance)
  and report both. The combined map is the mean of their percentile ranks.

Validation
  Leave-one-working-out spatial CV: train without one working, then measure the percentile rank
  of its pixels among all AOI pixels, plus AUC vs background from distant spatial blocks.

Score semantics: "relative prospectivity percentile (0-1), uncalibrated, PU-trained".
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import shap
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ..shared.config import (DATASET_VERSION, MODELS, STUDY_AREA_ID, TABLES, VECTORS, analysis_grid)
from ..shared.rasterio_io import write_layer

warnings.filterwarnings("ignore")
MODEL_VERSION = "d2-pu-ensemble-v2-no-abs-elevation"
SCORE_SEMANTICS = "relative prospectivity percentile (0-1); uncalibrated; positive-unlabelled training"

# Absolute elevation is deliberately NOT a model input (v2): it encodes where the Bharweli mine happens to sit
# (site-specific, not geological) and was the 2nd-3rd strongest driver in v1, which blocked transfer to other
# areas. Relative terrain (slope, TPI, roughness) is kept.
TERRAIN = ["slope_deg", "tpi_m", "roughness_m"]
STRUCTURE = ["lineament_density", "ene_lineament_density"]
TERRAIN_STRUCT = TERRAIN + STRUCTURE
OPTICAL = ["B02", "B03", "B04", "B05", "B08", "B11", "B12", "ndvi", "albedo", "ferric_iron",
           "ferrous_iron", "clay_hydroxyl", "oxide_dark_index", "bsi"]
SAR = ["vv_db", "vh_db", "vh_vv_db", "sar_texture"]
FEATURE_SETS = {"surface_analogue": OPTICAL + SAR + TERRAIN_STRUCT, "geologic_setting": TERRAIN_STRUCT}
MODALITY = {**{f: "optical" for f in OPTICAL}, **{f: "sar" for f in SAR},
            **{f: "terrain" for f in TERRAIN}, **{f: "structure" for f in STRUCTURE}}


def _models(seed):
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")),
        "rf": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=seed),
        "xgb": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, reg_lambda=2.0, eval_metric="logloss",
                             n_jobs=-1, random_state=seed),
    }


def load_table() -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_parquet(TABLES / "feature_table.parquet")
    way_cols = [c for c in df.columns if c.startswith("in_osm_way_")]
    df["positive"] = df[way_cols].any(axis=1)
    df["working_id"] = None
    for c in way_cols:
        df.loc[df[c], "working_id"] = c.replace("in_osm_way_", "OSM_")
    # distance from any working (for background exclusion)
    g = analysis_grid()
    pos = np.zeros((g.height, g.width), bool)
    pos[df.row[df.positive], df.col[df.positive]] = True
    dist = ndi.distance_transform_edt(~pos) * g.res
    df["dist_to_working_m"] = dist[df.row, df.col]
    # 1 km spatial blocks for background CV
    df["block"] = ((df.x - g.min_x) // 1000).astype(int).astype(str) + "_" + ((df.y - g.min_y) // 1000).astype(int).astype(str)
    return df.dropna(subset=FEATURE_SETS["surface_analogue"]).reset_index(drop=True), way_cols


def _sample(df, rng, n_bg=4000, exclude_working=None):
    pos = df[df.positive & (df.working_id != exclude_working)]
    bg_pool = df[(~df.positive) & (df.dist_to_working_m > 1000)]
    bg = bg_pool.sample(n=min(n_bg, len(bg_pool)), random_state=int(rng.integers(1e9)))
    tr = pd.concat([pos, bg])
    return tr, tr.positive.astype(int).values


def _pct_rank(a):
    order = a.argsort().argsort()
    return order / (len(a) - 1)


def spatial_validation(df, feats, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for wid in sorted(df.working_id.dropna().unique()):
        # background blocks held out together with the working
        blocks = df.block.unique()
        held_blocks = set(rng.choice(blocks, size=len(blocks) // 5, replace=False))
        train_df = df[~df.block.isin(held_blocks) | df.positive]
        tr, y = _sample(train_df, rng, exclude_working=wid)
        tr = tr[tr.working_id != wid] if wid else tr
        y = tr.positive.astype(int).values
        test_pos = df[df.working_id == wid]
        test_bg = df[df.block.isin(held_blocks) & ~df.positive & (df.dist_to_working_m > 1000)]
        res = {}
        for name, m in _models(seed).items():
            m.fit(tr[feats].values, y)
            s_all = m.predict_proba(df[feats].values)[:, 1]
            pct = _pct_rank(s_all)
            s_pos = m.predict_proba(test_pos[feats].values)[:, 1]
            s_bg = m.predict_proba(test_bg[feats].values)[:, 1]
            res[name] = {
                "heldout_working_mean_percentile": float(pct[test_pos.index].mean()),
                "heldout_working_frac_in_top10pct": float((pct[test_pos.index] >= 0.9).mean()),
                "auc_vs_heldout_blocks": float(roc_auc_score(np.r_[np.ones(len(s_pos)), np.zeros(len(s_bg))],
                                                             np.r_[s_pos, s_bg])),
            }
        out[wid] = res
    return out


def fit_ensemble(df, feats, n_bags=5, seed=0):
    """Bagged over background resamples and model types -> mean score and spread (uncertainty)."""
    rng = np.random.default_rng(seed)
    preds, fitted = [], []
    X_all = df[feats].values
    for b in range(n_bags):
        tr, y = _sample(df, rng)
        for name, m in _models(seed + b).items():
            m.fit(tr[feats].values, y)
            preds.append(_pct_rank(m.predict_proba(X_all)[:, 1]))
            fitted.append((name, m))
    P = np.vstack(preds)
    return P.mean(0), P.std(0), fitted


def shap_for(fitted, df, feats, idx, max_rows=4000):
    xgbs = [m for n, m in fitted if n == "xgb"]
    expl = shap.TreeExplainer(xgbs[0])
    sub = df.loc[idx, feats]
    if len(sub) > max_rows:
        sub = sub.sample(max_rows, random_state=0)
    sv = expl.shap_values(sub.values)
    return pd.DataFrame(sv, columns=feats, index=sub.index)


def extract_targets(df, score, unc, top_q=0.97, min_px=6, exclude_m=250):
    from pyproj import Transformer
    from rasterio.features import shapes
    from shapely.geometry import mapping, shape
    from shapely.ops import transform, unary_union
    g = analysis_grid()
    S = np.full((g.height, g.width), np.nan, np.float32)
    S[df.row, df.col] = score
    D = np.full((g.height, g.width), np.inf)
    D[df.row, df.col] = df.dist_to_working_m
    thr = np.nanquantile(score, top_q)
    hot = (S >= thr) & (D > exclude_m)
    lab, n = ndi.label(hot, structure=np.ones((3, 3)))
    to_wgs = Transformer.from_crs("EPSG:32644", "EPSG:4326", always_xy=True).transform
    U = np.full_like(S, np.nan)
    U[df.row, df.col] = unc
    targets = []
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < min_px:
            continue
        geom = unary_union([shape(s) for s, v in shapes(m.astype("uint8"), mask=m, transform=g.transform) if v == 1])
        c = transform(to_wgs, geom.centroid)
        targets.append({"mask": m, "geometry": mapping(transform(to_wgs, geom)), "centroid": [c.x, c.y],
                        "area_ha": float(m.sum() * g.res ** 2 / 1e4), "score": float(np.nanmean(S[m])),
                        "score_max": float(np.nanmax(S[m])), "uncertainty": float(np.nanmean(U[m])),
                        "dist_to_known_working_m": float(np.nanmin(D[m]))})
    targets.sort(key=lambda t: -t["score"])
    return targets[:15], thr


def main():
    df, _ = load_table()
    print(f"{len(df):,} pixels; positives={int(df.positive.sum())} in {df.working_id.nunique()} workings")
    g = analysis_grid()
    results = {"validation": {}, "feature_sets": FEATURE_SETS}
    maps, uncs, fitted_sets = {}, {}, {}
    for fs, feats in FEATURE_SETS.items():
        print(f"== {fs} ({len(feats)} features)")
        results["validation"][fs] = v = spatial_validation(df, feats)
        for wid, r in v.items():
            for mname, met in r.items():
                print(f"  hold-out {wid:14s} {mname:6s} pct={met['heldout_working_mean_percentile']:.3f} "
                      f"top10%={met['heldout_working_frac_in_top10pct']:.2f} AUC={met['auc_vs_heldout_blocks']:.3f}")
        maps[fs], uncs[fs], fitted_sets[fs] = fit_ensemble(df, feats)

    combined = (maps["surface_analogue"] + maps["geologic_setting"]) / 2
    combined_unc = np.sqrt((uncs["surface_analogue"] ** 2 + uncs["geologic_setting"] ** 2) / 2
                           + ((maps["surface_analogue"] - maps["geologic_setting"]) / 2) ** 2)
    for name, arr in [("prospectivity_combined", combined), ("prospectivity_surface_analogue", maps["surface_analogue"]),
                      ("prospectivity_geologic_setting", maps["geologic_setting"]), ("prospectivity_uncertainty", combined_unc)]:
        R = np.full((g.height, g.width), np.nan, np.float32)
        R[df.row, df.col] = arr
        write_layer(name, R, units="percentile 0-1", description=SCORE_SEMANTICS)

    # global explanations (mean |SHAP| over all pixels sample)
    explain = {}
    for fs, feats in FEATURE_SETS.items():
        sv = shap_for(fitted_sets[fs], df, feats, df.index)
        imp = sv.abs().mean().sort_values(ascending=False)
        mod = imp.groupby(lambda f: MODALITY[f]).sum()
        explain[fs] = {"mean_abs_shap": imp.round(5).to_dict(),
                       "modality_share": (mod / mod.sum()).round(3).to_dict()}
    results["global_explanations"] = explain

    targets, thr = extract_targets(df, combined, combined_unc)
    feats_all = FEATURE_SETS["surface_analogue"]
    feats_geo = FEATURE_SETS["geologic_setting"]
    features_geojson = []
    for i, t in enumerate(targets, 1):
        tid = f"TGT_{i:03d}"
        idx = df.index[t["mask"][df.row, df.col]]
        sv_a = shap_for(fitted_sets["surface_analogue"], df, feats_all, idx).mean().sort_values()
        sv_g = shap_for(fitted_sets["geologic_setting"], df, feats_geo, idx).mean().sort_values()
        both = pd.concat([sv_a, sv_g]).groupby(level=0).sum()   # same feature can appear in both sets
        local = df.loc[idx]
        t.update({"target_id": tid,
                  "surface_analogue_score": float(maps["surface_analogue"][idx].mean()),
                  "geologic_setting_score": float(maps["geologic_setting"][idx].mean()),
                  "top_positive_drivers": [{"feature": f, "shap": round(float(v), 4), "modality": MODALITY[f]}
                                           for f, v in both.sort_values(ascending=False).head(5).items()],
                  "top_negative_drivers": [{"feature": f, "shap": round(float(v), 4), "modality": MODALITY[f]}
                                           for f, v in both.sort_values().head(3).items()],
                  "feature_means": local[feats_all].mean().round(4).to_dict()})
        props = {k: v for k, v in t.items() if k not in ("mask", "geometry")}
        props.update({"study_area_id": STUDY_AREA_ID, "model_version": MODEL_VERSION,
                      "dataset_version": DATASET_VERSION, "score_semantics": SCORE_SEMANTICS,
                      "priority": "high" if i <= 3 else "medium" if i <= 8 else "low",
                      "model_confidence": "low (spatial validation weak)", "evidence_ids": []})
        features_geojson.append({"type": "Feature", "geometry": t["geometry"], "properties": props})
    (VECTORS / "prospectivity_targets.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features_geojson}, indent=1))

    best = {fs: max(np.mean([r[m]["auc_vs_heldout_blocks"] for r in v.values()]) for m in ("logreg", "rf", "xgb"))
            for fs, v in results["validation"].items()}
    verdict = ("VALIDATED" if min(best.values()) >= 0.8 else
               "WEAK - does not generalise reliably between known workings; use as exploratory ranking only")
    card = {"validation_verdict": verdict, "best_mean_heldout_auc": best,
            "model_version": MODEL_VERSION, "dataset_version": DATASET_VERSION, "study_area_id": STUDY_AREA_ID,
            "created_at": datetime.now(timezone.utc).isoformat(), "score_semantics": SCORE_SEMANTICS,
            "training": {"positives": int(df.positive.sum()), "positive_source": "OSM landuse=quarry manganese workings",
                         "background": "random unlabelled pixels > 1 km from workings, 4000 per bag, 5 bags x 3 models"},
            "target_threshold_percentile_score": float(thr), **results,
            "limitations": ["Only 2 openly verifiable occurrence polygons -> validation has 2 folds, high variance",
                            "Positives are mined surfaces: surface_analogue model partly detects mining disturbance",
                            "No lithology/fault/geochemistry/geophysics inputs (not publicly available)",
                            "A high score is NOT evidence that manganese is present underground"]}
    (MODELS / "prospectivity_model_card.json").write_text(json.dumps(card, indent=2))
    joblib.dump({fs: f for fs, f in fitted_sets.items()}, MODELS / "prospectivity_ensemble.joblib", compress=3)
    parts_dir = MODELS / "prospectivity_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for fs, lst in fitted_sets.items():
        for i, (nm, m) in enumerate(lst):
            joblib.dump((nm, m), parts_dir / f"{fs}__{i:02d}__{nm}.joblib", compress=3)
    print("Validation verdict:", verdict, best)
    print(f"Targets: {len(targets)}  (threshold score {thr:.3f})")
    for t in targets[:8]:
        print(f"  {t['target_id']} score={t['score']:.3f} unc={t['uncertainty']:.3f} area={t['area_ha']:.1f} ha "
              f"centroid={t['centroid'][1]:.4f},{t['centroid'][0]:.4f} dist={t['dist_to_known_working_m']:.0f} m "
              f"drivers={[d['feature'] for d in t['top_positive_drivers'][:3]]}")
    for fs, e in explain.items():
        print(fs, "modality share", e["modality_share"])


if __name__ == "__main__":
    main()
