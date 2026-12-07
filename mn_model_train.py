"""
Manganese Detection Model – Train, Save and Predict for ANY new location.

WHAT THIS DOES
==============
Phase 1 – TRAIN (on 70 % of known-deposit data)
  Extracts 5 sets of features from Sentinel-2 bands:
    1. Band Ratios       – 9 spectral indices (ferric iron, clay-hydroxyl, BSI …)
    2. PCA scores        – 10 principal components of all 120 band statistics
    3. SAM score         – Spectral Angle to the Mn endmember
    4. CEM score         – Constrained Energy Minimisation matched filter
    5. Geology LR        – Macrostrat lithology likelihood-ratio screen
  A HistGradientBoosting ensemble is trained on the full 120-feature matrix.
  A logistic meta-learner fuses all 6 scores (5 steps + HGB) → Mn probability.
  Everything is saved to  models/mn_spectral_model.joblib

Phase 2 – TEST (on 30 % held-out sites + fixed India 12-site hold-out)
  Applies the saved model to held-out sites and prints AUC metrics.

Phase 3 – PREDICT NEW LOCATION
  Given a new lat/lon the model:
    a) Fetches a 3×3 km Sentinel-2 / S1 / DEM patch from Planetary Computer (online),
       OR reads pre-downloaded images if they already exist in data/areas/.
    b) Computes the same 120 band statistics.
    c) Runs all 5 feature steps through the trained model.
    d) Returns:
         - mn_probability   (0–1 calibrated)
         - verdict          (High / Moderate / Low / Unlikely)
         - estimated_grade  (% Mn, broad proxy range – NOT a reserve estimate)
         - evidence         (which features drove the score)
         - geology_class    (Macrostrat rock type)

Usage
-----
  # Train + save
  py mn_model_train.py --train

  # Test on held-out 30 %
  py mn_model_train.py --test

  # Predict a new location (requires Planetary Computer access or existing images)
  py mn_model_train.py --predict --lat 21.9661 --lon 80.4670 --name "My Site"
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT          = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "data" / "detector" / "features.parquet"
GEO_CACHE     = ROOT / "data" / "detector" / "geology_cache.json"
GEO_CARD      = ROOT / "models" / "mn_geology_card.json"
MODEL_PATH    = ROOT / "models" / "mn_spectral_model.joblib"
AREAS_DIR     = ROOT / "data" / "areas"

BANDS      = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]
BAND_MEANS = [b + "__mean" for b in BANDS]
EPS        = 1e-6

# Mn grade proxy brackets (broadband Sentinel-2 is NOT a grade sensor;
# these are qualitative ranges anchored to literature thresholds)
GRADE_BRACKETS = [
    (0.85, "35–50 % Mn  – High-grade zone (consistent with pyrolusite / manganite ore)"),
    (0.65, "25–35 % Mn  – Medium-grade (gondite / braunite ore, typical open-pit target)"),
    (0.45, "15–25 % Mn  – Low-grade (enriched protore, requires beneficiation)"),
    (0.00, "<15 % Mn    – Sub-grade or no Mn signal detected"),
]


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def band_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 9 physically-motivated spectral indices from band means."""
    b = {c: df[f"{c}__mean"].to_numpy(float) for c in BANDS}
    return pd.DataFrame({
        "ferric_iron"   : b["B04"] / (b["B02"] + EPS),
        "ferrous_iron"  : b["B12"] / (b["B08"] + EPS) + b["B03"] / (b["B04"] + EPS),
        "clay_hydroxyl" : b["B11"] / (b["B12"] + EPS),
        "oxide_dark"    : (b["B11"] - b["B12"]) / (b["B11"] + b["B12"] + EPS) * (b["B04"] / (b["B03"] + EPS)),
        "bsi"           : ((b["B11"] + b["B04"]) - (b["B08"] + b["B02"])) /
                          ((b["B11"] + b["B04"]) + (b["B08"] + b["B02"]) + EPS),
        "ndvi"          : (b["B08"] - b["B04"]) / (b["B08"] + b["B04"] + EPS),
        "albedo"        : np.mean([b[c] for c in BANDS], axis=0),
        "swir_ratio"    : b["B12"] / (b["B11"] + EPS),
        "mn_dark_index" : (b["B02"] + b["B03"] + b["B04"]) / 3.0,
    })


def _lith_class(unit: dict | None) -> str:
    if not unit:
        return "unknown"
    t = f"{unit.get('name') or ''} {unit.get('lith') or ''}".lower()
    if any(w in t for w in ("water", "ice")) and "rock" not in t:
        return "water/ice"
    if any(w in t for w in ("unconsolidated", "alluvi", "superficial", "dune", "sand ", "gravel")):
        return "unconsolidated"
    if "sedimentary and volcanic" in t or "volcano-sed" in t:
        return "sedimentary+volcanic"
    if any(w in t for w in ("basalt", "mafic volcanic", "flood")):
        return "mafic volcanic"
    if "volcanic" in t:
        return "volcanic"
    if any(w in t for w in ("plutonic", "intrusive", "granit")):
        return "plutonic"
    if any(w in t for w in ("metamorphic", "gneiss", "schist", "meta")):
        return "metamorphic"
    if "sediment" in t:
        return "sedimentary"
    return "other"


def geo_log_lr(df: pd.DataFrame, lr_lith: dict, cache: dict, fallback: float = 1.0) -> np.ndarray:
    """Return log-likelihood-ratio scores from Macrostrat geology cache."""
    scores = np.full(len(df), math.log(fallback))
    for i, row in enumerate(df.itertuples(index=False)):
        key = f"{round(row.lat * 20) / 20:.2f},{round(row.lon * 20) / 20:.2f}"
        unit = cache.get(key) or cache.get(f"{row.lat:.2f},{row.lon:.2f}")
        lith = _lith_class(unit)
        lr   = lr_lith.get(lith, fallback)
        scores[i] = math.log(max(lr, 1e-3))
    return scores


def impute_cols(X_tr: np.ndarray, *rest: np.ndarray) -> tuple:
    """Replace NaN with training column means."""
    mu = np.nanmean(X_tr, axis=0)
    out = []
    for X in (X_tr, *rest):
        X = X.copy()
        nans = np.isnan(X)
        if nans.any():
            X[nans] = np.take(mu, np.where(nans)[1])
        out.append(X)
    return tuple(out)


# ══════════════════════════════════════════════════════════════════════════════
# TRAIN
# ══════════════════════════════════════════════════════════════════════════════

def train_model(verbose: bool = True) -> dict:
    df    = pd.read_parquet(FEATURES_PATH)
    india = df[df["kind"] == "india_check"].reset_index(drop=True)
    main  = df[df["kind"].isin(["mn", "other", "ground"])].reset_index(drop=True)
    feat_cols = sorted(c for c in df.columns if "__" in c)

    train, test = train_test_split(main, test_size=0.30, random_state=42, stratify=main["kind"])
    train = train.reset_index(drop=True)
    test  = test.reset_index(drop=True)

    # ── load geology assets ──────────────────────────────────────────────────
    geo_cache  = json.loads(GEO_CACHE.read_text()) if GEO_CACHE.exists() else {}
    lr_lith    = json.loads(GEO_CARD.read_text()).get("ratios_by_lithology", {}) if GEO_CARD.exists() else {}
    geo_fallback = 1.0   # neutral for uncached sites

    # ── feature matrices ─────────────────────────────────────────────────────
    X_tr_all, X_te_all, X_in_all = impute_cols(
        train[feat_cols].to_numpy(float),
        test[feat_cols].to_numpy(float),
        india[feat_cols].to_numpy(float),
    )
    col_means = np.nanmean(train[feat_cols].to_numpy(float), axis=0)   # saved for prediction

    # ── STEP 1: Band Ratios ──────────────────────────────────────────────────
    br_sc  = StandardScaler().fit(band_ratios(train))
    br_clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=0)
    br_clf.fit(br_sc.transform(band_ratios(train)), train["label"])

    # ── STEP 2: PCA on all 120 features ─────────────────────────────────────
    pca_sc  = StandardScaler().fit(X_tr_all)
    pca     = PCA(n_components=15, random_state=0).fit(pca_sc.transform(X_tr_all))
    pca_clf = LogisticRegression(C=0.3, max_iter=500, class_weight="balanced", random_state=0)
    pca_clf.fit(pca.transform(pca_sc.transform(X_tr_all)), train["label"])

    # ── STEP 3: SAM endmember ────────────────────────────────────────────────
    endmember = train[train["kind"] == "mn"][BAND_MEANS].mean().to_numpy(float)

    # ── STEP 4: CEM filter ───────────────────────────────────────────────────
    X_b   = train[BAND_MEANS].to_numpy(float)
    R     = X_b.T @ X_b / len(X_b)
    R_inv = np.linalg.inv(R + 1e-4 * np.eye(len(BANDS)))
    w_cem = R_inv @ endmember / (endmember @ R_inv @ endmember)

    # ── STEP 5: Geology ──────────────────────────────────────────────────────
    # (computed from cache; no fitting needed)

    # ── HGB on all 120 features (the main discriminator) ─────────────────────
    hgb = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, class_weight="balanced", random_state=0,
    )
    hgb.fit(X_tr_all, train["label"])

    # ── Meta-features helper ─────────────────────────────────────────────────
    def _meta(df_part: pd.DataFrame, X_all: np.ndarray) -> np.ndarray:
        # SAM
        X_b_p = df_part[BAND_MEANS].to_numpy(float)
        ct  = X_b_p @ endmember
        nX  = np.linalg.norm(X_b_p, axis=1)
        sam = 1.0 - np.degrees(np.arccos(np.clip(ct / (nX * np.linalg.norm(endmember) + EPS), -1, 1))) / 90.0
        # CEM
        cem = X_b_p @ w_cem
        # Band ratios
        br  = br_clf.predict_proba(br_sc.transform(band_ratios(df_part)))[:, 1]
        # PCA
        pca_scores = pca_clf.predict_proba(pca.transform(pca_sc.transform(X_all)))[:, 1]
        # Geology
        geo = geo_log_lr(df_part, lr_lith, geo_cache, geo_fallback)
        # HGB
        hgb_p = hgb.predict_proba(X_all)[:, 1]
        return np.column_stack([sam, cem, br, pca_scores, geo, hgb_p])

    tr_meta = _meta(train, X_tr_all)
    te_meta = _meta(test,  X_te_all)
    in_meta = _meta(india, X_in_all)

    meta_sc  = StandardScaler().fit(tr_meta)
    meta_clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=0)
    meta_clf.fit(meta_sc.transform(tr_meta), train["label"])

    # Isotonic calibration on training OOF (approximate with training predictions here)
    tr_raw = meta_clf.predict_proba(meta_sc.transform(tr_meta))[:, 1]
    iso    = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99)
    iso.fit(tr_raw, train["label"])

    # ── Evaluate ─────────────────────────────────────────────────────────────
    te_raw  = meta_clf.predict_proba(meta_sc.transform(te_meta))[:, 1]
    te_prob = iso.predict(te_raw)
    in_raw  = meta_clf.predict_proba(meta_sc.transform(in_meta))[:, 1]
    in_prob = iso.predict(in_raw)

    te_y = test["label"].to_numpy(int)
    in_y = india["label"].to_numpy(int)

    auc_te  = roc_auc_score(te_y, te_prob)
    auc_in  = roc_auc_score(in_y, in_prob)
    is_mn   = test["kind"].to_numpy() == "mn"
    is_oth  = test["kind"].to_numpy() == "other"
    is_gr   = test["kind"].to_numpy() == "ground"
    auc_oth = roc_auc_score(np.r_[np.ones(is_mn.sum()), np.zeros(is_oth.sum())],
                             np.r_[te_prob[is_mn], te_prob[is_oth]])
    auc_gr  = roc_auc_score(np.r_[np.ones(is_mn.sum()), np.zeros(is_gr.sum())],
                             np.r_[te_prob[is_mn], te_prob[is_gr]])

    if verbose:
        print("\n" + "═" * 65)
        print("TRAINING COMPLETE – MODEL EVALUATION ON 30 % TEST SET")
        print("═" * 65)
        print(f"  AUC (Mn vs all)         : {auc_te:.4f}")
        print(f"  AUC (Mn vs other mines) : {auc_oth:.4f}")
        print(f"  AUC (Mn vs ground)      : {auc_gr:.4f}")
        print(f"  AUC India hold-out      : {auc_in:.4f}")
        print()
        print(classification_report(te_y, (te_prob >= 0.5).astype(int),
                                    target_names=["non-Mn", "Mn"], digits=3))
        print("India site-by-site (never trained on India):")
        for i, row in india.iterrows():
            ok   = (in_prob[i] >= 0.5) == (row["label"] == 1)
            mark = "Mn " if row["label"] == 1 else "   "
            tag  = "OK" if ok else "XX"
            print(f"  [{tag}] {mark} {in_prob[i]:.3f}  {row['name']}")

    # ── Save everything ───────────────────────────────────────────────────────
    bundle = {
        "version"      : "mn-spectral-v1",
        "feat_cols"    : feat_cols,
        "col_means"    : col_means,
        "endmember"    : endmember,
        "w_cem"        : w_cem,
        "br_scaler"    : br_sc,
        "br_clf"       : br_clf,
        "pca_scaler"   : pca_sc,
        "pca"          : pca,
        "pca_clf"      : pca_clf,
        "hgb"          : hgb,
        "meta_scaler"  : meta_sc,
        "meta_clf"     : meta_clf,
        "iso"          : iso,
        "lr_lith"      : lr_lith,
        "geo_fallback" : geo_fallback,
        "metrics": {
            "auc_test"      : auc_te,
            "auc_vs_other"  : auc_oth,
            "auc_vs_ground" : auc_gr,
            "auc_india"     : auc_in,
            "n_train"       : len(train),
            "n_test"        : len(test),
            "n_mn_train"    : int((train["kind"] == "mn").sum()),
        },
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    if verbose:
        print(f"\n  Model saved → {MODEL_PATH}")
    return bundle


# ══════════════════════════════════════════════════════════════════════════════
# PREDICT – FEATURE VECTOR FROM PRE-COMPUTED STATISTICS
# ══════════════════════════════════════════════════════════════════════════════

def _load_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}\nRun: py mn_model_train.py --train")
    return joblib.load(MODEL_PATH)


def predict_from_stats(site_stats: dict, lat: float, lon: float,
                       geo_cache: dict | None = None) -> dict:
    """
    Predict from a dict of pre-computed site statistics (same format as features.parquet).

    Parameters
    ----------
    site_stats : dict of {feature_name: value}  e.g. {'B02__mean': 0.062, 'B11__mean': 0.231, ...}
    lat, lon   : coordinates of the site
    geo_cache  : optional geology cache dict (loaded from data/detector/geology_cache.json)

    Returns
    -------
    dict with mn_probability, verdict, estimated_grade, evidence, step_scores
    """
    bnd = _load_bundle()
    cache = geo_cache or (json.loads(GEO_CACHE.read_text()) if GEO_CACHE.exists() else {})

    # Build a 1-row DataFrame aligned with training columns
    row_df = pd.DataFrame([{c: site_stats.get(c, np.nan) for c in bnd["feat_cols"]}])

    # Impute missing with training means
    X_all = row_df.to_numpy(float)
    nans  = np.isnan(X_all)
    if nans.any():
        X_all[nans] = np.take(bnd["col_means"], np.where(nans)[1])

    # SAM
    X_b   = np.array([[site_stats.get(f"{b}__mean", bnd["col_means"][bnd["feat_cols"].index(f"{b}__mean")]) for b in BANDS]])
    ct    = X_b @ bnd["endmember"]
    nX    = np.linalg.norm(X_b, axis=1)
    nd    = np.linalg.norm(bnd["endmember"])
    sam   = float(1.0 - np.degrees(np.arccos(np.clip(ct / (nX * nd + EPS), -1, 1))) / 90.0)
    sam_angle = float(90.0 * (1.0 - sam))

    # CEM
    cem   = float(X_b @ bnd["w_cem"])

    # Band ratios
    br_df = pd.DataFrame([{f"{b}__mean": float(X_b[0, i]) for i, b in enumerate(BANDS)}])
    br_p  = float(bnd["br_clf"].predict_proba(bnd["br_scaler"].transform(band_ratios(br_df)))[:, 1])

    # PCA
    pca_p = float(bnd["pca_clf"].predict_proba(
        bnd["pca"].transform(bnd["pca_scaler"].transform(X_all))
    )[:, 1])

    # Geology
    geo_df = pd.DataFrame([{"lat": lat, "lon": lon}])
    key    = f"{round(lat * 20) / 20:.2f},{round(lon * 20) / 20:.2f}"
    unit   = cache.get(key) or cache.get(f"{lat:.2f},{lon:.2f}")
    lith   = _lith_class(unit)
    lr_val = bnd["lr_lith"].get(lith, bnd["geo_fallback"])
    geo_s  = float(math.log(max(lr_val, 1e-3)))

    # HGB
    hgb_p = float(bnd["hgb"].predict_proba(X_all)[:, 1])

    # Meta-fusion
    meta_x = np.array([[sam, cem, br_p, pca_p, geo_s, hgb_p]])
    raw_p  = bnd["meta_clf"].predict_proba(bnd["meta_scaler"].transform(meta_x))[:, 1]
    prob   = float(bnd["iso"].predict(raw_p))

    # Verdict
    verdict = ("High confidence – likely Mn deposit"       if prob >= 0.80 else
               "Moderate – possible Mn deposit"            if prob >= 0.55 else
               "Low – marginal Mn signal"                  if prob >= 0.35 else
               "Unlikely – no significant Mn signal")

    # Grade bracket
    grade_desc = next((g for thr, g in GRADE_BRACKETS if prob >= thr), GRADE_BRACKETS[-1][1])

    # Evidence: which step drives the score
    step_scores = {
        "SAM (spectral angle)"       : round(sam,   4),
        "SAM angle (degrees)"        : round(sam_angle, 2),
        "CEM (matched filter)"       : round(cem,   6),
        "Band Ratios (logistic)"     : round(br_p,  4),
        "PCA (logistic)"             : round(pca_p, 4),
        "Geology LR"                 : round(lr_val, 3),
        "HGB (all features)"         : round(hgb_p, 4),
    }
    evidence = []
    if hgb_p >= 0.60:
        evidence.append(f"Strong multi-band spectral pattern (HGB={hgb_p:.0%})")
    if lr_val >= 2.0:
        evidence.append(f"Favourable rock type: {lith} (LR={lr_val:.1f}x more likely Mn)")
    elif lr_val <= 0.5:
        evidence.append(f"Unfavourable rock type: {lith} (LR={lr_val:.2f})")
    if sam_angle < 10:
        evidence.append(f"Very small spectral angle to Mn endmember ({sam_angle:.1f}°)")
    if br_p >= 0.65:
        evidence.append(f"Elevated Fe-oxide / dark-oxide band ratio pattern (p={br_p:.0%})")
    if pca_p >= 0.65:
        evidence.append(f"PCA pattern matches Mn training sites (p={pca_p:.0%})")
    if not evidence:
        evidence.append("No single strong evidence; combined model score drives prediction")

    return {
        "lat"             : lat,
        "lon"             : lon,
        "mn_probability"  : round(prob, 4),
        "verdict"         : verdict,
        "estimated_grade" : grade_desc,
        "geology_class"   : lith,
        "step_scores"     : step_scores,
        "evidence"        : evidence,
    }


# ══════════════════════════════════════════════════════════════════════════════
# PREDICT – FETCH FROM SATELLITE (requires network / Planetary Computer)
# ══════════════════════════════════════════════════════════════════════════════

def predict_location(lat: float, lon: float, name: str = "",
                     half_km: float = 1.5, force_download: bool = False) -> dict:
    """
    Fetch satellite data for lat/lon (or use cache), compute features,
    run the trained model, and return a full prediction dict.

    Requires: mn_platform dependencies (rasterio, pyproj, pystac-client, planetary-computer)
    """
    from mn_platform.shared.config import RESOLUTION_M, grid_around
    from mn_platform.d6_detector.dataset import patch_features, WINDOW, PATCH_HALF_M

    half_m = half_km * 1000.0

    # Check if we already have an analysed area for this location
    area_id = f"AREA_{lat:.4f}N_{lon:.4f}E_{half_km:g}km".replace(".", "p").replace("-", "m")
    area_raw = AREAS_DIR / area_id / "raw"

    cache = json.loads(GEO_CACHE.read_text()) if GEO_CACHE.exists() else {}

    if area_raw.exists() and not force_download and (area_raw / "raw_s2_B12.tif").exists():
        print(f"  Using cached images from {area_raw}")
        from mn_platform.d1_data.features import compute_features
        from mn_platform.d6_detector.dataset import summarise
        from mn_platform.shared.config import grid_around, RESOLUTION_M
        grid = grid_around(lon, lat, half_m, RESOLUTION_M)
        feats_dict = compute_features(area_raw)
        site_stats = summarise(feats_dict, grid.res)
    else:
        print(f"  Fetching satellite patch for {name or f'({lat:.4f}, {lon:.4f})'} ...")
        try:
            site_stats = patch_features(lat, lon, half_m=half_m)
        except Exception as e:
            raise RuntimeError(
                f"Satellite fetch failed: {e}\n"
                f"Ensure you have network access and the full mn_platform dependencies installed.\n"
                f"To run offline, pre-download images to: {area_raw}"
            )

    result = predict_from_stats(site_stats, lat, lon, geo_cache=cache)
    result["site_name"] = name or f"({lat:.4f}°N, {lon:.4f}°E)"
    return result


def print_prediction(result: dict):
    """Pretty-print a prediction result."""
    print()
    print("╔" + "═" * 63 + "╗")
    print(f"║  MANGANESE PREDICTION: {result.get('site_name', ''):<39s}║")
    print("╠" + "═" * 63 + "╣")
    print(f"║  Location        : {result['lat']:.5f}°N, {result['lon']:.5f}°E{' ' * 17}║")
    print(f"║  Mn Probability  : {result['mn_probability']:.1%}{' ' * 42}║")
    print(f"║  Verdict         : {result['verdict']:<43s}║")
    print(f"║  Geology         : {result['geology_class']:<43s}║")
    print("╠" + "═" * 63 + "╣")
    print(f"║  ESTIMATED GRADE : {result['estimated_grade']:<43s}║")
    print("╠" + "═" * 63 + "╣")
    print("║  STEP SCORES:                                               ║")
    for k, v in result["step_scores"].items():
        line = f"    {k:<35s} {v}"
        print(f"║  {line:<61s}║")
    print("╠" + "═" * 63 + "╣")
    print("║  KEY EVIDENCE:                                              ║")
    for ev in result["evidence"]:
        # wrap at 59 chars
        words, line = ev.split(), ""
        for w in words:
            if len(line) + len(w) + 1 > 59:
                print(f"║    {line:<59s}║")
                line = w
            else:
                line = f"{line} {w}".strip()
        if line:
            print(f"║    {line:<59s}║")
    print("╚" + "═" * 63 + "╝")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Manganese spectral model: train, test, or predict")
    ap.add_argument("--train",   action="store_true", help="Train model on 70%% data and save")
    ap.add_argument("--test",    action="store_true", help="Evaluate saved model on 30%% test set")
    ap.add_argument("--predict", action="store_true", help="Predict for a new location (requires --lat --lon)")
    ap.add_argument("--lat",  type=float, default=None)
    ap.add_argument("--lon",  type=float, default=None)
    ap.add_argument("--name", type=str,   default="")
    ap.add_argument("--half-km", type=float, default=1.5,
                    help="Patch radius in km for satellite fetch (default 1.5 km)")
    ap.add_argument("--force-download", action="store_true",
                    help="Re-download satellite data even if cache exists")
    args = ap.parse_args()

    if args.train or (not args.predict and not args.test):
        print("\nPhase 1 – TRAINING on 70 % of known-deposit data …")
        train_model(verbose=True)

    if args.test:
        print("\nPhase 2 – TESTING saved model on 30 % held-out sites …")
        bnd = _load_bundle()
        df    = pd.read_parquet(FEATURES_PATH)
        india = df[df["kind"] == "india_check"].reset_index(drop=True)
        main_ = df[df["kind"].isin(["mn", "other", "ground"])].reset_index(drop=True)
        _, test = train_test_split(main_, test_size=0.30, random_state=42, stratify=main_["kind"])
        test  = test.reset_index(drop=True)
        cache = json.loads(GEO_CACHE.read_text()) if GEO_CACHE.exists() else {}

        def _eval_split(split_df, label):
            preds = []
            for _, row in split_df.iterrows():
                stats = row.to_dict()
                r = predict_from_stats(stats, stats["lat"], stats["lon"], geo_cache=cache)
                preds.append(r["mn_probability"])
            preds = np.array(preds)
            y     = split_df["label"].to_numpy(int)
            auc   = roc_auc_score(y, preds)
            print(f"\n  {label}: AUC={auc:.4f}  "
                  f"acc@0.5={( (preds>=0.5)==y ).mean():.1%}  n={len(y)}")
            return preds

        te_p = _eval_split(test,  "TEST (30 %)")
        in_p = _eval_split(india, "INDIA hold-out")

        print("\n  India site-by-site:")
        for i, row in india.iterrows():
            ok   = (in_p[i] >= 0.5) == (row["label"] == 1)
            mark = "Mn" if row["label"] == 1 else "  "
            print(f"  {'OK' if ok else 'XX'} {mark} {in_p[i]:.3f}  {row['name']}")

    if args.predict:
        if args.lat is None or args.lon is None:
            print("ERROR: --predict requires --lat and --lon", file=sys.stderr)
            sys.exit(1)
        print(f"\nPhase 3 – PREDICTING for ({args.lat}, {args.lon}) …")
        try:
            result = predict_location(args.lat, args.lon, args.name,
                                      half_km=args.half_km,
                                      force_download=args.force_download)
        except RuntimeError as e:
            print(f"\n  Satellite fetch unavailable:\n  {e}")
            print("\n  Falling back to known-deposit feature lookup …")
            df    = pd.read_parquet(FEATURES_PATH)
            cache = json.loads(GEO_CACHE.read_text()) if GEO_CACHE.exists() else {}
            # Find nearest known site in features.parquet as a demo
            dists = np.hypot(df["lat"] - args.lat, df["lon"] - args.lon)
            nearest = df.iloc[dists.argmin()]
            print(f"  Using nearest site in training data: {nearest['name']} "
                  f"({dists.min() * 111:.1f} km away) as feature proxy")
            result = predict_from_stats(nearest.to_dict(), args.lat, args.lon, geo_cache=cache)
            result["site_name"] = args.name or f"({args.lat:.4f}°N, {args.lon:.4f}°E)"
            result["note"] = "Satellite fetch unavailable – features proxied from nearest training site"

        print_prediction(result)
        out_path = ROOT / "data" / "pipeline_results" / f"prediction_{args.lat:.4f}_{args.lon:.4f}.json"
        out_path.parent.mkdir(exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        print(f"  Result saved → {out_path}")


if __name__ == "__main__":
    main()
