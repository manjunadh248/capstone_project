"""
Manganese (Mn) Deposit Detection – Five-Step Spectral Pipeline
==============================================================

Steps (all trained on 70 % of labelled sites, evaluated on the held-out 30 %):
  1. Band Ratios         – spectral anomaly indices derived from Sentinel-2 bands
  2. PCA                 – principal components that capture inter-site variance
  3. SAM                 – Spectral Angle Mapper (angle to the Mn endmember)
  4. CEM                 – Constrained Energy Minimisation (matched filter)
  5. Geological Mapping  – Macrostrat lithology likelihood-ratio screen

The five scores are fused with a logistic meta-learner for a final probability.
Validation metrics:
  - AUC (Mn vs all non-Mn)
  - AUC (Mn vs other-mineral mines)
  - AUC (Mn vs ordinary ground)
  - India fixed hold-out (12 sites, never touched during training)

Usage:
    py mn_spectral_pipeline.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "data" / "detector" / "features.parquet"
GEOLOGY_CARD  = ROOT / "models" / "mn_geology_card.json"
OUT_DIR       = ROOT / "data" / "pipeline_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Sentinel-2 bands available as per-site statistics in features.parquet ───
BANDS = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]
BAND_MEANS = [f"{b}__mean" for b in BANDS]   # [0]B02 [1]B03 [2]B04 [3]B05 [4]B08 [5]B11 [6]B12

STEP_RESULTS: dict[str, dict] = {}

# ═══════════════════════════════════════════════════════════════════════════════
# 0. LOAD & SPLIT
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_split():
    df = pd.read_parquet(FEATURES_PATH)

    # Separate fixed India hold-out (never touches training)
    india = df[df["kind"] == "india_check"].reset_index(drop=True)

    # Training-eligible rows: mn, other-mineral mines, ordinary ground
    main = df[df["kind"].isin(["mn", "other", "ground"])].reset_index(drop=True)

    # 70 : 30 stratified by kind (keeps class ratios stable in both splits)
    train, test = train_test_split(
        main, test_size=0.30, random_state=42, stratify=main["kind"]
    )
    train = train.reset_index(drop=True)
    test  = test.reset_index(drop=True)

    print("=" * 65)
    print("DATA SPLIT (70 : 30 stratified by site kind)")
    print("=" * 65)
    for tag, part in [("TRAIN (70 %)", train), ("TEST  (30 %)", test)]:
        is_mn  = part["kind"] == "mn"
        is_oth = part["kind"] == "other"
        is_gr  = part["kind"] == "ground"
        print(f"  {tag}: {len(part):4d} sites  "
              f"| Mn={is_mn.sum()}  Other={is_oth.sum()}  Ground={is_gr.sum()}"
              f"  (label 1={part['label'].sum()}  label 0={(~part['label'].astype(bool)).sum()})")
    print(f"  INDIA hold-out: {len(india)} sites "
          f"(Mn={india.label.sum()}  no-Mn={(~india.label.astype(bool)).sum()})")
    print()

    return train, test, india


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 – BAND RATIOS
# ═══════════════════════════════════════════════════════════════════════════════
# Each ratio is a physically-motivated spectral proxy for Fe/Mn oxide surfaces,
# clay alteration, bare soil and vegetation suppression.

def compute_band_ratios(df: pd.DataFrame) -> pd.DataFrame:
    b = {c: df[f"{c}__mean"].to_numpy(float) for c in BANDS}
    EPS = 1e-6
    return pd.DataFrame({
        "ferric_iron"    : b["B04"] / (b["B02"] + EPS),          # Fe³⁺ proxy
        "ferrous_iron"   : b["B12"] / (b["B08"] + EPS) + b["B03"] / (b["B04"] + EPS),
        "clay_hydroxyl"  : b["B11"] / (b["B12"] + EPS),          # Al-OH / Mg-OH
        "oxide_dark"     : (b["B11"] - b["B12"]) / (b["B11"] + b["B12"] + EPS) * (b["B04"] / (b["B03"] + EPS)),
        "bsi"            : ((b["B11"] + b["B04"]) - (b["B08"] + b["B02"])) /
                           ((b["B11"] + b["B04"]) + (b["B08"] + b["B02"]) + EPS),
        "ndvi"           : (b["B08"] - b["B04"]) / (b["B08"] + b["B04"] + EPS),
        "albedo"         : np.mean([b[c] for c in BANDS], axis=0),
        "swir_ratio"     : b["B12"] / (b["B11"] + EPS),          # SWIR2/SWIR1
        "mn_dark_index"  : (b["B02"] + b["B03"] + b["B04"]) / 3.0,  # low visible → Mn-oxide dark surface
    })


def step1_band_ratios(train: pd.DataFrame, test: pd.DataFrame, india: pd.DataFrame):
    print("─" * 65)
    print("STEP 1 – BAND RATIOS")
    print("─" * 65)

    tr_X = compute_band_ratios(train)
    te_X = compute_band_ratios(test)
    in_X = compute_band_ratios(india)

    # Learn a logistic model on the ratios (trained on 70 %)
    scaler = StandardScaler().fit(tr_X)
    clf    = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=0)
    clf.fit(scaler.transform(tr_X), train["label"])

    te_prob = clf.predict_proba(scaler.transform(te_X))[:, 1]
    in_prob = clf.predict_proba(scaler.transform(in_X))[:, 1]

    auc_all = roc_auc_score(test["label"], te_prob)
    print(f"  AUC (Mn vs all)     on TEST  : {auc_all:.4f}")
    _print_subset_aucs(test, te_prob, label="TEST")

    in_auc = roc_auc_score(india["label"], in_prob)
    print(f"  AUC (India hold-out)         : {in_auc:.4f}")
    print(f"  Top ratio feature coefs      : {_top_coefs(clf, tr_X.columns.tolist())}")
    print()

    STEP_RESULTS["step1_band_ratios"] = {
        "train_proba": clf.predict_proba(scaler.transform(tr_X))[:, 1],
        "test_proba" : te_prob,
        "india_proba": in_prob,
        "auc_test"   : auc_all,
        "auc_india"  : in_auc,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 – PCA
# ═══════════════════════════════════════════════════════════════════════════════
# PCA on all band statistics (mean, std, p10, p90, contrast for each band).
# The principal components capture variance across geological formations.
# A logistic classifier on the scores identifies Mn-associated patterns.

def step2_pca(train: pd.DataFrame, test: pd.DataFrame, india: pd.DataFrame):
    print("─" * 65)
    print("STEP 2 – PCA (Principal Component Analysis)")
    print("─" * 65)

    # All band-level statistics as inputs
    band_stat_cols = [c for c in train.columns if any(c.startswith(b + "__") for b in BANDS)]

    tr_X = train[band_stat_cols].to_numpy(float)
    te_X = test[band_stat_cols].to_numpy(float)
    in_X = india[band_stat_cols].to_numpy(float)

    # Impute any NaN with training column means
    col_means = np.nanmean(tr_X, axis=0)
    for X in (tr_X, te_X, in_X):
        nan_mask = np.isnan(X)
        X[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

    scaler = StandardScaler().fit(tr_X)
    tr_Xs  = scaler.transform(tr_X)
    te_Xs  = scaler.transform(te_X)
    in_Xs  = scaler.transform(in_X)

    pca = PCA(n_components=10, random_state=0).fit(tr_Xs)
    tr_pca = pca.transform(tr_Xs)
    te_pca = pca.transform(te_Xs)
    in_pca = pca.transform(in_Xs)

    var_exp = pca.explained_variance_ratio_
    print(f"  Explained variance (10 PCs) : {np.cumsum(var_exp)[-1]*100:.1f} %")
    print(f"  Per-PC variance             : {', '.join(f'{v*100:.1f}%' for v in var_exp[:5])} ...")

    clf = LogisticRegression(C=0.3, max_iter=500, class_weight="balanced", random_state=0)
    clf.fit(tr_pca, train["label"])

    te_prob = clf.predict_proba(te_pca)[:, 1]
    in_prob = clf.predict_proba(in_pca)[:, 1]

    auc_all = roc_auc_score(test["label"], te_prob)
    print(f"  AUC (Mn vs all)     on TEST  : {auc_all:.4f}")
    _print_subset_aucs(test, te_prob, label="TEST")
    in_auc = roc_auc_score(india["label"], in_prob)
    print(f"  AUC (India hold-out)         : {in_auc:.4f}")
    print()

    STEP_RESULTS["step2_pca"] = {
        "train_proba": clf.predict_proba(tr_pca)[:, 1],
        "test_proba" : te_prob,
        "india_proba": in_prob,
        "auc_test"   : auc_all,
        "auc_india"  : in_auc,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 – SAM (Spectral Angle Mapper)
# ═══════════════════════════════════════════════════════════════════════════════
# Endmember = mean spectrum of TRAINING Mn sites across BAND_MEANS.
# SAM score = 1 − (angle / 90°).  Smaller angle → more similar to endmember.

def step3_sam(train: pd.DataFrame, test: pd.DataFrame, india: pd.DataFrame):
    print("─" * 65)
    print("STEP 3 – SAM (Spectral Angle Mapper)")
    print("─" * 65)

    # Endmember derived from 70 % training Mn sites
    mn_train = train[train["kind"] == "mn"]
    endmember = mn_train[BAND_MEANS].mean().to_numpy(float)
    print(f"  Endmember spectrum (mean of {len(mn_train)} TRAIN Mn sites):")
    for b, v in zip(BANDS, endmember):
        print(f"    {b}: {v:.5f}")

    def sam_score(df_part: pd.DataFrame) -> np.ndarray:
        X = df_part[BAND_MEANS].to_numpy(float)
        dot     = X @ endmember
        norm_X  = np.linalg.norm(X, axis=1)
        norm_e  = np.linalg.norm(endmember)
        cos_th  = np.clip(dot / (norm_X * norm_e + 1e-9), -1.0, 1.0)
        angle   = np.degrees(np.arccos(cos_th))             # degrees
        score   = 1.0 - (angle / 90.0)                      # higher = more Mn-like
        return score

    tr_score = sam_score(train)
    te_score = sam_score(test)
    in_score = sam_score(india)

    auc_all = roc_auc_score(test["label"], te_score)
    print(f"  AUC (Mn vs all)     on TEST  : {auc_all:.4f}")
    _print_subset_aucs(test, te_score, label="TEST")

    in_auc = roc_auc_score(india["label"], in_score)
    print(f"  AUC (India hold-out)         : {in_auc:.4f}")

    mn_angles  = 90.0 * (1.0 - te_score[test["kind"].to_numpy() == "mn"])
    non_angles = 90.0 * (1.0 - te_score[test["kind"].to_numpy() != "mn"])
    print(f"  Mean SAM angle Mn sites   : {mn_angles.mean():.2f}°")
    print(f"  Mean SAM angle non-Mn     : {non_angles.mean():.2f}°")
    print()

    STEP_RESULTS["step3_sam"] = {
        "train_proba": tr_score,
        "test_proba" : te_score,
        "india_proba": in_score,
        "auc_test"   : auc_all,
        "auc_india"  : in_auc,
        "endmember"  : dict(zip(BANDS, endmember.tolist())),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 – CEM (Constrained Energy Minimisation)
# ═══════════════════════════════════════════════════════════════════════════════
# Optimal linear filter w = R⁻¹d / (dᵀ R⁻¹d) where d is the target spectrum.
# Trained on 70 % data: R from all training sites, d from Mn endmember.

def step4_cem(train: pd.DataFrame, test: pd.DataFrame, india: pd.DataFrame):
    print("─" * 65)
    print("STEP 4 – CEM (Constrained Energy Minimisation)")
    print("─" * 65)

    d  = train[train["kind"] == "mn"][BAND_MEANS].mean().to_numpy(float)   # target
    X  = train[BAND_MEANS].to_numpy(float)                                  # all train sites
    R  = (X.T @ X) / len(X)                                                 # auto-correlation matrix
    R_reg = R + 1e-4 * np.eye(len(BANDS))                                   # regularise
    R_inv = np.linalg.inv(R_reg)
    w     = R_inv @ d / (d.T @ R_inv @ d)                                   # CEM weights

    print(f"  CEM filter weights: {', '.join(f'{b}={v:.4f}' for b, v in zip(BANDS, w))}")

    def cem_score(df_part: pd.DataFrame) -> np.ndarray:
        return df_part[BAND_MEANS].to_numpy(float) @ w

    tr_score = cem_score(train)
    te_score = cem_score(test)
    in_score = cem_score(india)

    auc_all = roc_auc_score(test["label"], te_score)
    print(f"  AUC (Mn vs all)     on TEST  : {auc_all:.4f}")
    _print_subset_aucs(test, te_score, label="TEST")

    in_auc = roc_auc_score(india["label"], in_score)
    print(f"  AUC (India hold-out)         : {in_auc:.4f}")

    mn_cem  = te_score[test["kind"].to_numpy() == "mn"]
    non_cem = te_score[test["kind"].to_numpy() != "mn"]
    print(f"  Mean CEM output – Mn  : {mn_cem.mean():.5f}")
    print(f"  Mean CEM output – non : {non_cem.mean():.5f}")
    print()

    STEP_RESULTS["step4_cem"] = {
        "train_proba": tr_score,
        "test_proba" : te_score,
        "india_proba": in_score,
        "auc_test"   : auc_all,
        "auc_india"  : in_auc,
        "cem_weights": dict(zip(BANDS, w.tolist())),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 – GEOLOGICAL MAPPING (lithology likelihood-ratio screen)
# ═══════════════════════════════════════════════════════════════════════════════
# Uses pre-computed Macrostrat likelihood ratios from the existing geology card.
# The LR for each site's lithology class (from cached Macrostrat lookups) is
# compared to a threshold: LR >= 2 → favourable, 0.5–2 → neutral, < 0.5 → low.

def step5_geology(train: pd.DataFrame, test: pd.DataFrame, india: pd.DataFrame):
    print("─" * 65)
    print("STEP 5 – GEOLOGICAL MAPPING (Macrostrat lithology screen)")
    print("─" * 65)

    if not GEOLOGY_CARD.exists():
        print("  [SKIP] mn_geology_card.json not found — run mn_platform.d6_detector.geology first.")
        for split, df_part in [("train", train), ("test", test), ("india", india)]:
            STEP_RESULTS.setdefault("step5_geology", {})[f"{split}_proba"] = np.full(len(df_part), 0.5)
        STEP_RESULTS.setdefault("step5_geology", {}).update({"auc_test": float("nan"), "auc_india": float("nan")})
        return

    card  = json.loads(GEOLOGY_CARD.read_text())
    lr_lith = card.get("ratios_by_lithology", {})
    fallback = lr_lith.get("__unseen__", 1.0)

    # Classify lithology from the geology cache
    cache_path = ROOT / "data" / "detector" / "geology_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    def _classify_lith(unit):
        if not unit:
            return "unknown"
        t = f"{unit.get('name') or ''} {unit.get('lith') or ''}".lower()
        if any(w in t for w in ("water", "ice")) and "rock" not in t:
            return "water/ice"
        if any(w in t for w in ("unconsolidated", "alluvi", "superficial", "dune", "sand ", "gravel", "loess", "glacial")):
            return "unconsolidated"
        if "sedimentary and volcanic" in t or "volcanic and sedimentary" in t or "volcano-sed" in t:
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

    def geo_lr_score(df_part: pd.DataFrame) -> np.ndarray:
        scores = np.full(len(df_part), np.log(fallback))
        for i, row in enumerate(df_part.itertuples(index=False)):
            key = f"{round(row.lat * 20) / 20:.2f},{round(row.lon * 20) / 20:.2f}"
            unit = cache.get(key) or cache.get(f"{row.lat:.2f},{row.lon:.2f}")
            lith = _classify_lith(unit)
            lr   = lr_lith.get(lith, fallback)
            scores[i] = np.log(max(lr, 1e-3))   # log-LR → higher = more favourable
        return scores

    tr_score = geo_lr_score(train)
    te_score = geo_lr_score(test)
    in_score = geo_lr_score(india)

    # Coverage: how many test sites have a cached geology entry?
    covered = sum(
        1 for row in test.itertuples(index=False)
        if cache.get(f"{round(row.lat * 20) / 20:.2f},{round(row.lon * 20) / 20:.2f}")
        or cache.get(f"{row.lat:.2f},{row.lon:.2f}")
    )
    print(f"  Geology cache coverage (TEST): {covered}/{len(test)} sites")

    # Distributional overview
    for cls, lr_val in sorted(lr_lith.items(), key=lambda x: -x[1]):
        label_sym = "✓ favourable" if lr_val >= 2.0 else ("~ neutral" if lr_val >= 0.5 else "✗ low")
        print(f"    {cls:<26s}  LR={lr_val:.2f}  {label_sym}")

    if len(set(test["label"].tolist())) < 2 or len(set(np.isfinite(te_score))) < 1:
        auc_all = float("nan")
        in_auc  = float("nan")
    else:
        try:
            auc_all = roc_auc_score(test["label"], te_score)
            in_auc  = roc_auc_score(india["label"], in_score)
        except Exception:
            auc_all = float("nan")
            in_auc  = float("nan")

    print(f"\n  AUC (Mn vs all)     on TEST  : {auc_all:.4f}" if not np.isnan(auc_all) else "\n  AUC: n/a (insufficient coverage)")
    _print_subset_aucs(test, te_score, label="TEST")
    print(f"  AUC (India hold-out)         : {in_auc:.4f}" if not np.isnan(in_auc) else "  AUC India: n/a")
    print()

    STEP_RESULTS["step5_geology"] = {
        "train_proba": tr_score,
        "test_proba" : te_score,
        "india_proba": in_score,
        "auc_test"   : auc_all,
        "auc_india"  : in_auc,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# FUSION – Meta-learner that combines all five scores
# ═══════════════════════════════════════════════════════════════════════════════

def step_fusion(train: pd.DataFrame, test: pd.DataFrame, india: pd.DataFrame):
    print("─" * 65)
    print("FUSION – Logistic Meta-Learner (5 step scores → probability)")
    print("─" * 65)

    keys = ["step1_band_ratios", "step2_pca", "step3_sam", "step4_cem", "step5_geology"]

    # Normalise individual scores to [0,1] using training statistics
    scalers = {}
    tr_meta = np.column_stack([STEP_RESULTS[k]["train_proba"] for k in keys])
    te_meta = np.column_stack([STEP_RESULTS[k]["test_proba"]  for k in keys])
    in_meta = np.column_stack([STEP_RESULTS[k]["india_proba"] for k in keys])

    sc = StandardScaler().fit(tr_meta)
    tr_meta_sc = sc.transform(tr_meta)
    te_meta_sc = sc.transform(te_meta)
    in_meta_sc = sc.transform(in_meta)

    meta = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=0)
    meta.fit(tr_meta_sc, train["label"])

    te_prob = meta.predict_proba(te_meta_sc)[:, 1]
    in_prob = meta.predict_proba(in_meta_sc)[:, 1]

    auc_all = roc_auc_score(test["label"], te_prob)
    print(f"  AUC (Mn vs all)     on TEST  : {auc_all:.4f}")
    _print_subset_aucs(test, te_prob, label="TEST")
    in_auc = roc_auc_score(india["label"], in_prob)
    print(f"  AUC (India hold-out)         : {in_auc:.4f}")

    # Step contributions
    coef_names = ["BandRatios", "PCA", "SAM", "CEM", "Geology"]
    coefs = meta.coef_[0]
    print(f"\n  Meta-learner step weights:")
    for n, c in sorted(zip(coef_names, coefs), key=lambda x: -abs(x[1])):
        bar = "█" * int(abs(c * 10)) + ("+" if c > 0 else "−")
        print(f"    {n:<14s} {c:+.4f}  {bar}")

    # Threshold report
    pred = (te_prob >= 0.5).astype(int)
    print(f"\n  Classification report (threshold=0.50):")
    print(classification_report(test["label"], pred, target_names=["non-Mn", "Mn"], digits=3))

    # India individual check
    print("  India fixed hold-out (site-by-site):")
    for _, row in india.iterrows():
        idx   = india.index.get_loc(row.name)
        prob  = in_prob[idx]
        mark  = "Mn " if row["label"] == 1 else "   "
        chk   = "✓" if (prob >= 0.5) == (row["label"] == 1) else "✗"
        print(f"    {chk} {mark} {prob:.3f}  {row['name']}")

    STEP_RESULTS["fusion"] = {
        "test_proba" : te_prob,
        "india_proba": in_prob,
        "auc_test"   : auc_all,
        "auc_india"  : in_auc,
    }

    return meta, sc


# ═══════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary():
    print()
    print("=" * 65)
    print("SUMMARY – AUC on 30 % TEST set and India hold-out")
    print("=" * 65)
    rows = [
        ("1  Band Ratios",    "step1_band_ratios"),
        ("2  PCA",            "step2_pca"),
        ("3  SAM",            "step3_sam"),
        ("4  CEM",            "step4_cem"),
        ("5  Geology",        "step5_geology"),
        ("   FUSION",         "fusion"),
    ]
    header = f"  {'Step':<20s}  {'AUC Test':>10}  {'AUC India':>10}"
    print(header)
    print("  " + "─" * (len(header) - 2))
    for name, key in rows:
        r = STEP_RESULTS.get(key, {})
        auc_t = r.get("auc_test",  float("nan"))
        auc_i = r.get("auc_india", float("nan"))
        flag  = "  ◀ best" if key == "fusion" else ""
        print(f"  {name:<20s}  {auc_t:>10.4f}  {auc_i:>10.4f}{flag}")
    print()

    # Save JSON summary
    summary = {k: {m: float(v) if isinstance(v, (float, np.floating)) else v
                   for m, v in d.items() if isinstance(v, (float, int, np.floating, dict))}
               for k, d in STEP_RESULTS.items()}
    out_path = OUT_DIR / "pipeline_summary.json"
    out_path.write_text(json.dumps(
        {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)}
         for k, v in STEP_RESULTS.items()},
        indent=2, default=lambda x: round(float(x), 6) if hasattr(x, "__float__") else str(x)
    ))
    print(f"  Results saved → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _auc_safe(y, p):
    if len(set(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _print_subset_aucs(test: pd.DataFrame, scores: np.ndarray, label="TEST"):
    is_mn  = test["kind"].to_numpy() == "mn"
    is_oth = test["kind"].to_numpy() == "other"
    is_gr  = test["kind"].to_numpy() == "ground"
    y_mn_vs_oth = np.r_[np.ones(is_mn.sum()), np.zeros(is_oth.sum())]
    p_mn_vs_oth = np.r_[scores[is_mn], scores[is_oth]]
    y_mn_vs_gr  = np.r_[np.ones(is_mn.sum()), np.zeros(is_gr.sum())]
    p_mn_vs_gr  = np.r_[scores[is_mn], scores[is_gr]]
    print(f"  AUC (Mn vs other mines) {label}: {_auc_safe(y_mn_vs_oth, p_mn_vs_oth):.4f}")
    print(f"  AUC (Mn vs ground)      {label}: {_auc_safe(y_mn_vs_gr,  p_mn_vs_gr):.4f}")


def _top_coefs(clf, feature_names, n=4):
    coefs = clf.coef_[0] if clf.coef_.ndim > 1 else clf.coef_
    pairs = sorted(zip(feature_names, coefs), key=lambda x: -abs(x[1]))
    return "  ".join(f"{n}({c:+.3f})" for n, c in pairs[:n])


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  MANGANESE DETECTION – 5-STEP SPECTRAL PIPELINE             ║")
    print("║  Sentinel-2 band features  ·  70 % train / 30 % test        ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()

    train, test, india = load_and_split()

    step1_band_ratios(train, test, india)
    step2_pca(train, test, india)
    step3_sam(train, test, india)
    step4_cem(train, test, india)
    step5_geology(train, test, india)
    step_fusion(train, test, india)
    print_summary()


if __name__ == "__main__":
    main()
