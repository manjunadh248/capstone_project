"""Train and validate the multi-site manganese detector - and decide whether it may be used at all.

PASS CRITERIA (fixed before the results were seen, so they cannot be tuned afterwards)
  1. Spatial hold-out (grouped 5-fold CV: whole country/5-degree regions are held out together)
       AUC(manganese mine vs mine of another commodity) >= 0.70   - is it manganese-specific?
       AUC(manganese mine vs ordinary ground)           >= 0.75   - does it beat random ground?
  2. India test (India is never used for training)
       AUC over the 12 fixed Indian checks (6 Mn mines, 6 no-Mn places) >= 0.80
  Only a model that passes BOTH is shown in the dashboard as a "manganese probability". Otherwise the
  dashboard keeps answering "is there manganese?" from recorded mines only, and shows this report.

Run:  python -m mn_platform.d6_detector.detector
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from ..shared.config import MODELS
from .dataset import FEATURES

CARD = MODELS / "mn_detector_card.json"
MODEL = MODELS / "mn_detector.joblib"
CRITERIA = {"auc_mn_vs_other_min": 0.70, "auc_mn_vs_ground_min": 0.75, "auc_india_min": 0.80}
DETECTOR_VERSION = "d6-detector-v1"


def _model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=12, l2_regularization=1.0,
                                          class_weight="balanced", random_state=0)


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


def feature_columns(table: pd.DataFrame) -> list[str]:
    return sorted(c for c in table.columns if "__" in c)


def train_and_validate(progress=print) -> dict:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import GroupKFold
    t = pd.read_parquet(FEATURES)
    cols = feature_columns(t)
    tr = t[t["kind"].isin(["mn", "other", "ground"])].reset_index(drop=True)
    india = t[t["kind"] == "india_check"].reset_index(drop=True)
    X, y, g = tr[cols].to_numpy(float), tr["label"].to_numpy(int), tr["group"].to_numpy()
    progress(f"training sites: {len(tr)} ({(y == 1).sum()} manganese, {(tr.kind == 'other').sum()} other-mineral mines, "
             f"{(tr.kind == 'ground').sum()} ordinary ground) in {len(set(g))} regions; {len(cols)} features")
    oof = np.full(len(tr), np.nan)
    for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(X, y, g)):
        m = _model().fit(X[a], y[a])
        oof[b] = m.predict_proba(X[b])[:, 1]
    is_mn, is_other, is_ground = (tr.kind == "mn").to_numpy(), (tr.kind == "other").to_numpy(), (tr.kind == "ground").to_numpy()
    auc_all = _auc(y, oof)
    auc_other = _auc(np.r_[np.ones(is_mn.sum()), np.zeros(is_other.sum())], np.r_[oof[is_mn], oof[is_other]])
    auc_ground = _auc(np.r_[np.ones(is_mn.sum()), np.zeros(is_ground.sum())], np.r_[oof[is_mn], oof[is_ground]])
    # calibration: map raw scores to observed frequencies (from held-out predictions only)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(oof, y)
    # 'likely manganese' threshold: the calibrated probability that best separates manganese sites from the
    # rest on HELD-OUT regions (Youden's J), never below 0.5 so 'likely' always means more-likely-than-not
    from sklearn.metrics import roc_curve
    cal = iso.predict(oof)
    fpr, tpr, th = roc_curve(y, cal)
    j = int(np.argmax(tpr - fpr))
    likely = float(max(0.5, min(th[j], 0.95)))
    hit = cal >= likely
    thr_stats = {"likely": likely, "heldout_recall": float(hit[y == 1].mean()),
                 "heldout_false_alarm_rate": float(hit[y == 0].mean()),
                 "heldout_precision": float((y[hit] == 1).mean()) if hit.any() else float("nan")}
    final = _model().fit(X, y)
    p_india_raw = final.predict_proba(india[cols].to_numpy(float))[:, 1] if len(india) else np.array([])
    p_india = iso.predict(p_india_raw) if len(india) else p_india_raw
    auc_india = _auc(india["label"], p_india_raw) if len(india) else float("nan")
    # which features matter (permutation importance on held-out predictions is expensive; use split gain proxy)
    passes = {"spatial_mn_vs_other": auc_other >= CRITERIA["auc_mn_vs_other_min"],
              "spatial_mn_vs_ground": auc_ground >= CRITERIA["auc_mn_vs_ground_min"],
              "india": auc_india >= CRITERIA["auc_india_min"]}
    ok = all(passes.values())
    card = {
        "detector_version": DETECTOR_VERSION, "created_at": datetime.now(timezone.utc).isoformat(),
        "passes": ok, "criteria": CRITERIA, "criteria_results": passes, "thresholds": thr_stats,
        "metrics": {"auc_all_spatial_cv": auc_all, "auc_mn_vs_other_spatial_cv": auc_other,
                    "auc_mn_vs_ground_spatial_cv": auc_ground, "auc_india": auc_india},
        "data": {"n_train": int(len(tr)), "n_mn": int(is_mn.sum()), "n_other": int(is_other.sum()),
                 "n_ground": int(is_ground.sum()), "n_regions": int(len(set(g))),
                 "countries": int(tr["country"].nunique()), "n_features": len(cols),
                 "window": "Sentinel-2 / Sentinel-1 whole-year 2024 composite, Copernicus DEM",
                 "positives": "USGS MRDS mined deposits with manganese as primary commodity (location-checked)"},
        "india_checks": [{"name": r["name"], "manganese_recorded": bool(r["label"]),
                          "probability": float(p)} for r, p in zip(india.to_dict("records"), p_india)],
        "by_kind_mean_heldout_probability": {k: float(iso.predict(oof[tr.kind.to_numpy() == k]).mean())
                                             for k in ("mn", "other", "ground")},
        "verdict_text": None,
    }
    m = card["metrics"]
    card["verdict_text"] = (
        ("PASSED" if ok else "FAILED") +
        f": on regions it never saw, it separates manganese mines from other mines with AUC {auc_other:.2f} "
        f"(needs {CRITERIA['auc_mn_vs_other_min']}) and from ordinary ground with AUC {auc_ground:.2f} "
        f"(needs {CRITERIA['auc_mn_vs_ground_min']}); on the India test (never trained on India) AUC {auc_india:.2f} "
        f"(needs {CRITERIA['auc_india_min']}). AUC 0.5 = guessing, 1.0 = perfect.")
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "calibration": iso, "columns": cols, "version": DETECTOR_VERSION}, MODEL)
    CARD.write_text(json.dumps(card, indent=2))
    progress(card["verdict_text"])
    return card


def load():
    if not (MODEL.exists() and CARD.exists()):
        return None, None
    return joblib.load(MODEL), json.loads(CARD.read_text())


def predict_features(rows: list[dict]) -> np.ndarray:
    bundle, _ = load()
    X = pd.DataFrame(rows).reindex(columns=bundle["columns"]).to_numpy(float)
    return bundle["calibration"].predict(bundle["model"].predict_proba(X)[:, 1])


if __name__ == "__main__":
    c = train_and_validate()
    print(json.dumps({k: c[k] for k in ("passes", "metrics", "criteria_results")}, indent=2))
    for r in c["india_checks"]:
        print(f"  {'Mn ' if r['manganese_recorded'] else 'no '} {r['probability']:.2f}  {r['name']}")
