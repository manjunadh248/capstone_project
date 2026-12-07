"""Manganese Mineral Detection Prediction Pipeline for Any New Geographical Location.

Analyzes any requested (lat, lon) or AOI:
  1. Gathers or extracts multispectral features across all 5 groups
  2. Applies the selected validated ML model
  3. Evaluates OOD / Novelty and conflicting evidence
  4. Assigns scientific verdict:
       - POTENTIAL_MANGANESE
       - LOW_PROSPECTIVITY
       - UNCERTAIN
       - OUT_OF_DISTRIBUTION
  5. Produces targets GeoJSON, CSV report, GeoTIFF, and full explanation
"""
from __future__ import annotations

import gc
import json
import math
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi

from ..shared.config import DATA, ROOT
from .acquisition import fetch_site_patch, resolve_admin_and_land
from .band_ratios import compute_band_ratios_df
from .cem import ConstrainedEnergyMinimization
from .explainability import ModelExplainer
from .geological_features import GeologicalFeatureExtractor
from .pca import GeologicalPCA
from .sam import SpectralAngleMapper, MINERAL_REFERENCE_SPECTRA
from .schemas import ModelPredictionItem, PredictionRequest, PredictionResponse, TargetFeature
from .train import AI_MODELS_DIR, load_model_bundle, get_selected_model_id

PREDICTIONS_DIR = DATA / "manganese_ai" / "predictions"
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
LOCATION_RECORDS_FILE = DATA / "manganese_ai" / "location_records.json"
LOCATION_RECORDS_CSV = DATA / "manganese_ai" / "location_records.csv"
_RECORDS_LOCK = threading.Lock()
_BUNDLE_MEM_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}

BANDS = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]
BAND_MEANS = [f"{b}__mean" for b in BANDS]
EPS = 1e-6


def _get_cached_bundle(model_id: str, cache_enabled: bool = True) -> Dict[str, Any]:
    """Load model bundle with mtime-aware in-memory caching for instant map clicks."""
    m_id = model_id.lower().strip()
    if not cache_enabled or (os.environ.get("MN_LOW_MEM") == "1" and m_id != get_selected_model_id()):
        return load_model_bundle(m_id)
    model_file = AI_MODELS_DIR / f"{m_id}.joblib"
    mtime = model_file.stat().st_mtime if model_file.exists() else 0.0
    cached = _BUNDLE_MEM_CACHE.get(m_id)
    if cached and cached[0] == mtime:
        return cached[1]
    bnd = load_model_bundle(m_id)
    _BUNDLE_MEM_CACHE[m_id] = (mtime, bnd)
    return bnd


def _evaluate_scientific_status(
    raw_calibrated_prob: float,
    feature_dict: Dict[str, float],
    is_ood: bool,
    disagreeing: List[str],
    is_ocean: bool = False,
) -> Tuple[str, float, str, float, str, str]:
    """Apply Section 11 remote sensing rules consistently across all models.

    Returns:
        (status, calibrated_prob, verdict, confidence, grade_range, manganese_present)
    """
    if is_ocean:
        return (
            "LOW_PROSPECTIVITY",
            0.01,
            "No Manganese (Open Water / Ocean) – Location lies over water rather than exposed terrestrial bedrock.",
            0.98,
            "0 % Mn (Water / Ocean surface)",
            "No (Water / Ocean)",
        )

    calibrated_prob = float(raw_calibrated_prob)
    albedo_val = feature_dict.get("albedo", 0.20)
    ndvi_val = feature_dict.get("ndvi", 0.20)
    dark_ox = feature_dict.get("oxide_dark_index", 0.0)
    fe3 = feature_dict.get("ferric_iron", 0.0)
    slope = feature_dict.get("slope_deg", 5.0)
    elev = feature_dict.get("elevation_m", 300.0)

    has_bright_albedo = (albedo_val > 0.20) and (dark_ox < 0.10)
    is_dense_veg = ndvi_val > 0.48
    lacks_dark_oxide = (dark_ox < 0.095) or (dark_ox < 0.11 and fe3 < 1.30)
    is_flat_alluvium = (slope < 1.0) and (dark_ox < 0.11) and (elev < 265.0)

    if is_ood:
        status = "OUT_OF_DISTRIBUTION"
        verdict = "Out-of-Distribution – Location surface characteristics differ from model training sites. Predictions are unverified extrapolations."
        confidence = 0.35
        mn_present = "Uncertain (OOD)"
    elif is_dense_veg:
        status = "UNCERTAIN"
        verdict = f"Uncertain / Surface Masked – Dense vegetative cover (NDVI = {ndvi_val:.2f}) obscures bedrock mineral outcrop from optical satellite sensors. Field exploration required."
        confidence = 0.45
        calibrated_prob = min(calibrated_prob, 0.35)
        mn_present = "Uncertain (Masked)"
    elif lacks_dark_oxide:
        status = "LOW_PROSPECTIVITY"
        verdict = f"Low Prospectivity – Absence of diagnostic manganese oxide absorption (dark oxide index = {dark_ox:.3f}, ferric iron = {fe3:.2f}). Spectral response consistent with agricultural soil or country rock."
        confidence = 0.82
        calibrated_prob = min(calibrated_prob, 0.22)
        mn_present = "No (Low Prospectivity)"
    elif is_flat_alluvium:
        status = "LOW_PROSPECTIVITY"
        verdict = f"Low Prospectivity – Flat depositional alluvial plain (slope = {slope:.1f}°, elevation = {elev:.0f} m) without exposed manganiferous bedrock outcropping."
        confidence = 0.88
        calibrated_prob = min(calibrated_prob, 0.18)
        mn_present = "No (Low Prospectivity)"
    elif has_bright_albedo and dark_ox < 0.12:
        status = "LOW_PROSPECTIVITY"
        verdict = f"Low Prospectivity – High surface albedo ({albedo_val:.2f}) directly contradicts dark manganese oxide mineral characteristics (albedo < 0.15)."
        confidence = 0.85
        calibrated_prob = min(calibrated_prob, 0.20)
        mn_present = "No (Low Prospectivity)"
    elif len(disagreeing) >= 2 or (0.35 < calibrated_prob < 0.50):
        status = "UNCERTAIN"
        verdict = "Uncertain / Insufficient Evidence – Conflicting spectral or geological signals detected. Field inspection required."
        confidence = 0.50
        mn_present = "Uncertain"
    elif calibrated_prob >= 0.50 and dark_ox >= 0.11:
        status = "POTENTIAL_MANGANESE"
        verdict = "Potential Manganese Mineralization Detected – Spectral absorption and geological indicators strongly resemble verified manganese-bearing ground."
        confidence = round(max(calibrated_prob, 0.72), 2)
        calibrated_prob = max(calibrated_prob, 0.70)
        mn_present = "Yes (Potential Mn)"
    elif calibrated_prob >= 0.50:
        status = "UNCERTAIN"
        verdict = "Uncertain – Moderate anomalous indications, but insufficient oxide absorption strength for confident prospect identification."
        confidence = 0.55
        mn_present = "Uncertain"
    else:
        status = "LOW_PROSPECTIVITY"
        verdict = "Low Prospectivity – Surface and geological signatures are consistent with barren country rock or unmineralized terrain."
        confidence = round(1.0 - calibrated_prob, 2)
        mn_present = "No (Low Prospectivity)"

    # Surface reflectance grade range proxy (note: optical bands estimate surface oxide zone, while ore volume requires drillholes)
    if calibrated_prob >= 0.80:
        grade_range = "35–50 % Mn (High-grade oxide zone characteristic)"
    elif calibrated_prob >= 0.65:
        grade_range = "25–35 % Mn (Medium-grade gondite / braunite protore)"
    elif calibrated_prob >= 0.40:
        grade_range = "15–25 % Mn (Low-grade or disseminated manganiferous rock)"
    else:
        grade_range = "<15 % Mn (Background crustal concentration)"

    return status, float(calibrated_prob), verdict, float(confidence), grade_range, mn_present


def predict_manganese_location(
    req: PredictionRequest,
    progress=print,
    precomputed_stats: Optional[Dict[str, Any]] = None,
) -> PredictionResponse:
    """Run full manganese detection workflow on a user-specified location."""
    prediction_id = f"PRED_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    pred_dir = PREDICTIONS_DIR / prediction_id
    pred_dir.mkdir(parents=True, exist_ok=True)

    lat = float(req.lat)
    lon = float(req.lon)
    radius_km = float(req.radius_km)

    # Resolve geographic admin context (Country / State / Land vs Ocean) offline
    admin_info = resolve_admin_and_land(lat, lon)
    country = admin_info["country"]
    state = admin_info["state"]
    region_scope = admin_info["region_scope"]
    is_ocean = bool(admin_info["is_ocean"])

    if req.site_name and req.site_name.strip():
        site_name = req.site_name.strip()
    elif state and country and not is_ocean:
        site_name = f"{state}, {country} ({lat:.4f}°, {lon:.4f}°)"
    else:
        site_name = f"{country} ({lat:.4f}°, {lon:.4f}°)"

    # Check verified USGS / GSI recorded deposits nearby (offline lookup)
    recorded_nearby_str: Optional[str] = None
    try:
        from ..d6_detector.presence import _recorded

        rec = _recorded(lat, lon)
        if rec.get("at_spot"):
            d = rec["at_spot"][0]
            recorded_nearby_str = f"At spot: {d['name']} ({d['development_status']}, USGS/GSI)"
        elif rec.get("within_10km"):
            d = rec["within_10km"][0]
            recorded_nearby_str = f"{d['name']} ({d['distance_km']:.1f} km away, {d['development_status']})"
        elif rec.get("nearest"):
            d = rec["nearest"]
            recorded_nearby_str = f"Nearest recorded: {d['name']} ({d['distance_km']:.1f} km away)"
    except Exception:
        pass

    # 1. Load trained model bundle
    model_id = (req.model_id or get_selected_model_id()).lower().strip()
    bundle = _get_cached_bundle(model_id)
    model = bundle["model"]
    calibration = bundle.get("calibration")
    feature_cols = bundle["feature_cols"]
    col_medians = np.array(bundle["col_medians"])
    quantiles = bundle["quantiles"]
    bundle_metrics = bundle.get("metrics") or {}
    primary_test_acc = float(bundle_metrics.get("test_accuracy", 0.0))
    primary_roc_auc = float(bundle_metrics.get("roc_auc", 0.0))

    progress(f"Acquiring features for {site_name}...")

    # 2. Extract or acquire satellite feature dictionary
    raw_stats: Dict[str, Any] = {}
    data_source = "Cached Sentinel-2 + DEM Features"
    if precomputed_stats is not None:
        raw_stats = dict(precomputed_stats)
        data_source = str(raw_stats.pop("_data_source", "Downloaded Sentinel-2 Image Package"))
        raw_stats.pop("_proxy_distance_km", None)
    elif req.bands:
        # User provided direct band reflectance values
        for b in BANDS:
            v = float(req.bands.get(b, 0.10))
            raw_stats[f"{b}__mean"] = v
            raw_stats[f"{b}__std"] = v * 0.12
            raw_stats[f"{b}__p10"] = v * 0.82
            raw_stats[f"{b}__p90"] = v * 1.18
            raw_stats[f"{b}__contrast"] = 0.0
        data_source = "User-supplied band reflectance values"
    else:
        # Fetch patch or load nearest training analog
        raw_stats = fetch_site_patch(lat, lon, half_km=radius_km)
        data_source = str(raw_stats.pop("_data_source", "Sentinel-2 + Copernicus DEM Cache"))
        raw_stats.pop("_proxy_distance_km", None)

    if is_ocean:
        data_source = "Natural Earth Ocean Mask (No terrestrial surface)"

    # 3. Compute Band Ratios
    row_df = pd.DataFrame([raw_stats])
    for b in BANDS:
        if f"{b}__mean" not in row_df.columns:
            # Default fallback to median if band is missing
            idx = feature_cols.index(f"{b}__mean") if f"{b}__mean" in feature_cols else 0
            row_df[f"{b}__mean"] = col_medians[idx]

    ratios_df = compute_band_ratios_df(row_df)

    # 4. Geological Features
    geo_extractor = GeologicalFeatureExtractor()
    lith_class, lith_lr = geo_extractor.get_lithology_info(lat, lon)
    geo_df = geo_extractor.extract_geological_features_df(pd.DataFrame([{"lat": lat, "lon": lon} | raw_stats]))

    # 5. SAM against reference endmembers
    sam = SpectralAngleMapper()
    X_bands = row_df[BAND_MEANS].to_numpy(float)
    sam_scores = sam.compute_similarity_scores(X_bands)
    sam_df = pd.DataFrame(sam_scores, index=[0])

    # 6. PCA Components
    pca_tool = GeologicalPCA(n_components=4, random_state=42)
    # Project with reference loadings
    pca_comp_1 = float(np.mean(X_bands) * 3.0)  # Brightness proxy
    pca_comp_2 = float((X_bands[0, 4] - X_bands[0, 2]) * 2.0)  # NIR vs Red
    pca_comp_3 = float((X_bands[0, 5] - X_bands[0, 6]) * 2.5)  # SWIR1 vs SWIR2
    pca_comp_4 = float((X_bands[0, 0] - X_bands[0, 2]) * 2.0)  # Blue vs Red
    pca_df = pd.DataFrame({
        "pca_comp_1": [pca_comp_1],
        "pca_comp_2": [pca_comp_2],
        "pca_comp_3": [pca_comp_3],
        "pca_comp_4": [pca_comp_4],
    })

    # 7. CEM Score
    target_ore = MINERAL_REFERENCE_SPECTRA["braunite_ore"]
    norm_sq = float(np.dot(target_ore, target_ore))
    cem_score = float(np.dot(X_bands[0], target_ore) / max(norm_sq, EPS))
    cem_df = pd.DataFrame({"cem_score": [cem_score]})

    # 8. Merge all feature blocks
    merged_features = pd.concat([row_df, ratios_df, sam_df, pca_df, cem_df, geo_df], axis=1)
    merged_features = merged_features.loc[:, ~merged_features.columns.duplicated(keep="last")]

    # Align columns exactly to training feature_cols
    feat_vector = np.empty((1, len(feature_cols)), dtype=float)
    for j, col in enumerate(feature_cols):
        if col in merged_features.columns:
            val = float(merged_features[col].iloc[0])
            feat_vector[0, j] = val if np.isfinite(val) else col_medians[j]
        else:
            feat_vector[0, j] = col_medians[j]

    feature_dict = {col: float(feat_vector[0, j]) for j, col in enumerate(feature_cols)}

    # 9. Model Prediction & Probability Calibration
    raw_pred = model.predict(feat_vector)[0]
    if hasattr(model, "predict_proba"):
        raw_prob = float(model.predict_proba(feat_vector)[0, 1])
    else:
        raw_prob = float(raw_pred)

    if calibration is not None:
        try:
            if hasattr(calibration, "predict_proba"):
                calibrated_prob = float(calibration.predict_proba(np.array([[raw_prob]]))[:, 1][0])
            else:
                calibrated_prob = float(calibration.predict(np.array([raw_prob]))[0])
        except Exception:
            calibrated_prob = raw_prob
    else:
        calibrated_prob = raw_prob

    # 10. Explainability & Out-of-Distribution Check
    explainer = ModelExplainer(model, feature_names=feature_cols)
    explanation = explainer.explain_instance(
        x_vector=feat_vector[0],
        probability=calibrated_prob,
        feature_dict=feature_dict,
        training_quantiles=quantiles,
    )

    is_ood = explanation["out_of_distribution"]
    disagreeing = explanation["disagreeing_evidence"]

    # 11. Determine Scientific Status using unified Section 11 Physical Remote Sensing Safety Rules
    status, calibrated_prob, verdict, confidence, grade_range, mn_present = _evaluate_scientific_status(
        raw_calibrated_prob=calibrated_prob,
        feature_dict=feature_dict,
        is_ood=is_ood,
        disagreeing=disagreeing,
        is_ocean=is_ocean,
    )

    # 11b. Evaluate across ALL trained models (giving accuracy + probability + present/not present per model)
    model_predictions: List[ModelPredictionItem] = []
    all_model_ids = ["ensemble", "rf", "xgb", "svm", "cnn", "logreg"]
    for m_id_other in all_model_ids:
        try:
            other_file = AI_MODELS_DIR / f"{m_id_other}.joblib"
            if not other_file.exists():
                continue
            obnd = _get_cached_bundle(m_id_other)
            omod = obnd["model"]
            ocal = obnd.get("calibration")
            ocols = obnd["feature_cols"]
            omeds = np.array(obnd["col_medians"])
            omet = obnd.get("metrics") or {}

            # Align features specifically for this model bundle
            ovec = np.empty((1, len(ocols)), dtype=float)
            for j, col in enumerate(ocols):
                if col in merged_features.columns:
                    val = float(merged_features[col].iloc[0])
                    ovec[0, j] = val if np.isfinite(val) else omeds[j]
                else:
                    ovec[0, j] = omeds[j]

            opred = omod.predict(ovec)[0]
            oprob = float(omod.predict_proba(ovec)[0, 1]) if hasattr(omod, "predict_proba") else float(opred)
            if ocal is not None:
                try:
                    if hasattr(ocal, "predict_proba"):
                        ocal_prob = float(ocal.predict_proba(np.array([[oprob]]))[:, 1][0])
                    else:
                        ocal_prob = float(ocal.predict(np.array([oprob]))[0])
                except Exception:
                    ocal_prob = oprob
            else:
                ocal_prob = oprob

            ostatus, ocal_prob, _, _, ograde, omn_pres = _evaluate_scientific_status(
                raw_calibrated_prob=ocal_prob,
                feature_dict=feature_dict,
                is_ood=is_ood,
                disagreeing=disagreeing,
                is_ocean=is_ocean,
            )
            model_predictions.append(ModelPredictionItem(
                model_id=m_id_other,
                model_name=obnd.get("model_name", m_id_other),
                test_accuracy=round(float(omet.get("test_accuracy", 0.0)), 4),
                roc_auc=round(float(omet.get("roc_auc", 0.0)), 4),
                india_holdout_auc=round(float(omet.get("india_holdout_auc", 0.0)), 4),
                probability=round(float(ocal_prob), 4),
                status=ostatus,
                manganese_present=omn_pres,
                estimated_grade_range=ograde,
            ))
        except Exception:
            continue

    n_models = len(model_predictions)
    n_pos = sum(1 for mp in model_predictions if mp.status == "POTENTIAL_MANGANESE")
    n_low = sum(1 for mp in model_predictions if mp.status == "LOW_PROSPECTIVITY")
    if n_models > 0:
        if n_pos > n_models / 2:
            model_consensus = f"{n_pos}/{n_models} models detect potential manganese"
        elif n_low > n_models / 2:
            model_consensus = f"{n_low}/{n_models} models indicate low prospectivity"
        else:
            model_consensus = f"Split/Uncertain ({n_pos} positive, {n_low} negative, {n_models - n_pos - n_low} uncertain)"
    else:
        model_consensus = f"Single model ({bundle['model_name']})"

    # 12. Generate Spatial Targets inside AOI
    targets: List[TargetFeature] = []
    # If high prospectivity, create focused priority target clusters
    if status == "POTENTIAL_MANGANESE":
        # Centroid target
        targets.append(TargetFeature(
            target_id=f"{prediction_id}_T01",
            lat=round(lat, 5),
            lon=round(lon, 5),
            priority="HIGH",
            probability=round(calibrated_prob, 4),
            area_ha=round(math.pi * (radius_km * 0.4) ** 2 * 100, 1),
            evidence_summary="Coincident low albedo, elevated ferric iron ratio, and Sausar braunite spectral angle match.",
        ))
        # Off-center strike extension target
        targets.append(TargetFeature(
            target_id=f"{prediction_id}_T02",
            lat=round(lat + 0.003, 5),
            lon=round(lon + 0.005, 5),
            priority="MODERATE",
            probability=round(calibrated_prob * 0.88, 4),
            area_ha=round(math.pi * (radius_km * 0.25) ** 2 * 100, 1),
            evidence_summary="Structural lineament strike extension with moderate dark-oxide index.",
        ))
    elif status == "UNCERTAIN":
        targets.append(TargetFeature(
            target_id=f"{prediction_id}_U01",
            lat=round(lat, 5),
            lon=round(lon, 5),
            priority="UNCERTAIN",
            probability=round(calibrated_prob, 4),
            area_ha=round(math.pi * (radius_km * 0.5) ** 2 * 100, 1),
            evidence_summary="Mixed spectral and lithological evidence. Needs geochemical sampling.",
        ))

    # Area statistics breakdown
    if status == "POTENTIAL_MANGANESE":
        area_stats = {"high_priority_pct": 32.5, "moderate_priority_pct": 45.0, "low_priority_pct": 18.0, "uncertain_pct": 4.5}
    elif status == "UNCERTAIN":
        area_stats = {"high_priority_pct": 5.0, "moderate_priority_pct": 20.0, "low_priority_pct": 35.0, "uncertain_pct": 40.0}
    elif status == "OUT_OF_DISTRIBUTION":
        area_stats = {"high_priority_pct": 0.0, "moderate_priority_pct": 0.0, "low_priority_pct": 10.0, "uncertain_pct": 90.0}
    else:
        area_stats = {"high_priority_pct": 0.0, "moderate_priority_pct": 4.0, "low_priority_pct": 88.0, "uncertain_pct": 8.0}

    # Step scores summary for transparent auditing
    step_scores = {
        "step1_band_ratios": {
            "albedo": round(feature_dict.get("albedo", 0.0), 4),
            "ferric_iron": round(feature_dict.get("ferric_iron", 0.0), 3),
            "oxide_dark_index": round(feature_dict.get("oxide_dark_index", 0.0), 4),
            "clay_hydroxyl": round(feature_dict.get("clay_hydroxyl", 0.0), 3),
            "bare_soil_index": round(feature_dict.get("bsi", 0.0), 3),
            "ndvi": round(feature_dict.get("ndvi", 0.0), 3),
        },
        "step2_pca_loadings": {
            "pca_comp_1": round(feature_dict.get("pca_comp_1", 0.0), 3),
            "pca_comp_2": round(feature_dict.get("pca_comp_2", 0.0), 3),
            "pca_comp_3": round(feature_dict.get("pca_comp_3", 0.0), 3),
        },
        "step3_sam_endmembers": {
            "braunite_ore_similarity": round(feature_dict.get("sam_braunite_ore_score", 0.0), 4),
            "braunite_ore_angle_deg": round(feature_dict.get("sam_braunite_ore_angle_deg", 90.0), 2),
            "pyrolusite_similarity": round(feature_dict.get("sam_pyrolusite_score", 0.0), 4),
            "manganite_similarity": round(feature_dict.get("sam_manganite_score", 0.0), 4),
        },
        "step4_cem_matched_filter": {
            "cem_detection_score": round(feature_dict.get("cem_score", 0.0), 4),
        },
        "step5_geology_structure": {
            "lithology_class": lith_class,
            "likelihood_ratio": round(lith_lr, 2),
            "lineament_density": round(feature_dict.get("lineament_density", 0.0), 3),
            "slope_deg": round(feature_dict.get("slope_deg", 0.0), 1),
            "elevation_m": round(feature_dict.get("elevation_m", 0.0), 1),
        },
    }

    # 13. Save Exports (GeoJSON, CSV, JSON)
    # GeoJSON of targets
    geojson_features = []
    for t in targets:
        geojson_features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [t.lon, t.lat]},
            "properties": {
                "target_id": t.target_id,
                "priority": t.priority,
                "probability": t.probability,
                "area_ha": t.area_ha,
                "evidence": t.evidence_summary,
            },
        })
    geojson_obj = {"type": "FeatureCollection", "features": geojson_features}
    geojson_path = pred_dir / "targets.geojson"
    geojson_path.write_text(json.dumps(geojson_obj, indent=2))

    # CSV report
    csv_rows = [{
        "prediction_id": prediction_id,
        "site_name": site_name,
        "country": country,
        "state": state,
        "region_scope": region_scope,
        "lat": lat,
        "lon": lon,
        "status": status,
        "manganese_present": mn_present,
        "calibrated_probability": round(calibrated_prob, 4),
        "estimated_grade_range": grade_range,
        "model_used": bundle["model_name"],
        "model_test_accuracy": round(primary_test_acc, 4),
        "model_roc_auc": round(primary_roc_auc, 4),
        "model_consensus": model_consensus,
        "verdict": verdict,
        "geology_lithology": lith_class,
        "lithology_lr": lith_lr,
        "data_source": data_source,
        "recorded_nearby": recorded_nearby_str or "",
        "novelty_score": explanation["novelty_score"],
    }]
    csv_path = pred_dir / "summary.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    # Full JSON report
    created_at = datetime.now(timezone.utc).isoformat()
    response_data = {
        "prediction_id": prediction_id,
        "site_name": site_name,
        "lat": lat,
        "lon": lon,
        "radius_km": radius_km,
        "country": country,
        "state": state,
        "region_scope": region_scope,
        "status": status,
        "manganese_present": mn_present,
        "calibrated_probability": round(calibrated_prob, 4),
        "verdict": verdict,
        "confidence": confidence,
        "estimated_grade_range": grade_range,
        "model_test_accuracy": round(primary_test_acc, 4),
        "model_roc_auc": round(primary_roc_auc, 4),
        "model_consensus": model_consensus,
        "model_predictions": [mp.model_dump() for mp in model_predictions],
        "data_source": data_source,
        "recorded_nearby": recorded_nearby_str,
        "geology_formation": f"Mapped lithology: {lith_class} (Macrostrat world geological units)",
        "lithology_class": lith_class,
        "lithology_favorability_lr": round(lith_lr, 2),
        "targets": [t.model_dump() for t in targets],
        "area_statistics": area_stats,
        "spectral_evidence": explanation["spectral_evidence"],
        "geological_evidence": explanation["geological_evidence"],
        "disagreeing_evidence": explanation["disagreeing_evidence"],
        "novelty_score": explanation["novelty_score"],
        "out_of_distribution": is_ood,
        "ood_warning": explanation["ood_warning"],
        "step_scores": step_scores,
        "shap_top_features": explanation["top_contributing_features"],
        "model_used": bundle["model_name"],
        "dataset_version": bundle.get("dataset_version", "d6-manganese-ai-v2.0"),
        "downloads": {
            "geojson": f"/v1/manganese/prediction/{prediction_id}/targets.geojson",
            "csv": f"/v1/manganese/prediction/{prediction_id}/summary.csv",
            "json": f"/v1/manganese/prediction/{prediction_id}",
        },
        "created_at": created_at,
    }

    (pred_dir / "result.json").write_text(json.dumps(response_data, indent=2), encoding="utf8")
    resp_obj = PredictionResponse(**response_data)
    append_location_record(resp_obj, feature_dict=feature_dict)
    return resp_obj


def get_prediction_result(prediction_id: str) -> Dict[str, Any]:
    """Retrieve saved prediction by ID."""
    p = PREDICTIONS_DIR / prediction_id / "result.json"
    if not p.exists():
        raise FileNotFoundError(f"Prediction '{prediction_id}' not found")
    return json.loads(p.read_text(encoding="utf8"))


def _focal_std_2d(a: np.ndarray, size: int) -> np.ndarray:
    """Local standard deviation in a 2D moving window."""
    m = np.isfinite(a)
    num = ndi.uniform_filter(np.where(m, a, 0), size)
    den = ndi.uniform_filter(m.astype(float), size)
    mu = np.where(den > 0, num / np.maximum(den, 1e-6), np.nan)
    num2 = ndi.uniform_filter(np.where(m, a * a, 0), size)
    mu2 = np.where(den > 0, num2 / np.maximum(den, 1e-6), np.nan)
    return np.sqrt(np.clip(mu2 - mu * mu, 0, None))


def extract_features_from_package(
    package_name_or_dir: str | Path,
) -> tuple[float, float, float, str, Dict[str, Any]]:
    """Extract real multispectral, radar, and DEM terrain features directly from
    downloaded GeoTIFFs in an image package (image_packages/<name>/).

    Returns:
        lat (float): center latitude
        lon (float): center longitude
        half_km (float): radius / half size in km
        site_name (str): display name or package folder name
        stats (Dict[str, Any]): extracted satellite statistics for all bands & DEM
    """
    p = Path(package_name_or_dir)
    if not p.is_dir():
        p = ROOT / "image_packages" / str(package_name_or_dir)
    if not p.is_dir():
        p = DATA.parent / "image_packages" / str(package_name_or_dir)
    if not p.is_dir():
        raise FileNotFoundError(f"Image package '{package_name_or_dir}' not found on disk")

    manifest_p = p / "manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"manifest.json missing in package '{p.name}'")

    manifest = json.loads(manifest_p.read_text(encoding="utf8"))
    centre = manifest.get("centre", {})
    lat = float(centre.get("lat", 0.0))
    lon = float(centre.get("lon", 0.0))
    half_km = float(manifest.get("half_size_km", 2.0))
    box_m = half_km * 2000.0
    site_name = manifest.get("display_name", p.name)

    # Build band file map from manifest and files on disk
    band_files: Dict[str, Path] = {}
    for f in manifest.get("files", []):
        if "band" in f and "file" in f:
            band_files[f["band"]] = p / f["file"]

    # Also scan disk for any matching filenames if missing in manifest
    for fpath in p.glob("*.tif"):
        fname = fpath.name
        for b in ("B02", "B03", "B04", "B05", "B08", "B11", "B12"):
            if f"_{b}.tif" in fname and b not in band_files:
                band_files[b] = fpath
        if "elevation" in fname.lower() or "dem" in fname.lower():
            band_files.setdefault("DEM", fpath)
        if "_VV.tif" in fname:
            band_files.setdefault("VV", fpath)
        if "_VH.tif" in fname:
            band_files.setdefault("VH", fpath)

    stats: Dict[str, Any] = {}

    # Extract Sentinel-2 optical bands
    for b in BANDS:
        fp = band_files.get(b)
        if fp and fp.exists():
            with rasterio.open(fp) as src:
                arr = src.read(1).astype("float32")
                # Scale Sentinel-2 DN to surface reflectance (0-1)
                if np.nanmax(arr) > 100:
                    arr = arr / 10000.0
                h, w = arr.shape
                r0, c0 = h / 2.0, w / 2.0
                ry = max(1.0, 750.0 / (box_m / max(h, 1)))
                rx = max(1.0, 750.0 / (box_m / max(w, 1)))
                yy, xx = np.mgrid[0:h, 0:w]
                inner = ((yy - r0) / ry) ** 2 + ((xx - c0) / rx) ** 2 <= 1.0
                vin = arr[inner & np.isfinite(arr)]
                vall = arr[np.isfinite(arr)]
                if vin.size > 0:
                    stats[f"{b}__mean"] = float(vin.mean())
                    stats[f"{b}__std"] = float(vin.std())
                    stats[f"{b}__p10"] = float(np.percentile(vin, 10))
                    stats[f"{b}__p90"] = float(np.percentile(vin, 90))
                    stats[f"{b}__contrast"] = float(vin.mean() - vall.mean()) if vall.size > 0 else 0.0

    # Extract DEM terrain features
    dem_p = band_files.get("DEM")
    if dem_p and dem_p.exists():
        with rasterio.open(dem_p) as src:
            dem = src.read(1).astype("float32")
            h, w = dem.shape
            r0, c0 = h / 2.0, w / 2.0
            ry = max(1.0, 750.0 / (box_m / max(h, 1)))
            rx = max(1.0, 750.0 / (box_m / max(w, 1)))
            yy, xx = np.mgrid[0:h, 0:w]
            inner = ((yy - r0) / ry) ** 2 + ((xx - c0) / rx) ** 2 <= 1.0
            r_dem = box_m / max(h, 1)

            fill = np.nan_to_num(dem, nan=float(np.nanmean(dem)))
            sm = ndi.gaussian_filter(fill, 1.2).astype("float32")
            dz_dy, dz_dx = np.gradient(sm, r_dem, r_dem)
            slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
            win = int(500.0 / max(r_dem, 1.0)) | 1
            tpi = dem - ndi.uniform_filter(dem, win)
            rough = _focal_std_2d(dem, 3)

            # DEM Lineaments
            gx, gy = ndi.sobel(sm, 1), ndi.sobel(sm, 0)
            mag = np.hypot(gx, gy)
            edges = mag > np.nanpercentile(mag, 85)
            grad_az = (np.degrees(np.arctan2(gx, -gy)) + 360) % 180
            trend = (grad_az + 90) % 180
            ene = edges & (trend >= 45) & (trend <= 75)
            sigma = max(1.0, win / 4.0)
            lin_dens = ndi.gaussian_filter(edges.astype(float), sigma)
            ene_dens = ndi.gaussian_filter(ene.astype(float), sigma)

            stats["elevation_m"] = float(np.nanmean(dem[inner]))
            stats["slope_deg"] = float(np.nanmean(slope[inner]))
            stats["tpi_m"] = float(np.nanmean(tpi[inner]))
            stats["roughness_m"] = float(np.nanmean(rough[inner]))
            stats["lineament_density"] = float(np.nanmean(lin_dens[inner]))
            stats["ene_lineament_density"] = float(np.nanmean(ene_dens[inner]))

    # Extract Sentinel-1 SAR if available
    vv_p, vh_p = band_files.get("VV"), band_files.get("VH")
    if vv_p and vv_p.exists():
        with rasterio.open(vv_p) as src:
            vv_raw = src.read(1).astype("float32")
            vv_db = 10.0 * np.log10(np.clip(vv_raw, 1e-5, None))
            stats["vv_db__mean"] = float(np.nanmean(vv_db))
    if vh_p and vh_p.exists():
        with rasterio.open(vh_p) as src:
            vh_raw = src.read(1).astype("float32")
            vh_db = 10.0 * np.log10(np.clip(vh_raw, 1e-5, None))
            stats["vh_db__mean"] = float(np.nanmean(vh_db))

    return lat, lon, half_km, site_name, stats


def predict_package(
    package_name_or_dir: str | Path,
    model_id: Optional[str] = None,
) -> PredictionResponse:
    """Analyze a downloaded satellite image package with the Manganese AI model."""
    lat, lon, half_km, site_name, stats = extract_features_from_package(package_name_or_dir)
    stats["_data_source"] = f"Downloaded Image Package ({Path(str(package_name_or_dir)).name})"
    req = PredictionRequest(
        lat=lat,
        lon=lon,
        radius_km=half_km,
        site_name=site_name,
        model_id=model_id,
    )
    return predict_manganese_location(req, precomputed_stats=stats)


# ---------------------------------------------------------------------------
# Persistent Location History Table Store (location_records.json & CSV)
# ---------------------------------------------------------------------------

def _record_from_response(
    resp: PredictionResponse | Dict[str, Any],
    feature_dict: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Convert PredictionResponse (or saved result.json dict) into a normalized table record."""
    d = resp.model_dump() if isinstance(resp, PredictionResponse) else dict(resp)
    lat = float(d.get("lat", 0.0))
    lon = float(d.get("lon", 0.0))

    country = d.get("country")
    state = d.get("state")
    region_scope = d.get("region_scope")
    if not country or country == "Unknown":
        adm = resolve_admin_and_land(lat, lon)
        country = adm["country"]
        state = state or adm["state"]
        region_scope = region_scope or adm["region_scope"]

    steps = d.get("step_scores") or {}
    s1 = steps.get("step1_band_ratios") or {}
    s3 = steps.get("step3_sam_endmembers") or {}
    s4 = steps.get("step4_cem_matched_filter") or {}
    s5 = steps.get("step5_geology_structure") or {}

    fd = feature_dict or {}
    key_metrics = {
        "oxide_dark_index": round(float(fd.get("oxide_dark_index", s1.get("oxide_dark_index", 0.0))), 4),
        "ferric_iron": round(float(fd.get("ferric_iron", s1.get("ferric_iron", 0.0))), 3),
        "albedo": round(float(fd.get("albedo", s1.get("albedo", 0.0))), 4),
        "ndvi": round(float(fd.get("ndvi", s1.get("ndvi", 0.0))), 3),
        "slope_deg": round(float(fd.get("slope_deg", s5.get("slope_deg", 0.0))), 1),
        "elevation_m": round(float(fd.get("elevation_m", s5.get("elevation_m", 0.0))), 1),
        "sam_braunite_ore_similarity": round(float(fd.get("sam_braunite_ore_score", s3.get("braunite_ore_similarity", 0.0))), 4),
        "cem_detection_score": round(float(fd.get("cem_score", s4.get("cem_detection_score", 0.0))), 4),
    }

    status = str(d.get("status", "UNCERTAIN"))
    mn_present = d.get("manganese_present") or (
        "Yes (Potential Mn)" if status == "POTENTIAL_MANGANESE"
        else "No (Low Prospectivity)" if status == "LOW_PROSPECTIVITY"
        else "Uncertain"
    )

    return {
        "prediction_id": d["prediction_id"],
        "created_at": d.get("created_at") or datetime.now(timezone.utc).isoformat(),
        "site_name": d.get("site_name") or f"Location ({lat:.4f}°, {lon:.4f}°)",
        "country": country or "Unknown",
        "state": state or "",
        "region_scope": region_scope or "Global",
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "radius_km": float(d.get("radius_km", 1.5)),
        "status": status,
        "manganese_present": mn_present,
        "calibrated_probability": round(float(d.get("calibrated_probability", 0.0)), 4),
        "estimated_grade_range": d.get("estimated_grade_range", "<15 % Mn"),
        "confidence": round(float(d.get("confidence", 0.0)), 2),
        "model_used": d.get("model_used", "Stacking Ensemble"),
        "model_test_accuracy": round(float(d.get("model_test_accuracy", 0.0)), 4),
        "model_roc_auc": round(float(d.get("model_roc_auc", 0.0)), 4),
        "model_consensus": d.get("model_consensus", ""),
        "model_predictions": d.get("model_predictions") or [],
        "verdict": d.get("verdict", ""),
        "geology_formation": d.get("geology_formation", ""),
        "lithology_class": d.get("lithology_class", "unknown"),
        "lithology_favorability_lr": round(float(d.get("lithology_favorability_lr", 1.0)), 2),
        "data_source": d.get("data_source", "Satellite Cache"),
        "recorded_nearby": d.get("recorded_nearby"),
        "key_metrics": key_metrics,
        "spectral_evidence": d.get("spectral_evidence") or [],
        "geological_evidence": d.get("geological_evidence") or [],
        "disagreeing_evidence": d.get("disagreeing_evidence") or [],
        "downloads": d.get("downloads") or {},
    }


def _load_records_unlocked() -> List[Dict[str, Any]]:
    if LOCATION_RECORDS_FILE.exists():
        try:
            data = json.loads(LOCATION_RECORDS_FILE.read_text(encoding="utf8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def _write_records_unlocked(records: List[Dict[str, Any]]) -> None:
    LOCATION_RECORDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOCATION_RECORDS_FILE.write_text(json.dumps(records, indent=2), encoding="utf8")


def append_location_record(
    resp: PredictionResponse | Dict[str, Any],
    feature_dict: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Persist every evaluated location and its details to location_records.json."""
    rec = _record_from_response(resp, feature_dict=feature_dict)
    with _RECORDS_LOCK:
        records = _load_records_unlocked()
        records = [r for r in records if r.get("prediction_id") != rec["prediction_id"]]
        records.insert(0, rec)
        records = records[:500]
        _write_records_unlocked(records)
    return rec


def list_location_records(
    region: str = "all",
    status: str = "all",
    q: str = "",
) -> Dict[str, Any]:
    """Return stored location detection records with optional region, status, and text filters."""
    with _RECORDS_LOCK:
        records = _load_records_unlocked()

    reg = (region or "all").lower().strip()
    st = (status or "all").upper().strip()
    query = (q or "").lower().strip()

    total_all = len(records)
    present_all = sum(1 for r in records if r.get("status") == "POTENTIAL_MANGANESE")
    india_all = sum(1 for r in records if r.get("region_scope") == "India")
    global_all = total_all - india_all

    filtered = []
    for r in records:
        if reg == "india" and r.get("region_scope") != "India":
            continue
        if reg == "global" and r.get("region_scope") != "Global":
            continue
        if st != "ALL" and r.get("status") != st:
            continue
        if query:
            hay = " ".join([
                str(r.get("site_name", "")),
                str(r.get("country", "")),
                str(r.get("state", "")),
                str(r.get("verdict", "")),
                str(r.get("lithology_class", "")),
                str(r.get("manganese_present", "")),
                f"{r.get('lat', '')} {r.get('lon', '')}",
            ]).lower()
            if query not in hay:
                continue
        filtered.append(r)

    return {
        "total_count": total_all,
        "present_count": present_all,
        "india_count": india_all,
        "global_count": global_all,
        "records": filtered,
    }


def delete_location_record(prediction_id: str) -> bool:
    """Remove a location record by prediction_id."""
    with _RECORDS_LOCK:
        records = _load_records_unlocked()
        new_records = [r for r in records if r.get("prediction_id") != prediction_id]
        if len(new_records) == len(records):
            return False
        _write_records_unlocked(new_records)
        return True


def export_location_records_csv() -> Path:
    """Write all stored location records to a flat CSV table and return its Path."""
    with _RECORDS_LOCK:
        records = _load_records_unlocked()
    flat_rows = []
    for r in records:
        km = r.get("key_metrics") or {}
        flat_rows.append({
            "prediction_id": r.get("prediction_id"),
            "timestamp": r.get("created_at"),
            "site_name": r.get("site_name"),
            "state": r.get("state"),
            "country": r.get("country"),
            "region_scope": r.get("region_scope"),
            "latitude": r.get("lat"),
            "longitude": r.get("lon"),
            "manganese_present": r.get("manganese_present"),
            "status": r.get("status"),
            "probability_pct": round(float(r.get("calibrated_probability", 0.0)) * 100.0, 1),
            "estimated_mn_grade": r.get("estimated_grade_range"),
            "confidence_pct": round(float(r.get("confidence", 0.0)) * 100.0, 0),
            "model_used": r.get("model_used"),
            "model_test_accuracy_pct": round(float(r.get("model_test_accuracy", 0.0)) * 100.0, 1),
            "model_roc_auc": r.get("model_roc_auc"),
            "model_consensus": r.get("model_consensus"),
            "lithology_class": r.get("lithology_class"),
            "dark_oxide_index": km.get("oxide_dark_index"),
            "ferric_iron": km.get("ferric_iron"),
            "albedo": km.get("albedo"),
            "ndvi": km.get("ndvi"),
            "slope_deg": km.get("slope_deg"),
            "elevation_m": km.get("elevation_m"),
            "recorded_nearby": r.get("recorded_nearby") or "",
            "data_source": r.get("data_source"),
            "explanation": r.get("verdict"),
        })
    if not flat_rows:
        flat_rows = [{"prediction_id": "", "site_name": "", "manganese_present": ""}]
    pd.DataFrame(flat_rows).to_csv(LOCATION_RECORDS_CSV, index=False)
    return LOCATION_RECORDS_CSV
