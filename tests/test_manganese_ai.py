"""Comprehensive Test Suite for Manganese AI Machine Learning Detection Module (D6).

Validates:
  1. Feature extraction correctness (band ratios, PCA, SAM, CEM, Geological LRs)
  2. Ground-truth dataset integrity (verified coordinates, labels, zero target leakage)
  3. Spatially independent 70/30 train/test split (zero geographic leakage)
  4. Model training and persistence for all architectures (RF, XGB, LogReg, SVM, CNN, Ensemble)
  5. Evaluation metrics and confusion matrix validation
  6. Model explainability (SHAP global importances & 6 scientific questions)
  7. Scientific safety constraints (no underground tonnage claims, OOD detection)
  8. Full FastAPI REST API gateway endpoints (/v1/manganese/*)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mn_platform.api import app
from mn_platform.d6_manganese_ai import (
    load_ground_truth,
    get_ground_truth_summary,
    build_full_dataset,
    get_feature_columns,
    get_spatial_train_test_split,
    list_trained_models,
    get_model_card,
    compare_all_models,
    get_feature_importance_breakdown,
    predict_manganese_location,
    get_prediction_result,
    select_model,
)
from mn_platform.d6_manganese_ai.band_ratios import compute_band_ratios_df
from mn_platform.d6_manganese_ai.pca import GeologicalPCA
from mn_platform.d6_manganese_ai.sam import SpectralAngleMapper, MINERAL_REFERENCE_SPECTRA
from mn_platform.d6_manganese_ai.cem import ConstrainedEnergyMinimization
from mn_platform.d6_manganese_ai.explainability import ModelExplainer
from mn_platform.d6_manganese_ai.schemas import (
    PredictionRequest,
    TrainRequest,
    SelectModelRequest,
    PackagePredictRequest,
)
from mn_platform.d6_manganese_ai.train import AI_MODELS_DIR, load_model_bundle


client = TestClient(app)


# ---------------------------------------------------------------------------
# 1. Ground Truth Dataset & Integrity Tests
# ---------------------------------------------------------------------------

def test_ground_truth_integrity():
    """Verify ground truth dataset contains verified manganese deposits and negatives."""
    df = load_ground_truth()
    assert len(df) >= 500, f"Expected at least 500 ground truth samples, got {len(df)}"

    # Required columns
    required_cols = {"name", "lat", "lon", "label", "kind", "country", "source_name", "confidence", "spatial_group"}
    assert required_cols.issubset(set(df.columns)), f"Missing required columns in ground truth: {required_cols - set(df.columns)}"

    # Verify labels are strictly binary (0 or 1)
    assert set(df["label"].unique()).issubset({0, 1}), "Ground truth labels must be binary {0, 1}"

    # Verify coordinates are valid geographic ranges
    assert (df["lat"] >= -90.0).all() and (df["lat"] <= 90.0).all(), "Invalid latitude values found"
    assert (df["lon"] >= -180.0).all() and (df["lon"] <= 180.0).all(), "Invalid longitude values found"

    # Verify key verified Indian manganese deposits are included
    names = df["name"].str.lower().tolist()
    assert any("bharweli" in n for n in names), "Bharweli deposit missing from ground truth"
    assert any("ukwa" in n for n in names), "Ukwa deposit missing from ground truth"
    assert any("tirodi" in n for n in names), "Tirodi deposit missing from ground truth"

    # Verify negative controls are included
    assert (df["label"] == 0).sum() >= 200, "Insufficient negative control samples"


def test_dataset_summary_contract():
    """Verify ground truth summary API output matches schema."""
    summary = get_ground_truth_summary()
    assert summary.total_samples >= 500
    assert summary.verified_manganese_deposits >= 200
    assert summary.verified_negative_samples >= 300
    assert summary.feature_count >= 40
    assert len(summary.data_sources) >= 5
    assert summary.unlabelled_background_available is True


# ---------------------------------------------------------------------------
# 2. Feature Extraction & Zero-Leakage Checks
# ---------------------------------------------------------------------------

def test_zero_target_leakage():
    """Verify that coordinates, names, and spatial distances are NEVER in feature columns."""
    feature_cols = get_feature_columns()

    forbidden_patterns = [
        "lat", "latitude", "lon", "longitude", "x_coord", "y_coord",
        "name", "site_name", "deposit_name", "distance_to_known", "spatial_group", "label"
    ]

    for col in feature_cols:
        col_lower = col.lower()
        for forbidden in forbidden_patterns:
            assert forbidden != col_lower, f"Target leakage violation: '{col}' is present in feature matrix!"


def test_band_ratios_computation():
    """Verify mineral alteration band ratios are calculated accurately."""
    sample_df = {
        "B02": np.array([0.08, 0.15]),
        "B03": np.array([0.10, 0.18]),
        "B04": np.array([0.12, 0.22]),
        "B08": np.array([0.25, 0.35]),
        "B11": np.array([0.22, 0.28]),
        "B12": np.array([0.18, 0.20]),
    }
    ratios = compute_band_ratios_df(sample_df)

    expected_indices = [
        "ferric_iron", "ferrous_iron", "clay_hydroxyl",
        "oxide_dark_index", "bsi", "ndvi", "ndwi", "albedo", "swir_ratio"
    ]
    for idx in expected_indices:
        assert idx in ratios.columns, f"Missing expected mineral index: {idx}"
        assert np.all(np.isfinite(ratios[idx])), f"Non-finite values found in {idx}"


def test_pca_decomposition():
    """Verify geological PCA fits on spectral features and preserves variance."""
    X_spec = np.random.RandomState(42).uniform(0.05, 0.5, size=(100, 10))
    feature_names = [f"band_{i}" for i in range(10)]

    pca_model = GeologicalPCA(n_components=5)
    X_pca = pca_model.fit_transform(X_spec, feature_names)

    assert X_pca.shape == (100, 5)
    assert np.all(np.isfinite(X_pca))
    assert len(pca_model.explained_variance_ratio_) == 5
    assert np.sum(pca_model.explained_variance_ratio_) <= 1.0


def test_sam_and_cem_metrics():
    """Verify SAM and CEM mineral detection functions on synthetic spectra."""
    test_spectrum = np.array([0.06, 0.08, 0.09, 0.09, 0.10, 0.12, 0.11])
    bands = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]

    sam = SpectralAngleMapper()
    angles = sam.compute_angles(test_spectrum)
    scores = sam.compute_similarity_scores(test_spectrum)

    assert "pyrolusite" in angles
    assert "sam_pyrolusite_score" in scores
    assert 0.0 <= scores["sam_pyrolusite_score"][0] <= 1.0
    assert 0.0 <= angles["pyrolusite"][0] <= np.pi / 2.0

    # CEM check
    X_bg = np.random.RandomState(42).uniform(0.05, 0.4, size=(50, len(bands)))
    cem = ConstrainedEnergyMinimization(target_spectrum=MINERAL_REFERENCE_SPECTRA["pyrolusite"])
    cem.fit(X_bg)
    score = cem.score(test_spectrum)
    assert np.isfinite(score[0])


# ---------------------------------------------------------------------------
# 3. Spatial Independence & Hold-Out Validation
# ---------------------------------------------------------------------------

def test_spatial_split_independence():
    """Verify that train and test sets have strict spatial separation (zero region leakage)."""
    df = build_full_dataset()
    train_df, test_df, india_checks = get_spatial_train_test_split(
        df, test_size=0.30, random_state=42
    )

    train_groups = set(train_df["group"])
    test_groups = set(test_df["group"])

    # Overlap MUST be empty to ensure spatial generalization
    overlap = train_groups.intersection(test_groups)
    assert len(overlap) == 0, f"Spatial leakage detected! Overlapping regions in train and test: {overlap}"

    # Verify class distribution
    assert (train_df["label"] == 1).sum() > 0 and (train_df["label"] == 0).sum() > 0
    assert (test_df["label"] == 1).sum() > 0 and (test_df["label"] == 0).sum() > 0


# ---------------------------------------------------------------------------
# 4. Trained Models, Metrics, and Persistence
# ---------------------------------------------------------------------------

def test_trained_models_availability():
    """Verify that the required model cards are saved and contain valid metrics."""
    models = list_trained_models()
    assert len(models) == 6

    model_ids = {m.model_id for m in models}
    expected_ids = {"rf", "xgb", "logreg", "svm", "cnn", "ensemble"}
    assert model_ids == expected_ids

    # Check that trained models have test metrics
    for m in models:
        if m.status == "trained":
            assert m.metrics is not None
            assert 0.0 <= m.metrics.test_accuracy <= 1.0
            assert 0.0 <= m.metrics.roc_auc <= 1.0
            cm = m.metrics.confusion_matrix
            assert cm.true_negative + cm.false_positive + cm.false_negative + cm.true_positive == m.metrics.n_test


def test_ensemble_and_rf_performance():
    """Ensure top models achieve strong India holdout discrimination and positive spatial performance."""
    rf_card = get_model_card("rf")
    xgb_card = get_model_card("xgb")
    ens_card = get_model_card("ensemble")

    for card in [rf_card, xgb_card, ens_card]:
        if card.status == "trained" and card.metrics:
            assert card.metrics.india_holdout_auc >= 0.85, f"{card.model_name} India holdout below benchmark: {card.metrics.india_holdout_auc}"
            assert card.metrics.test_accuracy >= 0.55, f"{card.model_name} test accuracy below benchmark: {card.metrics.test_accuracy}"


def test_model_explainability():
    """Verify ModelExplainer computes global feature importances."""
    expl_resp = get_feature_importance_breakdown("rf")
    assert expl_resp.model_id == "rf"
    assert len(expl_resp.feature_names) == len(expl_resp.importances)
    assert len(expl_resp.top_spectral) > 0
    assert len(expl_resp.top_band_ratios) > 0
    assert len(expl_resp.top_geological) > 0


# ---------------------------------------------------------------------------
# 5. Prediction Pipeline & Scientific Safety Constraints
# ---------------------------------------------------------------------------

def test_prediction_known_manganese_location():
    """Predict prospectivity for a verified manganese location (Bharweli Mine)."""
    req = PredictionRequest(
        lat=21.8480,
        lon=80.2260,
        radius_km=1.5,
        site_name="Bharweli Mine Area",
        model_id="ensemble",
    )
    res = predict_manganese_location(req)

    assert res.prediction_id.startswith("PRED_")
    assert res.status in ["POTENTIAL_MANGANESE", "UNCERTAIN"]
    assert 0.0 <= res.calibrated_probability <= 1.0
    assert len(res.spectral_evidence) > 0
    assert len(res.geological_evidence) > 0
    assert "targets" in res.model_dump()
    assert res.out_of_distribution is False or res.ood_warning is not None

    # Scientific safety constraint: satellite alone MUST NOT predict physical underground ore tonnage
    assert "tonnes" not in res.verdict.lower(), "Violated scientific constraint: Claimed tonnage without drillhole data"
    assert "tons" not in res.verdict.lower(), "Violated scientific constraint: Claimed tonnage without drillhole data"


def test_prediction_barren_negative_location():
    """Predict prospectivity for a known non-mineralized location (Thar Desert)."""
    req = PredictionRequest(
        lat=26.9500,
        lon=70.8500,
        radius_km=1.5,
        site_name="Thar Desert Sand Dunes",
        model_id="ensemble",
    )
    res = predict_manganese_location(req)

    assert res.status in ["LOW_PROSPECTIVITY", "UNCERTAIN", "OUT_OF_DISTRIBUTION"]
    # Probability should be low or uncertain for barren sand
    assert res.calibrated_probability <= 0.60, f"Expected low probability for barren desert, got {res.calibrated_probability}"


# ---------------------------------------------------------------------------
# 6. REST API Endpoints Verification
# ---------------------------------------------------------------------------
from mn_platform.api import (
    dataset_summary,
    list_models,
    model_evaluation,
    compare_models,
    set_active_model,
    model_feature_importance,
    predict_manganese,
    predict_package_endpoint,
    get_prediction,
    download_prediction_targets,
    download_prediction_csv,
    manganese_locations_history,
    export_locations_history_csv,
    remove_location_history_record,
)


def test_api_dataset_summary():
    """GET /v1/manganese/dataset-summary"""
    summary = dataset_summary()
    assert summary.total_samples >= 500
    assert len(summary.data_sources) >= 5
    assert summary.verified_manganese_deposits >= 200


def test_api_models_list():
    """GET /v1/manganese/models"""
    cards = list_models()
    assert isinstance(cards, list)
    assert len(cards) == 6


def test_api_model_evaluation():
    """GET /v1/manganese/evaluation/rf"""
    card = model_evaluation("rf")
    assert card.model_id == "rf"
    assert card.status == "trained"
    assert card.metrics is not None


def test_api_compare_models():
    """POST /v1/manganese/compare-models"""
    res = compare_models()
    assert len(res.models) == 6
    assert res.best_model_id in ["rf", "xgb", "ensemble", "svm", "logreg", "cnn"]
    assert len(res.recommendation) > 0


def test_api_select_model():
    """POST /v1/manganese/select-model"""
    res1 = set_active_model(SelectModelRequest(model_id="rf"))
    assert res1["selected_model_id"] == "rf"

    res2 = set_active_model(SelectModelRequest(model_id="ensemble"))
    assert res2["selected_model_id"] == "ensemble"


def test_api_feature_importance():
    """GET /v1/manganese/feature-importance/rf"""
    data = model_feature_importance("rf")
    assert len(data.top_spectral) > 0
    assert len(data.top_band_ratios) > 0
    assert len(data.top_geological) > 0


def test_api_predict_and_download():
    """POST /v1/manganese/predict and download artifacts."""
    req = PredictionRequest(
        lat=21.9700,
        lon=80.4700,
        radius_km=1.5,
        site_name="Ukwa Test Prediction",
        model_id="ensemble",
    )
    res = predict_manganese(req)
    assert res.prediction_id.startswith("PRED_")

    # Retrieve full report
    saved = get_prediction(res.prediction_id)
    assert saved["prediction_id"] == res.prediction_id
    assert "status" in saved
    assert "calibrated_probability" in saved

    # Verify download files exist
    resp_geo = download_prediction_targets(res.prediction_id)
    assert Path(resp_geo.path).exists()

    resp_csv = download_prediction_csv(res.prediction_id)
    assert Path(resp_csv.path).exists()


def test_api_predict_package():
    """POST /v1/manganese/predict-package on real Sentinel-2 Mansar mine package."""
    req = PackagePredictRequest(package_name="Mansar_mine_Nagpur")
    res = predict_package_endpoint(req)
    assert res.prediction_id.startswith("PRED_")
    assert res.status == "POTENTIAL_MANGANESE"
    assert res.calibrated_probability >= 0.70
    assert "35–50 % Mn" in res.estimated_grade_range or "25–35 % Mn" in res.estimated_grade_range
    assert len(res.spectral_evidence) > 0
    assert res.step_scores["step1_band_ratios"]["albedo"] <= 0.20


def test_api_global_india_click_and_locations_history_table():
    """Verify Global & India location clicks return all models' accuracy and store to persistent table."""
    # 1. India location click
    res_in = predict_manganese(PredictionRequest(lat=21.8480, lon=80.2260, radius_km=1.5, site_name="Bharweli Click Test"))
    assert res_in.region_scope == "India"
    assert res_in.country == "India"
    assert res_in.model_test_accuracy > 0.0
    assert len(res_in.model_predictions) == 6
    assert len(res_in.model_consensus) > 0

    # 2. Global location click (South Africa)
    res_gl = predict_manganese(PredictionRequest(lat=-27.2500, lon=22.9500, radius_km=1.5))
    assert res_gl.region_scope == "Global"
    assert res_gl.country == "South Africa"
    assert len(res_gl.model_predictions) == 6

    # 3. Ocean click guard
    res_oc = predict_manganese(PredictionRequest(lat=5.0, lon=72.0, radius_km=1.5, site_name="Ocean Test"))
    assert res_oc.status == "LOW_PROSPECTIVITY"
    assert res_oc.calibrated_probability <= 0.05
    assert "Water" in res_oc.manganese_present or "Ocean" in res_oc.manganese_present

    # 4. Stored Locations History Table + Filters + CSV Export + Delete
    hist_all = manganese_locations_history(region="all", status="all", q="")
    ids_all = {r["prediction_id"] for r in hist_all["records"]}
    assert res_in.prediction_id in ids_all
    assert res_gl.prediction_id in ids_all
    assert res_oc.prediction_id in ids_all

    hist_in = manganese_locations_history(region="india", status="all", q="Bharweli")
    assert any(r["prediction_id"] == res_in.prediction_id for r in hist_in["records"])

    hist_gl = manganese_locations_history(region="global", status="all", q="South Africa")
    assert any(r["prediction_id"] == res_gl.prediction_id for r in hist_gl["records"])

    csv_resp = export_locations_history_csv()
    assert Path(csv_resp.path).exists()

    # Delete ocean test entry cleanly
    del_res = remove_location_history_record(res_oc.prediction_id)
    assert del_res["status"] == "deleted"
