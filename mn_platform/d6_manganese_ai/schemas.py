"""Pydantic schemas and data contracts for Manganese AI Model Training & Detection."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DepositRecord(BaseModel):
    deposit_id: str
    name: str
    lat: float
    lon: float
    label: int = Field(..., description="1 = verified manganese, 0 = verified non-mineralized or other commodity")
    kind: str = Field(..., description="'mn', 'other', 'ground', or 'india_check'")
    country: str
    state_province: Optional[str] = None
    district: Optional[str] = None
    geological_formation: Optional[str] = None
    mineralization_type: Optional[str] = None
    known_minerals: Optional[str] = None
    mn_concentration_pct: Optional[str] = None
    source_name: str
    location_accuracy: str
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    spatial_group: str


class DatasetSummaryResponse(BaseModel):
    total_samples: int
    verified_manganese_deposits: int
    verified_negative_samples: int
    other_mineral_mines: int
    barren_ground_samples: int
    india_fixed_checks: int
    unlabelled_background_available: bool = True
    feature_count: int
    dataset_version: str
    quality_status: str
    data_sources: List[Dict[str, Any]]
    spatial_groups_count: int
    storage_path: str


class TrainRequest(BaseModel):
    model_id: str = Field("ensemble", description="'rf', 'xgb', 'logreg', 'svm', 'cnn', 'ensemble'")
    spatial_split: bool = Field(True, description="Grouped spatial hold-out (prevents geographic leakage)")
    test_size: float = Field(0.30, ge=0.1, le=0.5)
    random_state: int = 42
    hyperparameters: Optional[Dict[str, Any]] = None


class ConfusionMatrix(BaseModel):
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int


class EvaluationMetrics(BaseModel):
    model_id: str
    model_name: str
    train_accuracy: float
    test_accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    pr_auc: float
    false_positive_rate: float
    false_negative_rate: float
    confusion_matrix: ConfusionMatrix
    spatial_holdout_auc_vs_other: float
    spatial_holdout_auc_vs_ground: float
    india_holdout_auc: float
    n_train: int
    n_test: int
    sample_split_type: str = "70/30 spatially independent group split"


class ModelCard(BaseModel):
    model_id: str
    model_name: str
    version: str
    status: str = Field("not_trained", description="'trained', 'not_trained', 'unavailable'")
    algorithm_family: str
    dataset_version: str
    last_trained: Optional[str] = None
    is_selected: bool = False
    metrics: Optional[EvaluationMetrics] = None
    description: str
    data_requirements_met: bool = True


class ModelComparisonResponse(BaseModel):
    models: List[ModelCard]
    best_model_id: str
    selection_criterion: str
    recommendation: str


class SelectModelRequest(BaseModel):
    model_id: str = Field(..., description="'rf', 'xgb', 'logreg', 'svm', 'cnn', 'ensemble'")


class PrepareFeaturesResponse(BaseModel):
    status: str
    total_samples: int
    features_count: int
    feature_columns: List[str]
    parquet_path: str


class PackagePredictRequest(BaseModel):
    package_name: str = Field(..., description="Name of the image package folder in image_packages/")
    model_id: Optional[str] = Field(None, description="Optional: specific model to use, defaults to selected")


class PredictionRequest(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    radius_km: float = Field(1.5, ge=0.5, le=10.0)
    model_id: Optional[str] = Field(None, description="Optional: specific model to use, defaults to selected")
    site_name: Optional[str] = ""
    bands: Optional[Dict[str, float]] = Field(None, description="Optional direct reflectance values B02..B12 (0-1)")
    aoi_polygon: Optional[Dict[str, Any]] = None


class TargetFeature(BaseModel):
    target_id: str
    lat: float
    lon: float
    priority: str = Field(..., description="'HIGH', 'MODERATE', 'LOW', 'UNCERTAIN'")
    probability: float
    area_ha: float
    evidence_summary: str


class ModelPredictionItem(BaseModel):
    model_id: str
    model_name: str
    test_accuracy: float
    roc_auc: float
    india_holdout_auc: float = 0.0
    probability: float
    status: str
    manganese_present: str
    estimated_grade_range: str


class PredictionResponse(BaseModel):
    prediction_id: str
    site_name: str
    lat: float
    lon: float
    radius_km: float
    country: str = "Unknown"
    state: str = ""
    region_scope: str = "Global"
    status: str = Field(..., description="'POTENTIAL_MANGANESE', 'LOW_PROSPECTIVITY', 'UNCERTAIN', 'OUT_OF_DISTRIBUTION'")
    manganese_present: str = "Uncertain"
    calibrated_probability: float
    verdict: str
    confidence: float
    estimated_grade_range: str
    model_test_accuracy: float = 0.0
    model_roc_auc: float = 0.0
    model_consensus: str = ""
    model_predictions: List[ModelPredictionItem] = Field(default_factory=list)
    data_source: str = ""
    recorded_nearby: Optional[str] = None
    geology_formation: str
    lithology_class: str
    lithology_favorability_lr: float
    targets: List[TargetFeature]
    area_statistics: Dict[str, float]
    spectral_evidence: List[str]
    geological_evidence: List[str]
    disagreeing_evidence: List[str]
    novelty_score: float
    out_of_distribution: bool
    ood_warning: Optional[str] = None
    step_scores: Dict[str, Any]
    shap_top_features: Optional[List[Dict[str, Any]]] = None
    model_used: str
    dataset_version: str
    downloads: Dict[str, str]
    created_at: str


class StoredLocationRecord(BaseModel):
    prediction_id: str
    created_at: str
    site_name: str
    country: str = "Unknown"
    state: str = ""
    region_scope: str = "Global"
    lat: float
    lon: float
    radius_km: float = 1.5
    status: str
    manganese_present: str
    calibrated_probability: float
    estimated_grade_range: str
    confidence: float
    model_used: str
    model_test_accuracy: float = 0.0
    model_roc_auc: float = 0.0
    model_consensus: str = ""
    model_predictions: List[Dict[str, Any]] = Field(default_factory=list)
    verdict: str
    geology_formation: str = ""
    lithology_class: str = "unknown"
    lithology_favorability_lr: float = 1.0
    data_source: str = ""
    recorded_nearby: Optional[str] = None
    key_metrics: Dict[str, float] = Field(default_factory=dict)
    spectral_evidence: List[str] = Field(default_factory=list)
    geological_evidence: List[str] = Field(default_factory=list)
    disagreeing_evidence: List[str] = Field(default_factory=list)
    downloads: Dict[str, str] = Field(default_factory=dict)


class LocationsHistoryResponse(BaseModel):
    total_count: int
    present_count: int
    india_count: int
    global_count: int
    records: List[StoredLocationRecord]


class FeatureImportanceResponse(BaseModel):
    model_id: str
    model_name: str
    method: str
    feature_names: List[str]
    importances: List[float]
    top_spectral: List[Dict[str, Any]]
    top_band_ratios: List[Dict[str, Any]]
    top_geological: List[Dict[str, Any]]
