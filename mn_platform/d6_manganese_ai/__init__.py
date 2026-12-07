"""Manganese AI Model Training & Detection Module (D6)."""
from __future__ import annotations

from .ground_truth import load_ground_truth, get_ground_truth_summary
from .dataset_builder import build_full_dataset, get_feature_columns, get_spatial_train_test_split
from .models import get_model_factory
from .train import (
    train_single_model,
    train_all_models,
    list_trained_models,
    select_model,
    get_selected_model_id,
    get_model_card,
    compare_all_models,
    get_feature_importance_breakdown,
)
from .predict import (
    predict_manganese_location,
    get_prediction_result,
    extract_features_from_package,
    predict_package,
    list_location_records,
    delete_location_record,
    export_location_records_csv,
)

__all__ = [
    "load_ground_truth",
    "get_ground_truth_summary",
    "build_full_dataset",
    "get_feature_columns",
    "get_spatial_train_test_split",
    "get_model_factory",
    "train_single_model",
    "train_all_models",
    "list_trained_models",
    "select_model",
    "get_selected_model_id",
    "get_model_card",
    "compare_all_models",
    "get_feature_importance_breakdown",
    "predict_manganese_location",
    "get_prediction_result",
    "extract_features_from_package",
    "predict_package",
    "list_location_records",
    "delete_location_record",
    "export_location_records_csv",
]
