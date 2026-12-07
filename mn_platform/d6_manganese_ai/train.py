"""Independent Model Training and Validation Pipeline for Manganese AI.

Trains and evaluates:
  1. Random Forest Classifier
  2. XGBoost Classifier
  3. Logistic Regression
  4. Support Vector Machine (SVM)
  5. 1D Convolutional Neural Network (CNN)
  6. Calibrated Stacking Ensemble

Enforces:
  - Strict spatially independent 70/30 train/test split (grouped by geographic clusters)
  - Fixed out-of-sample India transfer validation
  - Persistent storage in models/manganese_ai/
  - Zero target leakage
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

from ..shared.config import MODELS
from .dataset_builder import build_full_dataset, get_feature_columns, get_spatial_train_test_split
from .evaluate import calculate_metrics
from .explainability import ModelExplainer
from .models import get_model_factory
from .schemas import EvaluationMetrics, ModelCard, ModelComparisonResponse, FeatureImportanceResponse

AI_MODELS_DIR = MODELS / "manganese_ai"
AI_MODELS_DIR.mkdir(parents=True, exist_ok=True)
SELECTED_MODEL_FILE = AI_MODELS_DIR / "selected_model.json"

MODEL_DESCRIPTIONS = {
    "rf": "Random Forest with 300 estimators, balanced subsampling, and non-linear feature interaction learning.",
    "xgb": "Gradient Boosted Decision Trees with depth-4 trees, L2 shrinkage, and subsampling regularization.",
    "logreg": "Standardized L2-regularized Logistic Regression (interpretable linear baseline).",
    "svm": "Support Vector Machine with Radial Basis Function (RBF) kernel and Platt probability calibration.",
    "cnn": "1D-CNN learning localized multi-spectral absorption gradients across contiguous Sentinel-2 bands.",
    "ensemble": "Calibrated Stacking Ensemble fusing predictions from RF, XGBoost, Logistic Regression, and SVM.",
}

MODEL_NAMES = {
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "logreg": "Logistic Regression",
    "svm": "Support Vector Machine (SVM)",
    "cnn": "1D Convolutional Neural Network (CNN)",
    "ensemble": "Stacking Ensemble (Recommended)",
}


def impute_missing(X_train: np.ndarray, *other_arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Impute NaNs using training set column medians."""
    col_medians = np.nanmedian(X_train, axis=0)
    # If any column is entirely NaN, fill with 0.0
    col_medians = np.nan_to_num(col_medians, nan=0.0)

    res = []
    for arr in (X_train, *other_arrays):
        arr_copy = arr.copy()
        nans = np.isnan(arr_copy)
        if nans.any():
            arr_copy[nans] = np.take(col_medians, np.where(nans)[1])
        res.append(arr_copy)
    return tuple(res)


def train_single_model(
    model_id: str,
    test_size: float = 0.30,
    random_state: int = 42,
    hyperparameters: Optional[Dict[str, Any]] = None,
    force_rebuild_dataset: bool = False,
    progress=print,
) -> Tuple[ModelCard, Any]:
    """Train, validate, and save a specific model."""
    m_id = model_id.lower().strip()
    progress(f"Manganese AI: Loading dataset and preparing 70/30 spatial split for {MODEL_NAMES.get(m_id, m_id)}...")
    df = build_full_dataset(force_rebuild=force_rebuild_dataset)
    feature_cols = get_feature_columns(df)

    train_df, test_df, india_df = get_spatial_train_test_split(df, test_size=test_size, random_state=random_state)

    X_train_raw = train_df[feature_cols].to_numpy(float)
    y_train = train_df["label"].to_numpy(int)

    X_test_raw = test_df[feature_cols].to_numpy(float)
    y_test = test_df["label"].to_numpy(int)
    test_kinds = test_df["kind"].to_numpy()

    X_india_raw = india_df[feature_cols].to_numpy(float) if len(india_df) else np.empty((0, len(feature_cols)))
    y_india = india_df["label"].to_numpy(int) if len(india_df) else np.empty(0, int)

    # Impute missing cleanly based on training medians only
    X_train, X_test, X_india = impute_missing(X_train_raw, X_test_raw, X_india_raw)

    # Calculate 1st and 99th percentiles for OOD detection
    quantiles = {}
    for i, col in enumerate(feature_cols):
        q01, q99 = float(np.nanpercentile(X_train[:, i], 1)), float(np.nanpercentile(X_train[:, i], 99))
        quantiles[col] = (q01, q99)

    progress(f"Training {MODEL_NAMES.get(m_id, m_id)} on {len(X_train)} samples across {train_df['group'].nunique()} regions...")
    model = get_model_factory(m_id, hyperparameters=hyperparameters, random_state=random_state)
    model.fit(X_train, y_train)

    # Smooth Platt calibration on training probabilities using Logistic Regression
    platt_cal = None
    if hasattr(model, "predict_proba"):
        raw_train_probs = model.predict_proba(X_train)[:, 1].reshape(-1, 1)
        platt_cal = LogisticRegression(C=1.0, max_iter=200, random_state=random_state)
        platt_cal.fit(raw_train_probs, y_train)

    progress(f"Evaluating {MODEL_NAMES.get(m_id, m_id)} on independent 30% spatial test set ({len(X_test)} samples)...")
    metrics = calculate_metrics(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        test_kinds=test_kinds,
        X_india=X_india,
        y_india=y_india,
        model_id=m_id,
        model_name=MODEL_NAMES.get(m_id, m_id),
    )

    # Model explainer
    explainer = ModelExplainer(model, feature_names=feature_cols, X_background=X_train)
    global_importances = explainer.get_global_feature_importance()

    # Package bundle
    timestamp = datetime.now(timezone.utc).isoformat()
    bundle = {
        "model_id": m_id,
        "model_name": MODEL_NAMES.get(m_id, m_id),
        "version": f"{m_id}-v2.0",
        "created_at": timestamp,
        "feature_cols": feature_cols,
        "col_medians": np.nanmedian(X_train, axis=0).tolist(),
        "quantiles": quantiles,
        "metrics": metrics.model_dump(),
        "feature_importances": global_importances,
        "model": model,
        "calibration": platt_cal,
        "hyperparameters": hyperparameters or {},
        "random_state": random_state,
        "spatial_split": True,
    }

    # Save to disk
    model_file = AI_MODELS_DIR / f"{m_id}.joblib"
    card_file = AI_MODELS_DIR / f"{m_id}_card.json"

    # Save model artifact and lightweight json card separately
    joblib.dump(bundle, model_file)
    card_dict = {
        "model_id": m_id,
        "model_name": MODEL_NAMES.get(m_id, m_id),
        "version": f"{m_id}-v2.0",
        "status": "trained",
        "algorithm_family": MODEL_NAMES.get(m_id, m_id),
        "dataset_version": "d6-manganese-ai-v2.0",
        "last_trained": timestamp,
        "is_selected": False,
        "metrics": metrics.model_dump(),
        "description": MODEL_DESCRIPTIONS.get(m_id, ""),
        "data_requirements_met": True,
    }
    card_file.write_text(json.dumps(card_dict, indent=2))

    card_obj = ModelCard(**card_dict)
    progress(f"Done! {MODEL_NAMES.get(m_id, m_id)} Test ROC-AUC: {metrics.roc_auc:.4f}, Accuracy: {metrics.test_accuracy:.2%}, Recall: {metrics.recall:.2%}")
    return card_obj, bundle


def train_all_models(test_size: float = 0.30, random_state: int = 42, progress=print) -> List[ModelCard]:
    """Train, benchmark, and compare all 6 model architectures."""
    model_ids = ["rf", "xgb", "logreg", "svm", "cnn", "ensemble"]
    cards: List[ModelCard] = []

    for m_id in model_ids:
        try:
            card, _ = train_single_model(m_id, test_size=test_size, random_state=random_state, progress=progress)
            cards.append(card)
        except Exception as e:
            progress(f"Warning: Failed to train {m_id}: {e}")
            cards.append(ModelCard(
                model_id=m_id,
                model_name=MODEL_NAMES.get(m_id, m_id),
                version="v2.0-err",
                status="unavailable",
                algorithm_family=MODEL_NAMES.get(m_id, m_id),
                dataset_version="d6-manganese-ai-v2.0",
                description=f"Training error: {e}",
                data_requirements_met=False,
            ))

    # Auto-select the best model based on ROC-AUC & Balanced Accuracy
    trained_cards = [c for c in cards if c.status == "trained" and c.metrics]
    if trained_cards:
        best_card = max(trained_cards, key=lambda c: (c.metrics.roc_auc, c.metrics.f1_score))
        select_model(best_card.model_id)

    return cards


def get_model_card(model_id: str) -> ModelCard:
    """Get model card for a single model."""
    m_id = model_id.lower().strip()
    card_file = AI_MODELS_DIR / f"{m_id}_card.json"
    selected_id = get_selected_model_id()
    if card_file.exists():
        try:
            d = json.loads(card_file.read_text(encoding="utf8"))
            d["is_selected"] = (m_id == selected_id)
            return ModelCard(**d)
        except Exception:
            pass
    return ModelCard(
        model_id=m_id,
        model_name=MODEL_NAMES.get(m_id, m_id),
        version="v2.0",
        status="not_trained",
        algorithm_family=MODEL_NAMES.get(m_id, m_id),
        dataset_version="d6-manganese-ai-v2.0",
        description=MODEL_DESCRIPTIONS.get(m_id, ""),
        is_selected=(m_id == selected_id),
    )


def compare_all_models() -> ModelComparisonResponse:
    """Compare all trained models and identify the best performer."""
    cards = list_trained_models()
    trained = [c for c in cards if c.status == "trained" and c.metrics]
    if trained:
        best = max(trained, key=lambda c: (c.metrics.roc_auc, c.metrics.f1_score))
        best_id = best.model_id
        criterion = "Highest Test ROC-AUC on Spatially Independent 30% Holdout"
        rec = f"{best.model_name} demonstrated the highest discrimination capacity (Test ROC-AUC: {best.metrics.roc_auc:.4f}, Accuracy: {best.metrics.test_accuracy:.2%})."
    else:
        best_id = "rf"
        criterion = "Default Model Architecture"
        rec = "Models not yet trained. Run training first."
    return ModelComparisonResponse(
        models=cards,
        best_model_id=best_id,
        selection_criterion=criterion,
        recommendation=rec,
    )


def get_feature_importance_breakdown(model_id: str) -> FeatureImportanceResponse:
    """Extract feature importance ranking and categorised breakdown."""
    m_id = model_id.lower().strip()
    bnd = load_model_bundle(m_id)
    feature_names = bnd.get("feature_cols", bnd.get("feature_names", []))
    estimator = bnd.get("model", bnd.get("estimator"))
    if "feature_importances" in bnd and isinstance(bnd["feature_importances"], dict):
        importances_dict = bnd["feature_importances"]
    else:
        explainer = ModelExplainer(estimator, feature_names)
        importances_dict = explainer.get_global_feature_importance()

    sorted_items = sorted(importances_dict.items(), key=lambda t: t[1], reverse=True)

    top_spectral = []
    top_band_ratios = []
    top_geological = []

    for feat, imp in sorted_items:
        entry = {"feature": feat, "importance": round(imp, 4)}
        if any(feat.startswith(b) for b in ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]):
            top_spectral.append(entry)
        elif any(k in feat for k in ["ratio", "index", "bsi", "ndvi", "ndwi", "albedo", "ferric", "ferrous", "clay", "mn_dark", "sam", "cem", "pca"]):
            top_band_ratios.append(entry)
        elif any(k in feat for k in ["lithology", "lineament", "slope", "aspect", "roughness", "tpi", "strike"]):
            top_geological.append(entry)

    return FeatureImportanceResponse(
        model_id=m_id,
        model_name=MODEL_NAMES.get(m_id, m_id),
        method="Normalized Feature Importances / Coefficients",
        feature_names=feature_names,
        importances=[round(importances_dict.get(f, 0.0), 4) for f in feature_names],
        top_spectral=top_spectral[:10],
        top_band_ratios=top_band_ratios[:10],
        top_geological=top_geological[:10],
    )


def list_trained_models() -> List[ModelCard]:
    """List all models and their current training statuses."""
    all_ids = ["rf", "xgb", "logreg", "svm", "cnn", "ensemble"]
    selected_id = get_selected_model_id()
    cards: List[ModelCard] = []

    for m_id in all_ids:
        card_file = AI_MODELS_DIR / f"{m_id}_card.json"
        if card_file.exists():
            try:
                d = json.loads(card_file.read_text(encoding="utf8"))
                d["is_selected"] = (m_id == selected_id)
                cards.append(ModelCard(**d))
                continue
            except Exception:
                pass

        cards.append(ModelCard(
            model_id=m_id,
            model_name=MODEL_NAMES.get(m_id, m_id),
            version="v2.0",
            status="not_trained",
            algorithm_family=MODEL_NAMES.get(m_id, m_id),
            dataset_version="d6-manganese-ai-v2.0",
            description=MODEL_DESCRIPTIONS.get(m_id, ""),
            is_selected=(m_id == selected_id),
        ))
    return cards


def select_model(model_id: str) -> str:
    """Set the active model for predictions."""
    m_id = model_id.lower().strip()
    model_file = AI_MODELS_DIR / f"{m_id}.joblib"
    if not model_file.exists():
        raise FileNotFoundError(f"Cannot select model '{m_id}': Model file not found at {model_file}. Train it first.")
    SELECTED_MODEL_FILE.write_text(json.dumps({"selected_model_id": m_id, "updated_at": datetime.now(timezone.utc).isoformat()}))
    return m_id


def get_selected_model_id() -> str:
    """Get the currently selected model ID."""
    if SELECTED_MODEL_FILE.exists():
        try:
            d = json.loads(SELECTED_MODEL_FILE.read_text(encoding="utf8"))
            return d.get("selected_model_id", "ensemble")
        except Exception:
            pass
    return "ensemble"


def load_model_bundle(model_id: Optional[str] = None) -> Dict[str, Any]:
    """Load the full model bundle for prediction and explanation."""
    m_id = (model_id or get_selected_model_id()).lower().strip()
    model_file = AI_MODELS_DIR / f"{m_id}.joblib"
    if not model_file.exists():
        # Fall back to training ensemble if none exist
        train_single_model(m_id)
    return joblib.load(model_file)


if __name__ == "__main__":
    cards = train_all_models()
    print("All models trained:")
    for c in cards:
        if c.metrics:
            print(f"  {c.model_name:<35s}: Test AUC={c.metrics.roc_auc:.4f}, Acc={c.metrics.test_accuracy:.2%}, Recall={c.metrics.recall:.2%}")
