"""Spatial Cross-Validation and Model Benchmarking Utilities."""
from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

from .dataset_builder import build_full_dataset, get_feature_columns
from .models import get_model_factory


def run_spatial_cross_validation(model_id: str, n_splits: int = 5, random_state: int = 42) -> Dict[str, Any]:
    """
    Perform 5-fold grouped spatial cross-validation.
    Ensures no geographic leakage: complete regions are held out together.
    """
    df = build_full_dataset()
    # Filter to main global dataset (excluding india checks to keep them for final transfer)
    main = df[df["kind"].isin(["mn", "other", "ground"])].reset_index(drop=True)
    feature_cols = get_feature_columns(main)

    X = main[feature_cols].to_numpy(float)
    y = main["label"].to_numpy(int)
    groups = main["group"].to_numpy()

    # Impute missing with medians
    col_medians = np.nanmedian(X, axis=0)
    col_medians = np.nan_to_num(col_medians, nan=0.0)
    nans = np.isnan(X)
    if nans.any():
        X[nans] = np.take(col_medians, np.where(nans)[1])

    gkf = GroupKFold(n_splits=n_splits)
    fold_aucs = []
    oof_predictions = np.full(len(main), np.nan)

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        m = get_model_factory(model_id, random_state=random_state)
        m.fit(X[train_idx], y[train_idx])
        if hasattr(m, "predict_proba"):
            p_val = m.predict_proba(X[val_idx])[:, 1]
        else:
            p_val = m.predict(X[val_idx]).astype(float)
        oof_predictions[val_idx] = p_val
        try:
            fold_auc = float(roc_auc_score(y[val_idx], p_val))
            fold_aucs.append(fold_auc)
        except Exception:
            pass

    overall_auc = float(roc_auc_score(y, oof_predictions)) if len(np.unique(y)) > 1 else 0.5

    return {
        "model_id": model_id,
        "n_splits": n_splits,
        "n_samples": len(main),
        "n_regions": int(len(set(groups))),
        "mean_spatial_cv_auc": float(np.mean(fold_aucs)) if fold_aucs else overall_auc,
        "std_spatial_cv_auc": float(np.std(fold_aucs)) if fold_aucs else 0.0,
        "oof_overall_auc": overall_auc,
        "fold_aucs": fold_aucs,
    }
