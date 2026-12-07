"""Model Evaluation and Metrics Computation for Manganese AI Detection.

Computes:
  - Accuracy, Precision, Recall (Sensitivity), Specificity, F1-Score
  - Balanced Accuracy, ROC-AUC, PR-AUC (Average Precision)
  - Confusion Matrix (TN, FP, FN, TP)
  - False Positive Rate (FPR), False Negative Rate (FNR)
  - Spatial Hold-Out Discrimination: Mn vs Other Mines, Mn vs Ground
  - Independent India Transfer Validation (12 fixed check points)
"""
from __future__ import annotations

from typing import Any, Dict
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    auc,
)

from .schemas import ConfusionMatrix, EvaluationMetrics


def calculate_metrics(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_kinds: np.ndarray,
    X_india: np.ndarray,
    y_india: np.ndarray,
    model_id: str = "model",
    model_name: str = "Model",
) -> EvaluationMetrics:
    """Calculate all validation metrics for a fitted model."""
    # Predictions on Train
    train_pred = model.predict(X_train)
    train_acc = float(accuracy_score(y_train, train_pred))

    # Predictions and Probabilities on Test
    test_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        test_prob = model.predict_proba(X_test)[:, 1]
    else:
        test_prob = test_pred.astype(float)

    test_acc = float(accuracy_score(y_test, test_pred))
    bal_acc = float(balanced_accuracy_score(y_test, test_pred))
    prec = float(precision_score(y_test, test_pred, zero_division=0))
    rec = float(recall_score(y_test, test_pred, zero_division=0))
    f1 = float(f1_score(y_test, test_pred, zero_division=0))

    try:
        roc_auc = float(roc_auc_score(y_test, test_prob))
    except Exception:
        roc_auc = 0.5

    try:
        pr_p, pr_r, _ = precision_recall_curve(y_test, test_prob)
        pr_auc = float(auc(pr_r, pr_p))
    except Exception:
        pr_auc = float(np.mean(y_test))

    # Confusion Matrix
    cm = confusion_matrix(y_test, test_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    cm_obj = ConfusionMatrix(true_negative=tn, false_positive=fp, false_negative=fn, true_positive=tp)

    fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Specificity subsets: Mn vs Other Mines, Mn vs Ordinary Ground
    is_mn = test_kinds == "mn"
    is_other = test_kinds == "other"
    is_ground = test_kinds == "ground"

    auc_vs_other = float("nan")
    if is_mn.sum() > 0 and is_other.sum() > 0:
        y_oth = np.r_[np.ones(is_mn.sum()), np.zeros(is_other.sum())]
        p_oth = np.r_[test_prob[is_mn], test_prob[is_other]]
        try:
            auc_vs_other = float(roc_auc_score(y_oth, p_oth))
        except Exception:
            pass

    auc_vs_ground = float("nan")
    if is_mn.sum() > 0 and is_ground.sum() > 0:
        y_gr = np.r_[np.ones(is_mn.sum()), np.zeros(is_ground.sum())]
        p_gr = np.r_[test_prob[is_mn], test_prob[is_ground]]
        try:
            auc_vs_ground = float(roc_auc_score(y_gr, p_gr))
        except Exception:
            pass

    # India Independent Transfer Validation
    auc_india = float("nan")
    if len(X_india) > 0 and len(np.unique(y_india)) > 1:
        if hasattr(model, "predict_proba"):
            p_ind = model.predict_proba(X_india)[:, 1]
        else:
            p_ind = model.predict(X_india).astype(float)
        try:
            auc_india = float(roc_auc_score(y_india, p_ind))
        except Exception:
            pass

    return EvaluationMetrics(
        model_id=model_id,
        model_name=model_name,
        train_accuracy=train_acc,
        test_accuracy=test_acc,
        balanced_accuracy=bal_acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        confusion_matrix=cm_obj,
        spatial_holdout_auc_vs_other=auc_vs_other if not np.isnan(auc_vs_other) else 0.5,
        spatial_holdout_auc_vs_ground=auc_vs_ground if not np.isnan(auc_vs_ground) else 0.5,
        india_holdout_auc=auc_india if not np.isnan(auc_india) else 0.5,
        n_train=len(y_train),
        n_test=len(y_test),
        sample_split_type="70/30 spatially independent group split",
    )
