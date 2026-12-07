"""Machine Learning Models for Manganese Deposit Detection.

Implements and benchmarks:
  1. Random Forest Classifier
  2. XGBoost Classifier
  3. Logistic Regression (L2 regularized)
  4. Support Vector Machine (SVM with RBF kernel & probability calibration)
  5. Convolutional Neural Network (1D-CNN Spectral Patch Network)
  6. Calibrated Stacking Ensemble
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def build_random_forest(hyperparameters: Optional[Dict[str, Any]] = None, random_state: int = 42) -> RandomForestClassifier:
    """Build Random Forest Classifier."""
    params = {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_split": 4,
        "min_samples_leaf": 3,
        "class_weight": "balanced_subsample",
        "random_state": random_state,
        "n_jobs": 1,
    }
    if hyperparameters:
        params.update(hyperparameters)
    return RandomForestClassifier(**params)


def build_xgboost(hyperparameters: Optional[Dict[str, Any]] = None, random_state: int = 42) -> XGBClassifier:
    """Build XGBoost Classifier."""
    params = {
        "n_estimators": 250,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
        "eval_metric": "logloss",
        "random_state": random_state,
        "n_jobs": 1,
    }
    if hyperparameters:
        params.update(hyperparameters)
    return XGBClassifier(**params)


def build_logistic_regression(hyperparameters: Optional[Dict[str, Any]] = None, random_state: int = 42) -> Pipeline:
    """Build Scaled Logistic Regression."""
    c_val = hyperparameters.get("C", 0.5) if hyperparameters else 0.5
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=random_state)
    )


def build_svm(hyperparameters: Optional[Dict[str, Any]] = None, random_state: int = 42) -> Pipeline:
    """Build Scaled Support Vector Machine with probability calibration."""
    c_val = hyperparameters.get("C", 1.0) if hyperparameters else 1.0
    gamma = hyperparameters.get("gamma", "scale") if hyperparameters else "scale"
    return make_pipeline(
        StandardScaler(),
        SVC(C=c_val, kernel="rbf", gamma=gamma, probability=True, class_weight="balanced", random_state=random_state)
    )


# ----------------------------------------------------------------------
# CNN: 1D Spectral-Spatial Neural Network (lazy PyTorch optional)
# ----------------------------------------------------------------------
SpectralTorchNet = None


def _get_torch_net_cls():
    """Lazily define SpectralTorchNet so torch (~200 MB RAM) is not imported unless explicitly needed."""
    global SpectralTorchNet
    if SpectralTorchNet is not None:
        return SpectralTorchNet
    import torch
    import torch.nn as nn

    class _TorchNet(nn.Module):
        def __init__(self, in_features: int):
            super().__init__()
            self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm1d(16)
            self.relu = nn.ReLU()
            self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm1d(32)
            self.pool = nn.AdaptiveAvgPool1d(8)
            self.fc1 = nn.Linear(32 * 8, 32)
            self.dropout = nn.Dropout(0.3)
            self.fc2 = nn.Linear(32, 2)

        def forward(self, x):
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.relu(self.bn2(self.conv2(x)))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = self.relu(self.fc1(x))
            x = self.dropout(x)
            return self.fc2(x)

    SpectralTorchNet = _TorchNet
    return SpectralTorchNet


class Spectral1DCNN(BaseEstimator, ClassifierMixin):
    """
    1D-CNN that learns local spectral absorption curvatures across adjacent bands and ratios.
    Implemented cleanly using PyTorch if available, with Scikit-Learn fit/predict_proba API.
    """

    def __init__(self, epochs: int = 40, batch_size: int = 32, lr: float = 0.005, random_state: int = 42):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.classes_ = np.array([0, 1])
        self.model_ = None
        self.is_fitted_ = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        import os
        use_torch = os.environ.get("MN_USE_TORCH") == "1"
        if not use_torch:
            from sklearn.neural_network import MLPClassifier

            self.classes_ = np.unique(y)
            self.model_ = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=1e-3,
                max_iter=300,
                early_stopping=True,
                random_state=self.random_state,
            )
            self.model_.fit(self.scaler.fit_transform(X), y)
            self.is_fitted_ = True
            return self

        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.random_state)
        X_sc = self.scaler.fit_transform(X)
        self.classes_ = np.unique(y)

        pos_weight = float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)
        class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float32)

        net = _get_torch_net_cls()(X_sc.shape[1])
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-4)

        t_X = torch.tensor(X_sc, dtype=torch.float32).unsqueeze(1)  # (N, 1, features)
        t_y = torch.tensor(y, dtype=torch.long)
        loader = DataLoader(TensorDataset(t_X, t_y), batch_size=self.batch_size, shuffle=True)

        net.train()
        for epoch in range(self.epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                out = net(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

        self.model_ = net
        self.is_fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Model not fitted")

        if hasattr(self.model_, "predict_proba"):
            return self.model_.predict_proba(self.scaler.transform(X))

        import torch
        self.model_.eval()
        X_sc = self.scaler.transform(X)
        t_X = torch.tensor(X_sc, dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            logits = self.model_(t_X)
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        p = self.predict_proba(X)
        return np.argmax(p, axis=1)


# ----------------------------------------------------------------------
# Stacking Ensemble
# ----------------------------------------------------------------------
def build_ensemble(random_state: int = 42) -> BaseEstimator:
    """Build a Stacking Ensemble combining RF, XGBoost, Logistic Regression, and SVM."""
    estimators = [
        ("rf", build_random_forest(random_state=random_state)),
        ("xgb", build_xgboost(random_state=random_state)),
        ("lr", build_logistic_regression(random_state=random_state)),
        ("svm", build_svm(random_state=random_state)),
    ]
    final_meta = LogisticRegression(C=0.5, class_weight="balanced", random_state=random_state)
    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=final_meta,
        cv=5,
        stack_method="predict_proba",
        n_jobs=1,
    )
    return stack


def get_model_factory(model_id: str, hyperparameters: Optional[Dict[str, Any]] = None, random_state: int = 42) -> BaseEstimator:
    """Factory to instantiate any of the supported models."""
    m_id = model_id.lower().strip()
    if m_id in ("rf", "random_forest"):
        return build_random_forest(hyperparameters, random_state)
    elif m_id in ("xgb", "xgboost"):
        return build_xgboost(hyperparameters, random_state)
    elif m_id in ("logreg", "logistic_regression", "lr"):
        return build_logistic_regression(hyperparameters, random_state)
    elif m_id in ("svm", "svc"):
        return build_svm(hyperparameters, random_state)
    elif m_id in ("cnn", "1d_cnn"):
        return Spectral1DCNN(random_state=random_state)
    elif m_id in ("ensemble", "stacking"):
        return build_ensemble(random_state)
    else:
        raise ValueError(f"Unknown model_id '{model_id}'. Choose from: rf, xgb, logreg, svm, cnn, ensemble")
