"""Principal Component Analysis (PCA) for Geological and Spectral Variance Isolation.

Implements PCA across Sentinel-2 bands to decouple broadband albedo (PC1)
from vegetation contrast (PC2) and diagnostic mineral alteration (PC3/PC4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class GeologicalPCA:
    """PCA transformer fitted on multispectral bands of the training partition."""

    def __init__(self, n_components: int = 4, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.fitted = False
        self.feature_names_: list[str] = []
        self.explained_variance_ratio_: np.ndarray = np.array([])
        self.components_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, feature_names: list[str] | None = None) -> GeologicalPCA:
        self.feature_names_ = feature_names or [f"band_{i}" for i in range(X.shape[1])]
        X_scaled = self.scaler.fit_transform(X)
        self.pca.fit(X_scaled)
        self.fitted = True
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        self.components_ = self.pca.components_
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("GeologicalPCA must be fitted before transform")
        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled)

    def fit_transform(self, X: np.ndarray, feature_names: list[str] | None = None) -> np.ndarray:
        self.fit(X, feature_names)
        return self.transform(X)

    def get_component_loadings(self) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Not fitted")
        cols = [f"PC{i+1}" for i in range(self.n_components)]
        return pd.DataFrame(self.components_.T, index=self.feature_names_, columns=cols)
