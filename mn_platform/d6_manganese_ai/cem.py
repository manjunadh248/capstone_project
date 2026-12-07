"""Constrained Energy Minimization (CEM) for Sub-Pixel Manganese Target Detection.

References:
  - Farrand & Harsanyi (1997): Mapping the distribution of mine tailings using CEM
  - Chang (2003): Hyperspectral Imaging: Techniques for Spectral Detection and Classification
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


class ConstrainedEnergyMinimization:
    """CEM detector that minimizes background output energy while constraining target gain to 1."""

    def __init__(self, target_spectrum: np.ndarray, reg_factor: float = 1e-4):
        self.d = np.asarray(target_spectrum, dtype=float).ravel()
        self.reg_factor = reg_factor
        self.w: np.ndarray | None = None
        self.fitted = False

    def fit(self, X_background: np.ndarray) -> ConstrainedEnergyMinimization:
        """
        Compute correlation matrix R from background/training pixels and solve for w.
        X_background shape: (N, p)
        """
        N, p = X_background.shape
        if p != len(self.d):
            raise ValueError(f"Target dimension {len(self.d)} does not match data dimension {p}")

        # Sample correlation matrix
        R = np.dot(X_background.T, X_background) / max(N, 1)

        # Tikhonov regularization for numerical stability
        reg = self.reg_factor * (np.trace(R) / p if np.trace(R) > 0 else 1.0)
        R_reg = R + reg * np.eye(p)

        # Inverse correlation matrix
        try:
            R_inv = np.linalg.inv(R_reg)
        except np.linalg.LinAlgError:
            R_inv = np.linalg.pinv(R_reg)

        # Optimal filter vector w = (R^-1 d) / (d^T R^-1 d)
        num = np.dot(R_inv, self.d)
        den = np.dot(self.d, num)
        if abs(den) < EPS:
            den = EPS

        self.w = num / den
        self.fitted = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Apply the CEM filter to samples X. Shape (N, p) -> (N,)."""
        if not self.fitted or self.w is None:
            raise RuntimeError("CEM detector must be fitted before scoring")
        X = np.atleast_2d(X)
        return np.dot(X, self.w)
