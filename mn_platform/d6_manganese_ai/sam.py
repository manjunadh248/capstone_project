"""Spectral Angle Mapper (SAM) for Manganese Mineral & Ore Identification.

Computes the n-dimensional angle between satellite reflectance vectors and
curated reference signatures of manganese minerals and ores.

Reference Endmembers:
  - Pyrolusite (MnO2): Strong visible absorption, minimal reflection, subtle 2.25-2.3 um feature
  - Manganite (MnO(OH)): Hydroxyl absorption in SWIR2 (2.2-2.3 um), low visible reflectance
  - Cryptomelane / Psilomelane (Hydrous K-Mn oxide): Broadband low albedo, shallow slope
  - Braunite / Sausar Ore Composite: Ground-truth average of high-grade Sausar belt deposits
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9

# Bands order: B02 (490 nm), B03 (560 nm), B04 (665 nm), B05 (705 nm), B08 (842 nm), B11 (1610 nm), B12 (2190 nm)
# Scaled laboratory & USGS digital spectral library spectra convolved to Sentinel-2 relative spectral responses
MINERAL_REFERENCE_SPECTRA = {
    # Pyrolusite MnO2 (dark metallic oxide, low VNIR, moderate SWIR plateau)
    "pyrolusite": np.array([0.052, 0.071, 0.088, 0.115, 0.198, 0.205, 0.152], dtype=float),

    # Manganite MnO(OH) (diagnostic hydroxyl absorption feature near 2.2-2.3 um)
    "manganite": np.array([0.058, 0.081, 0.096, 0.128, 0.222, 0.218, 0.145], dtype=float),

    # Cryptomelane / Psilomelane (hydrous potassium manganese oxide)
    "cryptomelane": np.array([0.063, 0.087, 0.104, 0.139, 0.245, 0.235, 0.168], dtype=float),

    # Sausar Braunite Ore Composite (syngenetic bedded gondite ore: Bharweli/Ukwa type)
    "braunite_ore": np.array([0.060, 0.085, 0.100, 0.136, 0.237, 0.230, 0.166], dtype=float),
}


class SpectralAngleMapper:
    """Computes spectral angles and similarity scores against mineral endmembers."""

    def __init__(self, custom_endmember: np.ndarray | None = None):
        self.endmembers = dict(MINERAL_REFERENCE_SPECTRA)
        if custom_endmember is not None:
            self.endmembers["custom_ore"] = np.asarray(custom_endmember, dtype=float)

    def set_custom_endmember(self, endmember: np.ndarray, name: str = "custom_ore"):
        self.endmembers[name] = np.asarray(endmember, dtype=float)

    def compute_angles(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """
        Compute spectral angle in radians for each reference endmember.
        X shape: (N, 7) or (7,)
        Returns dict of {mineral_name: angles_in_radians}
        """
        X = np.atleast_2d(X)
        norm_X = np.linalg.norm(X, axis=1, keepdims=True)
        norm_X = np.maximum(norm_X, EPS)

        angles = {}
        for name, ref in self.endmembers.items():
            norm_ref = np.linalg.norm(ref)
            if norm_ref < EPS:
                continue
            # Cosine similarity
            dot = np.dot(X, ref)[:, np.newaxis]
            cos_theta = np.clip(dot / (norm_X * norm_ref), -1.0, 1.0)
            angle = np.arccos(cos_theta).ravel()
            angles[name] = angle

        return angles

    def compute_similarity_scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """
        Compute normalized similarity scores [0, 1].
        Score = 1 - (angle_rad / (pi / 2))
        """
        angles = self.compute_angles(X)
        scores = {}
        for name, ang in angles.items():
            scores[f"sam_{name}_score"] = np.clip(1.0 - (ang / (np.pi / 2.0)), 0.0, 1.0)
            scores[f"sam_{name}_angle_deg"] = np.degrees(ang)
        return scores
