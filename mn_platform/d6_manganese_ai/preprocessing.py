"""Satellite Image Preprocessing: Cloud, Water, and Vegetation Masking."""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def create_cloud_mask(scl: np.ndarray) -> np.ndarray:
    """
    Generate cloud and cloud shadow mask from Sentinel-2 SCL (Scene Classification Layer).
    Values 3 (shadow), 8 (cloud medium), 9 (cloud high), 10 (cirrus), 11 (snow) are masked.
    """
    cloud_classes = {3, 8, 9, 10, 11}
    mask = np.isin(scl, list(cloud_classes))
    return mask


def create_water_mask(b03: np.ndarray, b08: np.ndarray) -> np.ndarray:
    """Mask water bodies using NDWI = (Green - NIR) / (Green + NIR) > 0.0."""
    ndwi = (b03 - b08) / (b03 + b08 + EPS)
    return ndwi > 0.0


def create_vegetation_mask(b04: np.ndarray, b08: np.ndarray, threshold: float = 0.45) -> np.ndarray:
    """
    Mask dense green canopy using NDVI > 0.45 so that the model evaluates
    unobscured soil, outcrop, and weathered mineral surfaces.
    """
    ndvi = (b08 - b04) / (b08 + b04 + EPS)
    return ndvi > threshold
