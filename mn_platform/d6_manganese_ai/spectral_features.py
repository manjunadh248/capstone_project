"""Multispectral Band Feature Extraction for Satellite Imagery."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Core bands present in Sentinel-2 Level-2A imagery
BANDS = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]


def extract_raw_spectral_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Extract standard Sentinel-2 surface reflectance band mean values."""
    cols = [f"{b}__mean" for b in BANDS if f"{b}__mean" in df.columns]
    return df[cols].copy()


def extract_spectral_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Extract band statistics: mean, std, p10, p90, and inner vs outer contrast."""
    stat_suffixes = ["__mean", "__std", "__p10", "__p90", "__contrast"]
    selected_cols = []
    for b in BANDS:
        for s in stat_suffixes:
            c = f"{b}{s}"
            if c in df.columns:
                selected_cols.append(c)
    return df[selected_cols].copy()
