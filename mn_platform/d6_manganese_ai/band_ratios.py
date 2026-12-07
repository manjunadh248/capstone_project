"""Scientifically Grounded Spectral Band Ratios & Mineral Indices for Manganese Exploration.

References:
  - Govindaiah et al. (CSB Karnataka): Hyperspectral and geochemical signatures of Archaean Mn deposits
  - Balaghat Mn Prospectivity Studies (2023): Sentinel-2 / ASTER spectral absorption analysis
  - Drury (Image Interpretation in Geology): Hydrothermal and oxide alteration proxies
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6

# Core Sentinel-2 multispectral bands
BANDS = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]


def compute_spectral_indices(b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute mineral discrimination indices from Sentinel-2 surface reflectance bands."""
    b02 = b["B02"]
    b03 = b["B03"]
    b04 = b["B04"]
    b05 = b.get("B05", b04)
    b08 = b["B08"]
    b11 = b["B11"]
    b12 = b["B12"]

    indices: dict[str, np.ndarray] = {}

    # 1. Ferric Iron Index (Fe3+ proxy: hematite / goethite supergene association)
    indices["ferric_iron"] = b04 / (b02 + EPS)

    # 2. Ferrous Iron Index (Fe2+ proxy in silicates/carbonates)
    indices["ferrous_iron"] = (b12 / (b08 + EPS)) + (b03 / (b04 + EPS))

    # 3. Clay / Hydroxyl Alteration Index (Al-OH / Mg-OH absorption in SWIR2)
    indices["clay_hydroxyl"] = b11 / (b12 + EPS)

    # 4. Manganese Oxide / Dark Oxide Index (ODI)
    # Mn-oxides exhibit strong visible absorption + distinct SWIR slope
    indices["oxide_dark_index"] = ((b11 - b12) / (b11 + b12 + EPS)) * (b04 / (b03 + EPS))

    # 5. Bare Soil Index (BSI) - highlights exposed soil and mineral outcrops
    indices["bsi"] = ((b11 + b04) - (b08 + b02)) / ((b11 + b04) + (b08 + b02) + EPS)

    # 6. Normalized Difference Vegetation Index (NDVI) - vegetation suppression
    indices["ndvi"] = (b08 - b04) / (b08 + b04 + EPS)

    # 7. Normalized Difference Water Index (NDWI) - moisture / water masking
    indices["ndwi"] = (b03 - b08) / (b03 + b08 + EPS)

    # 8. Albedo (Broadband Surface Brightness)
    # Mn-oxides (pyrolusite, psilomelane, braunite) are characteristic low-albedo bodies
    indices["albedo"] = np.mean([b02, b03, b04, b08, b11, b12], axis=0)

    # 9. SWIR Ratio (SWIR-2 / SWIR-1) - carbonate and hydroxyl mineral discrimination
    indices["swir_ratio"] = b12 / (b11 + EPS)

    # 10. Red / Blue Ratio - iron-staining contrast
    indices["red_blue_ratio"] = b04 / (b02 + EPS)

    # 11. Green / Red Ratio - gossan / gossanous cap indicator
    indices["green_red_ratio"] = b03 / (b04 + EPS)

    # 12. Manganese Dark Index (visible darkness)
    indices["mn_dark_index"] = (b02 + b03 + b04) / 3.0

    return indices


def compute_band_ratios_df(df: pd.DataFrame | dict) -> pd.DataFrame:
    """Calculate band ratios on tabular data having BXX__mean or BXX columns."""
    if isinstance(df, dict):
        df = pd.DataFrame(df)
    b = {}
    for c in BANDS:
        if f"{c}__mean" in df.columns:
            b[c] = df[f"{c}__mean"].to_numpy(float)
        elif c in df.columns:
            b[c] = df[c].to_numpy(float)
        else:
            b[c] = np.zeros(len(df))
    indices = compute_spectral_indices(b)
    return pd.DataFrame(indices, index=df.index)
