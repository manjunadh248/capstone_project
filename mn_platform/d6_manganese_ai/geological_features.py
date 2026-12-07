"""Geological and Structural Feature Extraction for Manganese Deposit Prospectivity.

Integrates:
  - Lithology & Host Rock Likelihood Ratios (Macrostrat global geological map units)
  - Structural Lineament Density (DEM multi-azimuth edge filter in 500 m)
  - Regional Sausar Strike Lineament Density (N45-75E strike edges)
  - Geomorphic Terrain Indices: Slope, Aspect, Topographic Position Index (TPI), Surface Roughness

STRICT RULE (Target Leakage Prevention):
  Coordinates (lat, lon), deposit names, and distance to known deposits are NEVER
  used as prediction features. They are strictly for spatial grouping and validation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd

from ..shared.config import DATA, MODELS

GEO_CACHE_PATH = DATA / "detector" / "geology_cache.json"
GEO_CARD_PATH = MODELS / "mn_geology_card.json"


def classify_lithology(unit: Optional[Dict[str, Any]]) -> str:
    """Classify Macrostrat description into primary lithological groups."""
    if not unit:
        return "unknown"
    t = f"{unit.get('name') or ''} {unit.get('lith') or ''}".lower()
    if any(w in t for w in ("water", "ice")) and "rock" not in t:
        return "water/ice"
    if any(w in t for w in ("unconsolidated", "alluvi", "superficial", "dune", "sand ", "gravel", "loess", "glacial")):
        return "unconsolidated"
    if "sedimentary and volcanic" in t or "volcanic and sedimentary" in t or "volcano-sed" in t:
        return "sedimentary+volcanic"
    if any(w in t for w in ("basalt", "mafic volcanic", "flood")):
        return "mafic volcanic"
    if "volcanic" in t:
        return "volcanic"
    if any(w in t for w in ("plutonic", "intrusive", "granit")):
        return "plutonic"
    if any(w in t for w in ("metamorphic", "gneiss", "schist", "meta", "gondite", "khondalite")):
        return "metamorphic"
    if "sediment" in t:
        return "sedimentary"
    return "other"


class GeologicalFeatureExtractor:
    """Extracts lithological likelihood ratios and structural metrics for samples."""

    def __init__(self):
        self.geo_cache: Dict[str, Any] = {}
        if GEO_CACHE_PATH.exists():
            try:
                self.geo_cache = json.loads(GEO_CACHE_PATH.read_text(encoding="utf8"))
            except Exception:
                pass

        self.lr_by_lithology: Dict[str, float] = {}
        if GEO_CARD_PATH.exists():
            try:
                card = json.loads(GEO_CARD_PATH.read_text(encoding="utf8"))
                self.lr_by_lithology = dict(card.get("ratios_by_lithology", {}))
            except Exception:
                pass

        # Guarantee: 'unknown', '__unseen__', and vague categories MUST have neutral LR = 1.00
        # Otherwise uncached locations artificially trigger high likelihood ratios
        self.lr_by_lithology["unknown"] = 1.00
        self.lr_by_lithology["__unseen__"] = 1.00
        self.lr_by_lithology["other"] = 1.00

        if not self.lr_by_lithology:
            # Default empirically measured Likelihood Ratios from Macrostrat
            self.lr_by_lithology = {
                "mafic volcanic": 3.02,
                "volcanic": 2.40,
                "sedimentary+volcanic": 1.80,
                "metamorphic": 1.50,
                "plutonic": 0.80,
                "sedimentary": 0.75,
                "other": 1.00,
                "unconsolidated": 0.08,  # Alluvium/sand covers barren ground
                "unknown": 1.00,        # Neutral fallback to prevent false alarms
                "__unseen__": 1.00,
            }

    def get_lithology_info(self, lat: float, lon: float) -> tuple[str, float]:
        """Look up rock class and likelihood ratio at given coordinates."""
        key1 = f"{round(lat * 20) / 20:.2f},{round(lon * 20) / 20:.2f}"
        key2 = f"{lat:.2f},{lon:.2f}"
        unit = self.geo_cache.get(key1) or self.geo_cache.get(key2)
        lith = classify_lithology(unit)
        lr = self.lr_by_lithology.get(lith, 1.00)
        return lith, float(lr)

    def extract_geological_features_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract geological features for each row in a DataFrame containing lat, lon,
        and terrain/structural columns from features.parquet.
        """
        rows = []
        for r in df.itertuples(index=False):
            lat = float(getattr(r, "lat"))
            lon = float(getattr(r, "lon"))
            lith, lr = self.get_lithology_info(lat, lon)

            feat: Dict[str, float] = {
                "geo_lithology_lr": lr,
                "geo_log_lr": math.log(max(lr, 1e-3)),
            }

            for base in ("lineament_density", "ene_lineament_density", "slope_deg", "tpi_m", "roughness_m"):
                if hasattr(r, base):
                    feat[base] = float(getattr(r, base))
                elif hasattr(r, f"{base}__mean"):
                    feat[base] = float(getattr(r, f"{base}__mean"))

            rows.append(feat)

        return pd.DataFrame(rows, index=df.index)
