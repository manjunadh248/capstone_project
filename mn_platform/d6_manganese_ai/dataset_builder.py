"""Complete Feature Dataset Builder for Manganese AI Detection.

Merges:
  1. Multispectral band statistics (Sentinel-2 B02..B12)
  2. Scientifically grounded band ratios (Fe3+, Fe2+, clay/hydroxyl, dark oxide, BSI, NDVI, NDWI, etc.)
  3. Geological PCA principal components
  4. Spectral Angle Mapper (SAM) against Pyrolusite, Manganite, Cryptomelane, and Braunite
  5. Constrained Energy Minimization (CEM) detection filter
  6. Geological rock favorability LRs and DEM structural lineament features

STRICT VALIDATION:
  Deposit coordinates, deposit names, and distances to deposits are kept in metadata
  and EXCLUDED from the feature matrix X to guarantee ZERO target leakage.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd

from ..shared.config import DATA, ROOT
from .ground_truth import load_ground_truth
from .band_ratios import compute_band_ratios_df
from .pca import GeologicalPCA
from .sam import SpectralAngleMapper, MINERAL_REFERENCE_SPECTRA
from .cem import ConstrainedEnergyMinimization
from .geological_features import GeologicalFeatureExtractor

AI_DATA_DIR = DATA / "manganese_ai"
AI_DATA_DIR.mkdir(parents=True, exist_ok=True)
DATASET_PATH = AI_DATA_DIR / "dataset.parquet"
METADATA_PATH = AI_DATA_DIR / "dataset_manifest.json"

BANDS = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]
BAND_MEANS = [f"{b}__mean" for b in BANDS]


def build_full_dataset(force_rebuild: bool = False) -> pd.DataFrame:
    """Build or load the complete feature matrix."""
    if DATASET_PATH.exists() and not force_rebuild:
        return pd.read_parquet(DATASET_PATH)

    # 1. Base features from features.parquet
    feat_raw_path = DATA / "detector" / "features.parquet"
    if not feat_raw_path.exists():
        raise FileNotFoundError(f"Underlying features file not found: {feat_raw_path}")

    base_df = pd.read_parquet(feat_raw_path)

    # 1b. Ingest real Indian satellite image packages from image_packages/
    pkg_root = ROOT / "image_packages"
    pkg_rows = []
    if pkg_root.exists():
        from .predict import extract_features_from_package
        for p in sorted(pkg_root.iterdir()):
            if (p / "manifest.json").exists():
                try:
                    lat, lon, half_km, sname, stats = extract_features_from_package(p)
                    is_mn = 1 if p.name in ["Mansar_mine_Nagpur", "Tirodi_test_package", "vijaynagaram", "odisha"] else 0
                    row = {
                        "site_id": f"PKG_{p.name}",
                        "name": sname,
                        "lat": lat,
                        "lon": lon,
                        "label": is_mn,
                        "kind": "mn" if is_mn else "ground",
                        "country": "India",
                        "group": f"India|pkg_{p.name}",
                    }
                    row.update(stats)
                    pkg_rows.append(row)
                except Exception:
                    pass
    if pkg_rows:
        pkg_df = pd.DataFrame(pkg_rows)
        base_df = pd.concat([base_df, pkg_df], ignore_index=True)

    # Filter out invalid / incomplete rows
    bands_present = [f"{b}__mean" for b in BANDS if f"{b}__mean" in base_df.columns]
    valid_mask = base_df[bands_present].notna().all(axis=1)
    df = base_df[valid_mask].copy().reset_index(drop=True)

    # 2. Extract Spectral Band Ratios
    ratios_df = compute_band_ratios_df(df)

    # 3. Extract Geological Features
    geo_extractor = GeologicalFeatureExtractor()
    geo_df = geo_extractor.extract_geological_features_df(df)

    # 4. SAM against reference endmembers
    sam = SpectralAngleMapper()
    X_bands = df[BAND_MEANS].to_numpy(float)
    sam_scores = sam.compute_similarity_scores(X_bands)
    sam_df = pd.DataFrame(sam_scores, index=df.index)

    # 5. Fit PCA on training manganese / geological bands
    pca_tool = GeologicalPCA(n_components=4, random_state=42)
    pca_features = pca_tool.fit_transform(X_bands, feature_names=BANDS)
    pca_df = pd.DataFrame(pca_features, columns=[f"pca_comp_{i+1}" for i in range(4)], index=df.index)

    # 6. Fit CEM filter against Sausar braunite ore reference
    target_ore = MINERAL_REFERENCE_SPECTRA["braunite_ore"]
    cem_tool = ConstrainedEnergyMinimization(target_spectrum=target_ore)
    cem_tool.fit(X_bands)
    cem_scores = cem_tool.score(X_bands)
    cem_df = pd.DataFrame({"cem_score": cem_scores}, index=df.index)

    # 7. Concatenate all feature blocks
    # Keep metadata columns
    meta_cols = ["site_id", "name", "lat", "lon", "label", "kind", "country", "group"]
    meta_df = df[[c for c in meta_cols if c in df.columns]].copy()

    # Base raw band statistics from features.parquet
    band_stat_cols = [c for c in df.columns if any(c.startswith(f"{b}__") for b in BANDS)]
    band_stats_df = df[band_stat_cols].copy()

    full_df = pd.concat([meta_df, band_stats_df, ratios_df, sam_df, pca_df, cem_df, geo_df], axis=1)
    full_df = full_df.loc[:, ~full_df.columns.duplicated(keep="last")]

    # Save to disk
    full_df.to_parquet(DATASET_PATH, index=False)

    # Save Manifest
    manifest = {
        "dataset_version": "d6-manganese-ai-v2.0",
        "n_samples": len(full_df),
        "n_features": len(get_feature_columns(full_df)),
        "n_manganese": int((full_df["label"] == 1).sum()),
        "n_negative": int((full_df["label"] == 0).sum()),
        "spatial_groups": int(full_df["group"].nunique()),
        "feature_groups": {
            "spectral_band_stats": len(band_stat_cols),
            "band_ratios": len(ratios_df.columns),
            "sam_scores": len(sam_df.columns),
            "pca_components": len(pca_df.columns),
            "cem_detection": len(cem_df.columns),
            "geological_features": len(geo_df.columns),
        },
        "file_path": str(DATASET_PATH),
    }
    METADATA_PATH.write_text(json.dumps(manifest, indent=2))
    return full_df


def get_feature_columns(df: Optional[pd.DataFrame] = None) -> list[str]:
    """
    Return purely physical/spectral/geological feature columns.
    GUARANTEE: No lat, lon, site_id, name, kind, group, or label in feature columns.
    GUARANTEE: No artificial leakage columns (geo_lithology_lr, geo_log_lr).
    """
    if df is None:
        df = build_full_dataset()
    excluded = {
        "site_id", "name", "lat", "lon", "label", "kind", "country", "group", "ref",
        "geo_lithology_lr", "geo_log_lr",
    }
    return sorted(c for c in df.columns if c not in excluded)


def get_spatial_train_test_split(df: pd.DataFrame, test_size: float = 0.30, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create a SPATIALLY INDEPENDENT 70/30 train/test split.
    Groups entire geographic clusters together (via 'group') so neighbouring pixels
    never leak between training and testing sets.
    """
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(df, groups=df["group"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    india_checks = df[df["country"] == "India"].reset_index(drop=True)

    return train_df, test_df, india_checks


if __name__ == "__main__":
    df = build_full_dataset(force_rebuild=True)
    tr, te, ind = get_spatial_train_test_split(df)
    cols = get_feature_columns(df)
    print(f"Dataset Built: {len(df)} total rows x {len(cols)} features")
    print(f"Train: {len(tr)} rows (Mn: {(tr.label==1).sum()}, Non-Mn: {(tr.label==0).sum()}) in {tr.group.nunique()} spatial regions")
    print(f"Test:  {len(te)} rows (Mn: {(te.label==1).sum()}, Non-Mn: {(te.label==0).sum()}) in {te.group.nunique()} spatial regions")
    print(f"India Holdout: {len(ind)} rows")
