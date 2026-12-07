"""Georeferenced raster read/write helpers on the shared analysis grid."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import rasterio

from .config import RASTERS, UTM, analysis_grid


def write_layer(name: str, arr: np.ndarray, *, units: str, description: str,
                nodata: float = np.nan, out_dir: Path = RASTERS, grid=None) -> Path:
    """Write a float32 Cloud-Optimized-style tiled GeoTIFF with full georeferencing."""
    g = grid or analysis_grid()
    assert arr.shape == (g.height, g.width), f"{name}: {arr.shape} != grid {(g.height, g.width)}"
    path = out_dir / f"{name}.tif"
    profile = dict(driver="GTiff", height=g.height, width=g.width, count=1, dtype="float32",
                   crs=g.crs, transform=g.transform, nodata=nodata, compress="deflate",
                   tiled=True, blockxsize=256, blockysize=256, predictor=3)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype("float32"), 1)
        dst.update_tags(units=units, description=description)
        dst.set_band_description(1, name)
    return path


def read_layer(name: str, out_dir: Path = RASTERS) -> np.ndarray:
    with rasterio.open(out_dir / f"{name}.tif") as src:
        return src.read(1).astype("float32")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
