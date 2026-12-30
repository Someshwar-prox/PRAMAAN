"""Brick 2: deterministic optical water masks from a Sentinel-2 pair.

Method (no AI, no learned model):
- NDWI = (Green - NIR) / (Green + NIR) per date; water where NDWI
  passes a threshold.
- Cloud/shadow-contaminated pixels are excluded using the Sentinel-2
  SCL band (band 5 in our files). Invalid SCL values follow the
  Copernicus Sentinel-2 documentation invalid-observation list:
  0 no-data, 1 saturated/defective, 3 cloud shadow,
  7 cloud low-probability/unclassified, 8 cloud medium-probability,
  9 cloud high-probability, 10 thin cirrus.
  Source: https://documentation.dataspace.copernicus.eu/Data/SentinelMissions/Sentinel2.html
- Statistics are reported ONLY over pixels clear on both dates, with
  the excluded (cloudy) fraction stated alongside. Areas are measured
  pixel counts x pixel area -- never extrapolated over clouds.

Known limitation: sediment-laden floodwater and mud-covered fields do
not behave like clear open water spectrally, so NDWI systematically
depends on threshold choice. We therefore publish a sensitivity table
across thresholds instead of a single unqualified number, and label
the output an optical open-water estimate on clear-sky pixels.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling

SCL_INVALID = (0, 1, 3, 7, 8, 9, 10)
PRIMARY_THRESHOLD = 0.2
SENSITIVITY_THRESHOLDS = (0.0, 0.1, 0.2, 0.3)


def _load(path: Path):
    with rasterio.open(path) as src:
        if src.count < 5:
            raise ValueError(
                f"{path.name}: needs 5 bands (R, G, B, NIR, SCL); "
                f"this file has {src.count}. Re-run "
                f"scripts/fetch_valencia_data.py for bundled data.")
        bands = [src.read(i) for i in range(1, 6)]
        return bands, abs(src.res[0] * src.res[1])


def compute_masks(before_path: Path, after_path: Path) -> dict:
    (rb, gb, _bb, nb, scl_b), px_m2 = _load(before_path)
    (ra, ga, _ba, na, scl_a), _ = _load(after_path)
    if rb.shape != ra.shape:
        raise ValueError(
            f"Band shapes differ (before {rb.shape}, after {ra.shape}); "
            f"alignment is required before computing.")

    def ndwi(g, n):
        return (g.astype(np.float32) - n) / (g.astype(np.float32) + n + 1e-6)

    wb, wa = ndwi(gb, nb), ndwi(ga, na)
    cloud_b = np.isin(scl_b, SCL_INVALID)
    cloud_a = np.isin(scl_a, SCL_INVALID)
    clear = ~cloud_b & ~cloud_a
    total = clear.size
    clear_n = int(clear.sum())

    def km2(mask: np.ndarray) -> float:
        return round(float(mask.sum()) * px_m2 / 1e6, 3)

    def ndvi(r, n):
        return (n.astype(np.float32) - r) / (n.astype(np.float32) + r + 1e-6)

    ndvi_b, ndvi_a = ndvi(rb, nb), ndvi(ra, na)
    ndvi_before = round(float(ndvi_b[clear].mean()), 4) if clear.any() else None
    ndvi_after = round(float(ndvi_a[clear].mean()), 4) if clear.any() else None

    sensitivity = []
    for t in SENSITIVITY_THRESHOLDS:
        sensitivity.append({
            "threshold": t,
            "water_before_km2": km2(clear & (wb >= t)),
            "water_after_km2": km2(clear & (wa >= t)),
            "gain_km2": km2(clear & (wa >= t) & (wb < t)),
        })

    return {
        "method": "NDWI open-water estimate on pixels clear (per SCL) on both dates",
        "primary_threshold": PRIMARY_THRESHOLD,
        "pixel_area_m2": px_m2,
        "total_pixels": int(total),
        "clear_pixels": clear_n,
        "clear_fraction": round(clear_n / total, 4) if total else 0.0,
        "cloud_excluded_before_pct": round(float(cloud_b.mean()) * 100, 2),
        "cloud_excluded_after_pct": round(float(cloud_a.mean()) * 100, 2),
        "cloud_excluded_either_pct": round(float((cloud_b | cloud_a).mean()) * 100, 2),
        "primary": sensitivity[SENSITIVITY_THRESHOLDS.index(PRIMARY_THRESHOLD)],
        "sensitivity": sensitivity,
        "ndvi_clear_mean_before": ndvi_before,
        "ndvi_clear_mean_after": ndvi_after,
        "ndvi_clear_delta": (round(ndvi_after - ndvi_before, 4)
                             if ndvi_before is not None and ndvi_after is not None else None),
        "_masks": {  # internal, stripped before API responses
            "clear": clear,
            "gain": clear & (wa >= PRIMARY_THRESHOLD) & (wb < PRIMARY_THRESHOLD),
            "persistent": clear & (wa >= PRIMARY_THRESHOLD) & (wb >= PRIMARY_THRESHOLD),
            "cloud_either": cloud_b | cloud_a,
        },
    }


def render_overlay(before_path: Path, after_path: Path, max_side: int = 768) -> bytes:
    """True-colour after-scene dimmed under water/cloud overlay classes."""
    stats = compute_masks(before_path, after_path)
    masks = stats.pop("_masks")
    with rasterio.open(after_path) as src:
        scale = min(1.0, max_side / max(src.width, src.height))
        out_w = max(1, int(src.width * scale))
        out_h = max(1, int(src.height * scale))
        chans = []
        for i in (1, 2, 3):
            band = src.read(i, out_shape=(out_h, out_w),
                            resampling=Resampling.average)
            chans.append((np.clip(band.astype(np.float32) / 3500.0, 0, 1) * 255))
    img = np.dstack(chans).astype(np.float32) * 0.55

    def decimate(m: np.ndarray) -> np.ndarray:
        # Nearest-neighbour resample over the FULL extent so mask pixels
        # stay registered with the base image at the same output size.
        img = Image.fromarray((m.astype(np.uint8)) * 255)
        return np.asarray(img.resize((out_w, out_h), Image.NEAREST)) > 0

    cloud = decimate(masks["cloud_either"])
    img[cloud] = img[cloud] * 0.35 + np.array([205.0, 205.0, 200.0]) * 0.65
    persistent = decimate(masks["persistent"]) & ~cloud
    img[persistent] = [0, 150, 200]
    gain = decimate(masks["gain"]) & ~cloud
    img[gain] = [0, 229, 255]  # Electric Cyan: optical confirmed

    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()
