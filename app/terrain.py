"""Terrain sanity: Copernicus DEM slope filter (transparent, never silent).

Fetches/clips `cop-dem-glo-30` from Planetary Computer for the AOI
(cached per AOI+grid), warps elevation onto the optical grid, computes
slope in degrees, and reports slope-filtered flood counts ALONGSIDE the
raw metrics. The Valencia baseline numbers are unchanged; filtered
figures are extra facts the verifier can check. Any failure degrades to
`status: "unavailable"` -- a job never fails because DEM is down.
Disable with PRAMAAN_DEM=off.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from app.autofetch import _signed, _stac_search

BASE_DIR = Path(__file__).resolve().parent.parent
DEM_CACHE = BASE_DIR / "cache" / "dem"
DEFAULT_SLOPE_THRESHOLD_DEG = 15.0


def dem_enabled() -> bool:
    return os.environ.get("PRAMAAN_DEM", "on").strip().lower() not in ("off", "0", "false")


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    """Atomic cache write (tmp + os.replace): concurrent readers never
    see a partial .npy (stress-loop finding, 2026-12-31)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp.npy")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def _load_npy_cache(path: Path):
    """Cached array or None on any read failure (treated as a miss)."""
    try:
        return np.load(path)
    except Exception:  # noqa: BLE001 - corrupt/partial cache = miss, recompute
        return None


def slope_degrees(elevation: np.ndarray, res_x_m: float, res_y_m: float) -> np.ndarray:
    """Slope in degrees from an elevation array on a metre grid."""
    elev = elevation.astype(np.float64)
    gz, gx = np.gradient(elev, res_y_m, res_x_m)
    return np.degrees(np.arctan(np.hypot(gx, gz)))


def _cache_key(bbox, transform, crs, shape) -> str:
    raw = json.dumps([bbox, list(transform)[:6], str(crs), list(shape)], sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def fetch_dem_elevation(bbox_lonlat: list[float], optical_path: Path) -> np.ndarray:
    """Elevation array warped onto the optical grid (STAC cop-dem-glo-30)."""
    with rasterio.open(optical_path) as opt:
        dst_transform, dst_crs = opt.transform, opt.crs
        shape = (opt.height, opt.width)
        res_x, res_y = abs(opt.res[0]), abs(opt.res[1])

    key = _cache_key([round(v, 6) for v in bbox_lonlat], dst_transform, dst_crs, shape)
    DEM_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = DEM_CACHE / f"{key}.npy"
    if cache_file.exists():
        cached = _load_npy_cache(cache_file)
        if cached is not None:
            return cached

    center_lon = (bbox_lonlat[0] + bbox_lonlat[2]) / 2
    center_lat = (bbox_lonlat[1] + bbox_lonlat[3]) / 2
    items = _stac_search("cop-dem-glo-30", bbox_lonlat, "1980-01-01T00:00:00Z/2100-01-01T00:00:00Z", limit=100)
    if not items:
        raise ValueError("No Copernicus DEM items for this AOI.")
    covering = [i for i in items
                if i["bbox"][0] <= center_lon <= i["bbox"][2] and i["bbox"][1] <= center_lat <= i["bbox"][3]]
    item = covering[0] if covering else items[0]
    asset = item["assets"].get("data") or next(iter(item["assets"].values()))
    href = _signed(asset["href"])

    elevation = np.zeros(shape, dtype=np.float32)
    with rasterio.open(href) as src:
        reproject(source=rasterio.band(src, 1), destination=elevation,
                  dst_transform=dst_transform, dst_crs=dst_crs, dst_nodata=0,
                  resampling=Resampling.bilinear)
    _save_npy_atomic(cache_file, elevation)
    return elevation


REFERENCE_WATER_THRESHOLD_PCT = 80  # JRC-GSW occurrence %: permanent water proxy
RELIEF_WINDOW_PX = 51  # ~510 m at 10 m pixels for the local-relief proxy
RELIEF_HIGH_M = 10.0  # relief above this = weak flood plausibility prior


def occurrence_to_mask(occurrence: np.ndarray, threshold_pct: int = REFERENCE_WATER_THRESHOLD_PCT) -> np.ndarray:
    return occurrence >= threshold_pct


def fetch_reference_water_mask(bbox_lonlat: list[float], optical_path: Path,
                               threshold_pct: int = REFERENCE_WATER_THRESHOLD_PCT) -> np.ndarray:
    """Permanent-water reference mask on the optical grid (JRC-GSW occurrence).

    Cached per AOI+grid+threshold. Raises on catalogue/network failure;
    callers degrade to the persistent-water-in pair proxy, labelled.
    """
    with rasterio.open(optical_path) as opt:
        dst_transform, dst_crs = opt.transform, opt.crs
        shape = (opt.height, opt.width)
    key = _cache_key([round(v, 6) for v in bbox_lonlat] + [threshold_pct],
                     dst_transform, dst_crs, shape)
    DEM_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = DEM_CACHE / f"refwater-{key}.npy"
    if cache_file.exists():
        cached = _load_npy_cache(cache_file)
        if cached is not None:
            return cached

    items = _stac_search("jrc-gsw", bbox_lonlat, "2000-01-01T00:00:00Z/2100-01-01T00:00:00Z", limit=10)
    if not items:
        raise ValueError("No JRC Global Surface Water items for this AOI.")
    href = _signed(items[0]["assets"]["occurrence"]["href"])
    occ = np.zeros(shape, dtype=np.float32)
    with rasterio.open(href) as src:
        reproject(source=rasterio.band(src, 1), destination=occ,
                  dst_transform=dst_transform, dst_crs=dst_crs, dst_nodata=0,
                  resampling=Resampling.nearest)
    mask = occurrence_to_mask(occ, threshold_pct)
    _save_npy_atomic(cache_file, mask)
    return mask


def terrain_arrays(optical_path: Path, bbox_lonlat: list[float],
                   threshold_deg: float = DEFAULT_SLOPE_THRESHOLD_DEG,
                   elevation: np.ndarray | None = None) -> dict:
    """Slope + local-relief arrays on the optical grid (V3.2 terrain prior).

    Relief proxy = elevation minus local minimum over ~51px window
    (a HAND-lite plausibility prior, labelled as proxy — not true HAND,
    which needs flow-accumulation preprocessing we do not run).
    """
    from scipy.ndimage import minimum_filter

    if elevation is None:
        elevation = fetch_dem_elevation(bbox_lonlat, optical_path)
    with rasterio.open(optical_path) as opt:
        res_x, res_y = abs(opt.res[0]), abs(opt.res[1])
        if "4326" in str(opt.crs):
            res_x *= 111320.0 * float(np.cos(np.radians(bbox_lonlat[1])))
            res_y *= 111320.0
    valid = elevation > 0
    slope = slope_degrees(np.where(valid, elevation, 0.0), res_x, res_y)
    high_slope = valid & (slope > threshold_deg)
    filled = np.where(valid, elevation, np.nan)
    local_min = minimum_filter(np.where(valid, elevation, np.inf),
                               size=RELIEF_WINDOW_PX, mode="nearest")
    relief = np.where(valid & np.isfinite(local_min), elevation - local_min, np.nan)
    return {"elevation": elevation, "valid": valid, "slope_deg": slope,
            "high_slope": high_slope, "relief_m": relief,
            "relief_high": np.isfinite(relief) & (relief > RELIEF_HIGH_M)}


def slope_filtered_metrics(optical_path: Path, bbox_lonlat: list[float],
                           masks_km2: dict[str, float], pixel_area_m2: float,
                           threshold_deg: float = DEFAULT_SLOPE_THRESHOLD_DEG,
                           elevation: np.ndarray | None = None) -> dict:
    """Slope-filtered counts for named masks (arrays), alongside raw km2.

    masks_km2 maps name -> (mask_array, raw_km2).
    """
    arrays = terrain_arrays(optical_path, bbox_lonlat, threshold_deg, elevation=elevation)
    valid = arrays["valid"]
    high_slope = arrays["high_slope"]
    relief_high = arrays["relief_high"]

    def km2(mask):
        return round(float(mask.sum()) * pixel_area_m2 / 1e6, 3)

    filtered = {}
    for name, (mask, raw_km2) in masks_km2.items():
        kept = mask & ~high_slope
        filtered[name] = {
            "raw_km2": raw_km2,
            "slope_filtered_km2": km2(kept),
            "excluded_high_slope_km2": round(raw_km2 - km2(kept), 3),
        }
    total = float(valid.size)
    return {
        "status": "ok",
        "source": "Copernicus DEM GLO-30 via Planetary Computer (cop-dem-glo-30)",
        "slope_threshold_deg": threshold_deg,
        "high_slope_fraction_of_aoi": round(float(high_slope.sum()) / total, 4) if total else 0.0,
        "high_slope_km2_in_aoi": km2(high_slope),
        "relief_proxy": {
            "method": "elevation minus local minimum (51px window); HAND-lite plausibility prior, not true HAND",
            "relief_high_threshold_m": RELIEF_HIGH_M,
            "relief_high_km2_in_aoi": km2(relief_high),
        },
        "filtered": filtered,
        "note": "Slope filter is a sanity overlay reported alongside raw "
                "metrics; high-slope pixels are steep terrain where SAR/"
                "optical flood signals are less reliable. Raw baseline "
                "numbers are unchanged.",
    }
