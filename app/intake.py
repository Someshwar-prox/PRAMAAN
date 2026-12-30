"""Messy-data intake structurer (ENGINE_V2_DESIGN [A]+[B]).

Contract:
- Every uploaded file gets a manifest entry (format, bands, CRS, bounds,
  resolution, georeferencing) plus a band-role hypothesis WITH evidence.
  Nothing is guessed silently: roles carry their basis, and missing
  capabilities become explicit downgrades (e.g. missing SCL).
- Normalization produces ONE canonical working form without touching
  originals: optical pair on a common grid (intersection footprint),
  SAR reprojected onto the optical grid. Already-aligned prepared
  inputs pass through unchanged (Valencia baseline bit-identical).
- Missing SCL: a synthetic all-clear SCL band (class 4) is appended so
  the existing masks code runs, but the result is labelled a
  cloud-unmasked downgrade in the facts packet -- never presented as
  cloud-clear accuracy.
- Non-georeferenced formats (PNG/JPG) are quarantined/rejected with a
  structured explanation: pixel measurements need a CRS + transform.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds

PNG_EXPLANATION = (
    "This file has no georeferencing (no CRS or affine transform), so pixel "
    "positions cannot be placed on Earth and no area in km2 can be measured "
    "from it. Upload a GeoTIFF (.tif/.tiff) with an embedded CRS instead; "
    "PNG/JPG screenshots can be displayed next to results but cannot be "
    "measured."
)


def rejection(filename: str) -> dict:
    return {
        "filename": filename,
        "status": "rejected",
        "code": "not_georeferenced_raster",
        "explanation": PNG_EXPLANATION,
    }


# ---- Band-role hypothesis (filename tokens > band-count patterns) ----
_TOKEN_ROLES = [
    (re.compile(r"\bB04\b|_RED\b|_R_", re.I), "R"),
    (re.compile(r"\bB03\b|_GREEN\b|_G_", re.I), "G"),
    (re.compile(r"\bB02\b|_BLUE\b|_B_", re.I), "B"),
    (re.compile(r"\bB08\b|_NIR\b", re.I), "NIR"),
    (re.compile(r"\bSCL\b", re.I), "SCL"),
    (re.compile(r"\bVV\b", re.I), "VV"),
    (re.compile(r"\bVH\b", re.I), "VH"),
]


def detect_band_roles(filename: str, band_count: int, dtypes: list[str]) -> dict:
    """Return {roles: [...per band...], evidence: [...], confidence: str}."""
    tokens = [role for pat, role in _TOKEN_ROLES if pat.search(filename or "")]
    if tokens and len(tokens) == band_count:
        return {"roles": tokens,
                "evidence": [f"filename tokens indicate {tokens}"],
                "confidence": "high (filename)"}
    if band_count == 5:
        return {"roles": ["R", "G", "B", "NIR", "SCL"],
                "evidence": ["5-band stack matches the prepared Sentinel-2 contract (R,G,B,NIR,SCL)"],
                "confidence": "medium (band count)"}
    if band_count == 4:
        return {"roles": ["R", "G", "B", "NIR"],
                "evidence": ["4-band stack assumed R,G,B,NIR; no SCL band present"],
                "confidence": "medium (band count)"}
    if band_count == 3:
        return {"roles": ["R", "G", "B"],
                "evidence": ["3-band stack assumed RGB only; no NIR (NDWI/NDVI unavailable)"],
                "confidence": "medium (band count)"}
    if band_count == 2:
        return {"roles": ["VV", "VH"],
                "evidence": ["2-band stack assumed SAR VV,VH"],
                "confidence": "medium (band count)"}
    return {"roles": ["unknown"] * band_count,
            "evidence": [f"{band_count} band(s) do not match a known prepared contract"],
            "confidence": "low"}


def inspect_file(path: Path, filename: str) -> dict:
    """Manifest entry for one file. Unreadable/non-raster -> rejected entry."""
    suffix = Path(filename).suffix.lower()
    if suffix not in (".tif", ".tiff"):
        return {**rejection(filename), "format": suffix or "unknown", "georeferenced": False}
    try:
        with rasterio.open(path) as src:
            crs = src.crs
            bounds_ll = None
            if crs is not None:
                bounds_ll = [round(v, 6) for v in transform_bounds(crs, "EPSG:4326", *src.bounds)]
            roles = detect_band_roles(filename, src.count, list(src.dtypes))
            return {
                "filename": filename,
                "status": "ok",
                "format": src.driver,
                "size_bytes": path.stat().st_size,
                "band_count": src.count,
                "band_dtypes": list(src.dtypes),
                "width": src.width,
                "height": src.height,
                "crs": str(crs) if crs else None,
                "bounds_lonlat": bounds_ll,
                "resolution": [round(abs(r), 6) for r in src.res],
                "nodata": src.nodata,
                "georeferenced": crs is not None,
                "band_roles": roles["roles"],
                "band_role_evidence": roles["evidence"],
                "band_role_confidence": roles["confidence"],
            }
    except Exception as exc:  # unreadable as raster
        return {"filename": filename, "status": "rejected",
                "code": "unreadable_raster",
                "explanation": f"Could not read as a raster: {exc}",
                "format": suffix, "georeferenced": False}


def build_dataset_manifest(entries: dict[str, dict]) -> dict:
    """Entries keyed by slot (optical_before, ...) -> capabilities + downgrades."""
    downgrades: list[str] = []
    rejected = [e for e in entries.values() if e.get("status") == "rejected"]

    def roles(slot: str) -> list[str]:
        return (entries.get(slot) or {}).get("band_roles") or []

    optical_roles = roles("optical_before") or roles("optical_after")
    has_scl = "SCL" in optical_roles
    has_nir = "NIR" in optical_roles
    sar_roles = roles("sar_before")
    if optical_roles and not has_scl:
        downgrades.append(
            "missing-SCL downgrade: no SCL cloud band; cloud pixels are NOT "
            "masked and optical areas are unmasked estimates (lower confidence)")
    if optical_roles and not has_nir:
        downgrades.append("no NIR band: NDWI/NDVI measurement unavailable")
    return {
        "files": entries,
        "capabilities": {
            "optical_ndwi": bool(has_nir),
            "cloud_masked_by_scl": has_scl,
            "sar_candidate": "VV" in sar_roles,
        },
        "downgrades": downgrades,
        "rejected": rejected,
    }


# ---- Normalization ----
def _grid_of(path: Path):
    with rasterio.open(path) as src:
        return {"crs": src.crs, "transform": src.transform,
                "width": src.width, "height": src.height, "count": src.count,
                "dtype": src.dtypes[0]}


def _same_grid(a: Path, b: Path) -> bool:
    ga, gb = _grid_of(a), _grid_of(b)
    return (ga["crs"] == gb["crs"] and ga["transform"] == gb["transform"]
            and ga["width"] == gb["width"] and ga["height"] == gb["height"])


def _warp_file_to_grid(src_path: Path, dst_path: Path, crs, transform, width, height,
                       band_count: int, nodata=0) -> None:
    with rasterio.open(src_path) as src:
        profile = {"driver": "GTiff", "height": height, "width": width,
                   "count": band_count, "dtype": "uint16", "crs": crs,
                   "transform": transform, "compress": "deflate"}
        with rasterio.open(dst_path, "w", **profile) as out:
            for i in range(1, band_count + 1):
                dst = np.zeros((height, width), dtype=np.uint16)
                reproject(source=rasterio.band(src, i), destination=dst,
                          dst_transform=transform, dst_crs=crs, dst_nodata=nodata,
                          resampling=Resampling.nearest)
                out.write(dst, i)


def _common_grid(before_path: Path, after_path: Path):
    """Intersection footprint on the before file's CRS/resolution grid."""
    with rasterio.open(before_path) as b, rasterio.open(after_path) as a:
        crs = b.crs
        bb = b.bounds
        ab = transform_bounds(a.crs, crs, *a.bounds) if a.crs != crs else a.bounds
        left, bottom = max(bb.left, ab[0]), max(bb.bottom, ab[1])
        right, top = min(bb.right, ab[2]), min(bb.top, ab[3])
        if left >= right or bottom >= top:
            raise ValueError("Optical pair footprints do not overlap; cannot align.")
        res_x, res_y = abs(b.res[0]), abs(b.res[1])
        width = max(1, int(math.ceil((right - left) / res_x)))
        height = max(1, int(math.ceil((top - bottom) / res_y)))
        transform = rasterio.Affine(res_x * (1 if b.transform.a >= 0 else -1), 0, left,
                                    0, -res_y if b.transform.e < 0 else res_y, top)
        return crs, transform, width, height


def normalize_optical_pair(before_path: Path, after_path: Path, out_dir: Path) -> dict:
    """Return {before, after, missing_scl, reprojected, original_band_counts}.

    Pass-through (original paths) when grids already match and SCL exists.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(before_path) as b:
        b_count, b_crs = b.count, b.crs
    with rasterio.open(after_path) as a:
        a_count = a.count
    if b_crs is None:
        raise ValueError("Before optical file is not georeferenced (no CRS).")
    if b_count < 4 or a_count < 4:
        raise ValueError(
            "Optical measurement needs at least 4 bands (R,G,B,NIR); "
            f"got before={b_count}, after={a_count}. RGB-only files cannot "
            "support NDWI/NDVI area measurement.")

    missing_scl = b_count < 5 or a_count < 5
    aligned = _same_grid(before_path, after_path)
    info = {"missing_scl": missing_scl, "reprojected": not aligned,
            "original_band_counts": {"before": b_count, "after": a_count}}

    def finalize(src: Path, dest_name: str, grid=None) -> Path:
        dest = out_dir / dest_name
        if grid is None:
            crs, transform, width, height = None, None, None, None
            with rasterio.open(src) as s:
                crs, transform, width, height = s.crs, s.transform, s.width, s.height
        else:
            crs, transform, width, height = grid
        band_count = 5  # canonical: R,G,B,NIR,SCL (synthetic SCL if absent)
        with rasterio.open(src) as s:
            profile = {"driver": "GTiff", "height": height, "width": width,
                       "count": band_count, "dtype": "uint16", "crs": crs,
                       "transform": transform, "compress": "deflate"}
            with rasterio.open(dest, "w", **profile) as out:
                for i in range(1, min(s.count, 4) + 1):
                    dst = np.zeros((height, width), dtype=np.uint16)
                    if grid is None and s.count >= 5:
                        dst = s.read(i)
                    else:
                        reproject(source=rasterio.band(s, i), destination=dst,
                                  dst_transform=transform, dst_crs=crs, dst_nodata=0,
                                  resampling=Resampling.nearest)
                    out.write(dst, i)
                if s.count >= 5 and grid is None:
                    out.write(s.read(5), 5)
                elif s.count >= 5:
                    dst = np.zeros((height, width), dtype=np.uint16)
                    reproject(source=rasterio.band(s, 5), destination=dst,
                              dst_transform=transform, dst_crs=crs, dst_nodata=0,
                              resampling=Resampling.nearest)
                    out.write(dst, 5)
                else:
                    # Synthetic all-clear SCL (class 4 = vegetation, valid):
                    # cloud masking is thereby DISABLED and disclosed as a
                    # downgrade upstream -- never presented as clear-sky.
                    out.write(np.full((height, width), 4, dtype=np.uint16), 5)
        return dest

    if aligned and not missing_scl:
        return {"before": before_path, "after": after_path, **info}

    grid = None if aligned else _common_grid(before_path, after_path)
    nb = finalize(before_path, "normalized_before.tif", grid)
    na = finalize(after_path, "normalized_after.tif", grid)
    return {"before": nb, "after": na, **info}


def normalize_sar_pair(sar_before: Path, sar_after: Path, optical_path: Path,
                       out_dir: Path) -> dict:
    """Reproject SAR onto the optical grid unless already on it (pass-through)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"reprojected": False}
    if _same_grid(sar_before, optical_path) and _same_grid(sar_after, optical_path):
        return {"before": sar_before, "after": sar_after, **info}
    og = _grid_of(optical_path)

    def warp(src: Path, name: str) -> Path:
        dest = out_dir / name
        with rasterio.open(src) as s:
            if s.count < 2:
                raise ValueError(f"{src.name}: SAR needs 2 bands (VV,VH); has {s.count}.")
            profile = {"driver": "GTiff", "height": og["height"], "width": og["width"],
                       "count": 2, "dtype": "uint16", "crs": og["crs"],
                       "transform": og["transform"], "compress": "deflate"}
            with rasterio.open(dest, "w", **profile) as out:
                for i in (1, 2):
                    dst = np.zeros((og["height"], og["width"]), dtype=np.float32)
                    reproject(source=rasterio.band(s, i), destination=dst,
                              dst_transform=og["transform"], dst_crs=og["crs"],
                              dst_nodata=0, resampling=Resampling.average)
                    out.write(np.clip(np.nan_to_num(dst), 0, 65535).astype(np.uint16), i)
        return dest

    return {"before": warp(sar_before, "normalized_sar_before.tif"),
            "after": warp(sar_after, "normalized_sar_after.tif"),
            "reprojected": True}
