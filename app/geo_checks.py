"""Raster metadata inspection and pair-compatibility checks (Brick 1).

Everything here is computed from the actual GeoTIFF files with rasterio.
Nothing is assumed: unreadable or non-georeferenced files produce
explicit fail checks, never silent passes.
"""

from __future__ import annotations

from pathlib import Path

import rasterio
from rasterio.warp import transform_bounds


def _check(check_id: str, name: str, status: str, detail: str) -> dict:
    return {"id": check_id, "name": name, "status": status, "detail": detail}


def inspect_raster(path: Path, label: str, filename: str) -> dict:
    """Inspect one raster file. Raises rasterio errors to the caller."""
    with rasterio.open(path) as src:
        crs = src.crs
        bounds_ll = None
        if crs is not None:
            bounds_ll = [round(v, 6) for v in
                         transform_bounds(crs, "EPSG:4326", *src.bounds)]
        res_x, res_y = src.res
        info = {
            "label": label,
            "filename": filename,
            "readable": True,
            "error": None,
            "driver": src.driver,
            "width": src.width,
            "height": src.height,
            "band_count": src.count,
            "band_dtypes": list(src.dtypes),
            "crs": str(crs) if crs else None,
            "bounds_crs": [round(v, 3) for v in src.bounds],
            "bounds_lonlat": bounds_ll,
            "resolution": [round(abs(res_x), 6), round(abs(res_y), 6)],
            "nodata": src.nodata,
            "checks": [
                _check("readable", "File readable as raster", "pass",
                       f"{src.driver} raster, {src.width}x{src.height}, "
                       f"{src.count} band(s), dtype {', '.join(src.dtypes)}"),
                _check(
                    "georeferenced", "Georeferenced (CRS present)",
                    "pass" if crs else "fail",
                    f"CRS: {crs}" if crs else
                    "No CRS found -- pixel locations are unknown; "
                    "this file cannot be compared geographically."),
            ],
        }
    return info


def _overlap(a: list[float], b: list[float]) -> tuple[float, float]:
    """Return (coverage of smaller bbox, IoU) for lon/lat bboxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    if min(area_a, area_b) <= 0:
        return 0.0, 0.0
    return inter / min(area_a, area_b), inter / max(area_a + area_b - inter, 1e-18)


def pair_checks(before: dict, after: dict) -> list[dict]:
    checks = []
    if not before.get("bounds_lonlat") or not after.get("bounds_lonlat"):
        return [_check("comparable", "Pair comparable", "fail",
                       "At least one file is not georeferenced; "
                       "geographic comparison is not possible.")]

    coverage, iou = _overlap(before["bounds_lonlat"], after["bounds_lonlat"])
    if coverage >= 0.999:
        status, detail = "pass", f"Footprints coincide (coverage of smaller: {coverage:.1%})."
    elif coverage >= 0.8:
        status = "warn"
        detail = (f"Partial overlap: {coverage:.1%} of the smaller "
                  f"footprint overlaps (IoU {iou:.1%}). Change analysis "
                  f"could only cover the overlapping part.")
    elif coverage > 0:
        status = "fail"
        detail = (f"Footprints barely overlap ({coverage:.1%} of the "
                  f"smaller, IoU {iou:.1%}). These images do not cover "
                  f"the same area well enough to compare.")
    else:
        status = "fail"
        detail = "Footprints do not overlap at all. These images cover different areas."
    checks.append(_check("overlap", "Same-area overlap", status, detail))

    if before["crs"] == after["crs"]:
        checks.append(_check("crs_match", "Same CRS", "pass",
                             f"Both are {before['crs']}."))
    else:
        checks.append(_check(
            "crs_match", "Same CRS", "fail",
            f"CRS differ: before={before['crs']}, after={after['crs']}. "
            f"Alignment/reprojection is required before comparison "
            f"(not done silently in Brick 1)."))

    rx = (before["resolution"], after["resolution"])
    rel = max(abs(rx[0][0] - rx[1][0]) / max(rx[0][0], 1e-12),
              abs(rx[0][1] - rx[1][1]) / max(rx[0][1], 1e-12))
    if rel < 0.01:
        checks.append(_check("resolution_match", "Matching resolution", "pass",
                             f"Before {rx[0]}, after {rx[1]}."))
    elif rel < 0.2:
        checks.append(_check("resolution_match", "Matching resolution", "warn",
                             f"Resolutions differ (before {rx[0]}, after {rx[1]}); "
                             f"alignment will be needed."))
    else:
        checks.append(_check("resolution_match", "Matching resolution", "fail",
                             f"Resolutions differ greatly (before {rx[0]}, "
                             f"after {rx[1]}); alignment is required."))
    return checks


def analyse_pair(before_path: Path, after_path: Path,
                 before_name: str, after_name: str) -> dict:
    before = inspect_raster(before_path, "before", before_name)
    after = inspect_raster(after_path, "after", after_name)
    return {
        "before": before,
        "after": after,
        "pair_checks": pair_checks(before, after),
    }
