"""Render a quick-look PNG preview from a raster (Brick 1).

Uses bands 1-3 as displayed channels (for the bundled Sentinel-2 data
the band order is Red, Green, Blue, NIR, so this is true-colour).

The display range is FIXED (0..3500 DN) for every file and date.
A per-image percentile stretch was tried first and rejected: on the
cloudy 2024-10-31 scene it stretches to the bright clouds and crushes
ordinary ground to near-black, making the scene look far darker than
the underlying pixel values are. A fixed range keeps before/after
previews directly comparable; clouds saturate to white, as they should.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling


DISPLAY_MAX = 3500.0  # DN units; same for all bands, files, and dates


def _stretch(band: np.ndarray) -> np.ndarray:
    out = np.clip(band.astype(np.float32) / DISPLAY_MAX, 0, 1)
    return (out * 255).astype(np.uint8)


GEO_MAX_SIDE = 1400  # px cap on the long edge for map-registered previews


def preview_corners_lonlat(path: Path) -> list[list[float]] | None:
    """WGS84 corners [NW, NE, SE, SW] of the raster extent (MapLibre ImageSource order)."""
    from rasterio.warp import transform_bounds

    with rasterio.open(path) as src:
        if src.crs is None:
            return None
        b = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    return [[b[0], b[3]], [b[2], b[3]], [b[2], b[1]], [b[0], b[1]]]


def render_preview_geo(path: Path, max_side: int = GEO_MAX_SIDE) -> bytes:
    """Preview warped to EPSG:3857 (capped ~1400px) for crisp MapLibre alignment.

    Falls back to the native-grid preview when the raster has no CRS.
    Display range stays the fixed 0..3500 DN (see module docstring).
    """
    from rasterio.warp import calculate_default_transform, reproject

    with rasterio.open(path) as src:
        if src.crs is None:
            return render_preview(path, max_side=max_side)
        dst_transform, dst_w, dst_h = calculate_default_transform(
            src.crs, "EPSG:3857", src.width, src.height, *src.bounds
        )
        scale = min(1.0, max_side / max(dst_w, dst_h))
        dst_w = max(1, int(dst_w * scale))
        dst_h = max(1, int(dst_h * scale))
        # Downsampled grid: fewer pixels -> larger pixel size (1/scale).
        dst_transform = rasterio.Affine(
            dst_transform.a / scale, dst_transform.b, dst_transform.c,
            dst_transform.d, dst_transform.e / scale, dst_transform.f,
        )
        band_ids = (1, 2, 3) if src.count >= 3 else (1,)
        chans = []
        for i in band_ids:
            dst = np.zeros((dst_h, dst_w), dtype=np.float32)
            reproject(
                source=rasterio.band(src, i), destination=dst,
                dst_transform=dst_transform, dst_crs="EPSG:3857",
                dst_nodata=0, resampling=Resampling.average,
            )
            chans.append(_stretch(dst))
        if len(chans) == 1:
            chans = [chans[0]] * 3
        img = np.dstack(chans)
    buf = io.BytesIO()
    # JPEG for geo previews: ~10x smaller than PNG at 1400px (audit fix 6).
    Image.fromarray(img).save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def render_preview(path: Path, max_side: int = 512) -> bytes:
    with rasterio.open(path) as src:
        scale = min(1.0, max_side / max(src.width, src.height))
        out_w = max(1, int(src.width * scale))
        out_h = max(1, int(src.height * scale))
        kwargs = {"out_shape": (out_h, out_w), "resampling": Resampling.average}
        if src.count >= 3:
            bands = [_stretch(src.read(i, **kwargs)) for i in (1, 2, 3)]
            img = np.dstack(bands)
        else:
            grey = _stretch(src.read(1, **kwargs))
            img = np.dstack([grey, grey, grey])
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()
