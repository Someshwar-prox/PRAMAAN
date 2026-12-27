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
