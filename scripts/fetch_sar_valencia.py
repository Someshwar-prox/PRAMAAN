"""Download and reproject the Sentinel-1 pair used in Brick 3.

Pair: relative orbit 110, 2024-10-20 (before) -> 2024-11-01 (after),
VV+VH GRD amplitude, average-resampled onto the Sentinel-2 grid of
data/valencia/before_20241026.tif (run scripts/fetch_valencia_data.py
first). Adjacent slices of each pass are merged (later slice wins in
the overlap, which is the same acquisition).

Outputs (uint16 DN amplitude, band1=VV, band2=VH, EPSG:32630, nodata=0
where no slice covered the pixel):
    data/valencia/sar_before_20241020.tif
    data/valencia/sar_after_20241101.tif

Attribution (see data/README.md): Contains modified Copernicus Sentinel data 2024.
Note: DN amplitude is uncalibrated. Brick 3 converts to *relative* dB
(10*log10(smoothed intensity)); thresholds calibrated on these files
do not transfer to other scenes without recalibration.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SIGN_ENDPOINT = "https://planetarycomputer.microsoft.com/api/sas/v1/sign?href={href}"

ITEMS = {
    "before": [
        "S1A_IW_GRDH_1SDV_20241020T060207_20241020T060232_056182_06E074",
        "S1A_IW_GRDH_1SDV_20241020T060232_20241020T060257_056182_06E074",
    ],
    "after": [
        "S1A_IW_GRDH_1SDV_20241101T060207_20241101T060232_056357_06E766",
        "S1A_IW_GRDH_1SDV_20241101T060232_20241101T060257_056357_06E766",
    ],
}

BASE = Path(__file__).resolve().parent.parent
OUT_DIR = BASE / "data" / "valencia"
DST_REF = OUT_DIR / "before_20241026.tif"


def stac_item(item_id: str) -> dict:
    body = json.dumps({"collections": ["sentinel-1-grd"], "ids": [item_id]}).encode()
    req = urllib.request.Request(
        STAC_SEARCH, data=body,
        headers={"Content-Type": "application/json", "User-Agent": "pramaan/0.1"})
    features = json.load(urllib.request.urlopen(req, timeout=60))["features"]
    if not features:
        raise RuntimeError(f"STAC item not found: {item_id}")
    return features[0]


def signed(href: str) -> str:
    url = SIGN_ENDPOINT.format(href=urllib.parse.quote(href, safe=""))
    req = urllib.request.Request(url, headers={"User-Agent": "pramaan/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["href"]


def reproject_pol(item_ids: list[str], pol: str, dst_shape, dst_transform, dst_crs) -> np.ndarray:
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    for iid in item_ids:
        href = signed(stac_item(iid)["assets"][pol]["href"])
        with rasterio.open(href) as src:
            tmp = np.full(dst_shape, np.nan, dtype=np.float32)
            reproject(source=rasterio.band(src, 1), destination=tmp,
                      dst_transform=dst_transform, dst_crs=dst_crs,
                      resampling=Resampling.average, dst_nodata=np.nan)
            take = np.isfinite(tmp)
            dst[take] = tmp[take]
    return dst


def main() -> None:
    with rasterio.open(DST_REF) as ref:
        shape, transform, crs = (ref.height, ref.width), ref.transform, ref.crs
        profile = ref.profile.copy()
    profile.update(count=2, dtype="uint16", nodata=0, compress="deflate")
    summary = {}
    for label, dest_name in [("before", "sar_before_20241020.tif"),
                             ("after", "sar_after_20241101.tif")]:
        bands = []
        for pol in ("vv", "vh"):
            arr = reproject_pol(ITEMS[label], pol, shape, transform, crs)
            coverage = float(np.isfinite(arr).mean())
            bands.append(np.clip(np.nan_to_num(arr), 0, 65535).astype(np.uint16))
            print(f"{label} {pol}: coverage={coverage:.1%}")
        dest = OUT_DIR / dest_name
        with rasterio.open(dest, "w", **profile) as out:
            for i, arr in enumerate(bands, start=1):
                out.write(arr, i)
        summary[label] = {"items": ITEMS[label], "output": dest_name}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
