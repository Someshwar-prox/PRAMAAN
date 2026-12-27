"""Download and clip the real Valencia Sentinel-2 pair used in Brick 1.

Data: Copernicus Sentinel-2 L2A via Microsoft Planetary Computer STAC.
The 2024-10-31 acquisition is partly cloudy (as the real storm was);
that is intentional -- Brick 1/2 must measure it, not hide it.

Outputs (window-clipped to the AOI):
    bands 1=R(B04) 2=G(B03) 3=B(B02) 4=NIR(B08) 5=SCL scene classification
    (native 20 m, nearest-neighbour resampled onto the 10 m grid)
    data/valencia/before_20241026.tif
    data/valencia/after_20241031.tif

Attribution (see data/README.md): Contains modified Copernicus Sentinel data 2024.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds

STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SIGN_ENDPOINT = "https://planetarycomputer.microsoft.com/api/sas/v1/sign?href={href}"

# AOI south of Valencia used for the Brick 0 catalogue queries (lon/lat).
AOI_LL = (-0.55, 39.35, -0.35, 39.50)

BEFORE_ITEM = "S2A_MSIL2A_20241026T105131_R051_T30SYJ_20241026T150453"
AFTER_ITEM = "S2B_MSIL2A_20241031T105109_R051_T30SYJ_20241031T133016"

# File band order -> Sentinel-2 asset keys.
BAND_ASSETS = ["B04", "B03", "B02", "B08"]

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "valencia"


def stac_item(item_id: str) -> dict:
    body = json.dumps(
        {"collections": ["sentinel-2-l2a"], "ids": [item_id]}
    ).encode()
    req = urllib.request.Request(
        STAC_SEARCH, data=body,
        headers={"Content-Type": "application/json", "User-Agent": "pramaan/0.1"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        features = json.load(r)["features"]
    if not features:
        raise RuntimeError(f"STAC item not found: {item_id}")
    return features[0]


def signed(href: str) -> str:
    url = SIGN_ENDPOINT.format(href=urllib.parse.quote(href, safe=""))
    req = urllib.request.Request(url, headers={"User-Agent": "pramaan/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["href"]


def clip_item(item_id: str, dest: Path) -> dict:
    item = stac_item(item_id)
    arrays = []
    profile = None
    for asset_key in BAND_ASSETS:
        href = signed(item["assets"][asset_key]["href"])
        with rasterio.open(href) as src:
            bounds = transform_bounds("EPSG:4326", src.crs, *AOI_LL)
            window = from_bounds(*bounds, transform=src.transform)
            window = window.intersection(
                rasterio.windows.Window(0, 0, src.width, src.height)
            )
            data = src.read(1, window=window)
            if profile is None:
                profile = src.profile.copy()
                profile.update(
                    count=len(BAND_ASSETS), height=data.shape[0],
                    width=data.shape[1], driver="GTiff",
                    transform=rasterio.windows.transform(
                        window, src.transform),
                    compress="deflate",
                )
            arrays.append(data)
    # SCL is a 20 m categorical band: nearest-neighbour onto the 10 m grid.
    href = signed(item["assets"]["SCL"]["href"])
    with rasterio.open(href) as src:
        scl_bounds = transform_bounds("EPSG:4326", src.crs, *AOI_LL)
        scl_window = from_bounds(*scl_bounds, transform=src.transform)
        scl_window = scl_window.intersection(
            rasterio.windows.Window(0, 0, src.width, src.height))
        scl = src.read(
            1, window=scl_window,
            out_shape=(arrays[0].shape[0], arrays[0].shape[1]),
            resampling=Resampling.nearest)
        arrays.append(scl)
    profile.update(count=len(BAND_ASSETS) + 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dest, "w", **profile) as dst:
        for i, arr in enumerate(arrays, start=1):
            dst.write(arr, i)
    return {
        "item_id": item_id,
        "datetime": item["properties"].get("datetime"),
        "cloud_cover_pct": item["properties"].get("eo:cloud_cover"),
        "output": str(dest),
        "shape": [int(arrays[0].shape[0]), int(arrays[0].shape[1])],
    }


def main() -> None:
    results = [
        clip_item(BEFORE_ITEM, OUT_DIR / "before_20241026.tif"),
        clip_item(AFTER_ITEM, OUT_DIR / "after_20241031.tif"),
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
