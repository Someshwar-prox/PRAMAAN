"""Auto-fetch Sentinel scenes by place + dates (STAC -> canonical files).

Scene selection is deterministic and reported in the manifest:
- Optical: same-tile before/after pair minimising the time gap
  across the user's windows (tightest bracket around the event),
  subject to the cloud-cover cap; ties broken by cloud cover.
- SAR: same relative-orbit before/after pair (latest before pass,
  earliest after pass within the windows), slices merged.

Fetched COGs are window-clipped to the requested bbox (range reads,
no full-tile downloads). SAR is reprojected onto the optical grid so
downstream Bricks 1-3 consume exactly the prepared contract they
already expect. Results are cached per job under cache/fetches/.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds, transform as window_transform

STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SIGN_ENDPOINT = "https://planetarycomputer.microsoft.com/api/sas/v1/sign?href={href}"
MAX_CANONICAL_PIXELS = 16_000_000  # ~4000x4000 at 10 m; bigger areas need async jobs (later)


def _signed(href: str) -> str:
    url = SIGN_ENDPOINT.format(href=urllib.parse.quote(href, safe=""))
    req = urllib.request.Request(url, headers={"User-Agent": "pramaan/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["href"]


def _stac_search(collection: str, bbox: list[float], dt: str, limit: int = 200) -> list[dict]:
    body = json.dumps({"collections": [collection], "bbox": bbox,
                       "datetime": dt, "limit": limit}).encode()
    req = urllib.request.Request(
        STAC_SEARCH, data=body,
        headers={"Content-Type": "application/json", "User-Agent": "pramaan/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["features"]


def _tile_of(item_id: str) -> str | None:
    m = re.search(r"_(T\w{5})_", item_id)
    return m.group(1) if m else None


def _cloud(item: dict) -> float:
    v = item["properties"].get("eo:cloud_cover")
    return float(v) if v is not None else 100.0


def _parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _coverage(item: dict, bbox: list[float]) -> float:
    b = item.get("bbox") or []
    if len(b) != 4:
        return 0.0
    ix = max(0.0, min(b[2], bbox[2]) - max(b[0], bbox[0]))
    iy = max(0.0, min(b[3], bbox[3]) - max(b[1], bbox[1]))
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    return (ix * iy / area) if area > 0 else 0.0


def select_optical_pair(before_items: list[dict], after_items: list[dict],
                        max_cloud: float, bbox: list[float] | None = None,
                        event_date: str | None = None) -> tuple[dict, dict]:
    """Tightest bracket, with event-peak proximity (Fix 5).

    Score = bracket gap + 2×|after − event_date| (when event_date given):
    between similar gaps, the scene closest to the event start wins —
    flood extent is usually nearer peak then, not days later.
    """
    def by_tile(items):
        out: dict[str, list[dict]] = {}
        for it in items:
            # Require the tile to actually cover the requested box,
            # not merely touch its edge (sliver-pair trap).
            if bbox is not None and _coverage(it, bbox) < 0.8:
                continue
            t = _tile_of(it["id"])
            if t:
                out.setdefault(t, []).append(it)
        return out

    b_tiles, a_tiles = by_tile(before_items), by_tile(after_items)
    best = None
    for tile in sorted(set(b_tiles) & set(a_tiles)):
        for b in b_tiles[tile]:
            if _cloud(b) > max_cloud:
                continue
            for a in a_tiles[tile]:
                if _cloud(a) > max_cloud:
                    continue
                a_dt = _parse_dt(a["properties"]["datetime"])
                gap = (a_dt - _parse_dt(b["properties"]["datetime"])).days
                if gap <= 0:
                    continue
                peak_penalty = 0
                if event_date:
                    from datetime import date as _date

                    y, m, d = (int(x) for x in event_date.split("-"))
                    peak_penalty = 2 * abs((a_dt.date() - _date(y, m, d)).days)
                score = (gap + peak_penalty, max(_cloud(b), _cloud(a)), _cloud(b) + _cloud(a))
                if best is None or score < best[0]:
                    best = (score, b, a)
    if best is None:
        raise ValueError(
            "No same-tile Sentinel-2 pair found in the date windows "
            f"at cloud cover < {max_cloud}% covering at least 80% of the box. "
            "Widen the windows, raise max cloud, or adjust the box (it may "
            "straddle a tile boundary).")
    return best[1], best[2]


def select_sar_pair(before_items: list[dict], after_items: list[dict]) -> tuple[int, list[dict], list[dict]]:
    def by_orbit(items):
        out: dict[int, list[dict]] = {}
        for it in items:
            orb = it["properties"].get("sat:relative_orbit")
            if orb is not None:
                out.setdefault(int(orb), []).append(it)
        return out

    b_orb, a_orb = by_orbit(before_items), by_orbit(after_items)
    common = sorted(set(b_orb) & set(a_orb))
    if not common:
        raise ValueError("No same-relative-orbit Sentinel-1 pair found in the date windows.")
    best = None
    for orb in common:
        b_date = max(_parse_dt(i["properties"]["datetime"]).date() for i in b_orb[orb])
        a_date = min(_parse_dt(i["properties"]["datetime"]).date() for i in a_orb[orb])
        gap = (a_date - b_date).days
        if gap <= 0:
            continue
        if best is None or gap < best[0]:
            b_items = [i for i in b_orb[orb]
                       if _parse_dt(i["properties"]["datetime"]).date() == b_date]
            a_items = [i for i in a_orb[orb]
                       if _parse_dt(i["properties"]["datetime"]).date() == a_date]
            best = (gap, orb, b_items, a_items)
    if best is None:
        raise ValueError("Sentinel-1 pairs exist but none has after-date later than before-date.")
    return best[1], best[2], best[3]


def _temporal_median(arrays: list[np.ndarray], zero_is_nodata: bool = False) -> np.ndarray:
    """Per-pixel temporal median across scene stacks (Fix 2).

    Single-scene stacks pass through unchanged. SAR stacks treat 0 as
    nodata (uncovered swath edges) via nanmedian.
    """
    if len(arrays) == 1:
        return arrays[0]
    import warnings

    stack = np.stack(arrays).astype(np.float32)
    if zero_is_nodata:
        stack = np.where(stack > 0, stack, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(stack, axis=0)
        return np.nan_to_num(med)
    return np.median(stack, axis=0)


def select_optical_stack(items: list[dict], chosen: dict, max_cloud: float,
                         bbox: list[float], max_n: int = 3, window_days: int = 5) -> list[dict]:
    """Same-tile scenes near the chosen scene date for median compositing."""
    tile = _tile_of(chosen["id"])
    chosen_dt = _parse_dt(chosen["properties"]["datetime"])
    cands = []
    for it in items:
        if _tile_of(it["id"]) != tile or _cloud(it) > max_cloud:
            continue
        if _coverage(it, bbox) < 0.8:
            continue
        diff = abs((_parse_dt(it["properties"]["datetime"]) - chosen_dt).days)
        if diff <= window_days:
            cands.append((diff, _cloud(it), it))
    cands.sort(key=lambda x: (x[0], x[1]))
    stack = [c[2] for c in cands[:max_n]]
    return stack or [chosen]


def select_sar_stack(items: list[dict], chosen_items: list[dict], orbit: int,
                     max_passes: int = 3, window_days: int = 6) -> list[dict]:
    """Same-orbit passes near the chosen pass date(s) for median compositing."""
    if not chosen_items:
        return []
    ref_date = _parse_dt(chosen_items[0]["properties"]["datetime"]).date()
    by_date: dict = {}
    for it in items:
        if it["properties"].get("sat:relative_orbit") != orbit:
            continue
        d = _parse_dt(it["properties"]["datetime"]).date()
        if abs((d - ref_date).days) <= window_days:
            by_date.setdefault(d, []).append(it)
    dates = sorted(by_date, key=lambda d: abs((d - ref_date).days))[:max_passes]
    out: list[dict] = []
    for d in sorted(dates):
        out.extend(by_date[d])
    return out or list(chosen_items)


def _item(collection: str, item_id: str) -> dict:
    body = json.dumps({"collections": [collection], "ids": [item_id]}).encode()
    req = urllib.request.Request(
        STAC_SEARCH, data=body,
        headers={"Content-Type": "application/json", "User-Agent": "pramaan/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["features"][0]


def _read_to_canonical(href: str, canonical: dict, bbox_ll: list[float],
                       resampling=Resampling.nearest, dtype=np.uint16) -> np.ndarray:
    """Read a COG window for bbox and align it to the canonical grid."""
    signed_url = _signed(href)
    with rasterio.open(signed_url) as src:
        # Some Sentinel-1 COGs carry no CRS metadata; their pixel
        # coordinates are in the scene UTM zone, which for a given AOI
        # is the optical grid's CRS. Fall back to it (documented
        # assumption, spike-verified on Valencia orbit 110).
        effective_crs = src.crs or canonical["crs"]
        bounds = transform_bounds("EPSG:4326", effective_crs, *bbox_ll)
        # Clip to this slice/tile's own extent (partial coverage is normal).
        clipped = (max(bounds[0], src.bounds.left), max(bounds[1], src.bounds.bottom),
                   min(bounds[2], src.bounds.right), min(bounds[3], src.bounds.top))
        if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
            return np.zeros(canonical["shape"], dtype=dtype)
        win = from_bounds(*clipped, transform=src.transform)
        win = win.intersection(Window(0, 0, src.width, src.height))
        win = win.round_offsets().round_lengths()
        arr = src.read(1, window=win)
        src_transform = window_transform(win, src.transform)
        if arr.shape == canonical["shape"] and src_transform == canonical["transform"] \
                and src.crs == canonical["crs"]:
            return arr.astype(dtype, copy=False)
        dst = np.zeros(canonical["shape"], dtype=dtype)
        reproject(source=arr, destination=dst,
                  src_transform=src_transform, src_crs=effective_crs,
                  src_nodata=src.nodata,
                  dst_transform=canonical["transform"], dst_crs=canonical["crs"],
                  dst_nodata=0, resampling=resampling)
        return dst


def _canonical_from_asset(href: str, bbox_ll: list[float]) -> tuple[dict, int]:
    """Canonical grid (shape/transform/crs) from the before-optical B04 window."""
    with rasterio.open(_signed(href)) as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *bbox_ll)
        clipped = (max(bounds[0], src.bounds.left), max(bounds[1], src.bounds.bottom),
                   min(bounds[2], src.bounds.right), min(bounds[3], src.bounds.top))
        win = from_bounds(*clipped, transform=src.transform)
        win = win.intersection(Window(0, 0, src.width, src.height))
        win = win.round_offsets().round_lengths()
        canonical = {"shape": (win.height, win.width),
                     "transform": window_transform(win, src.transform),
                     "crs": src.crs}
        return canonical, int(win.height) * int(win.width)


def fetch_job(payload: dict, job_dir: Path) -> dict:
    bbox = [float(x) for x in payload["bbox"]]
    if not (-180 <= bbox[0] < bbox[2] <= 180 and -90 <= bbox[1] < bbox[3] <= 90):
        raise ValueError(f"Invalid bbox (need minlon<maxlon, minlat<maxlat within WGS84): {bbox}")
    max_cloud = float(payload.get("max_cloud_pct", 30))
    before_dt = f"{payload['before_start']}T00:00:00Z/{payload['before_end']}T23:59:59Z"
    after_dt = f"{payload['after_start']}T00:00:00Z/{payload['after_end']}T23:59:59Z"

    b_items = _stac_search("sentinel-2-l2a", bbox, before_dt)
    a_items = _stac_search("sentinel-2-l2a", bbox, after_dt)
    if not b_items or not a_items:
        raise ValueError("Catalogue returned no Sentinel-2 scenes for one of the windows.")
    opt_b, opt_a = select_optical_pair(b_items, a_items, max_cloud, bbox,
                                       event_date=payload.get("after_start"))

    # SAR is an enrichment, not a hard dependency (audit fix 2026-12-31):
    # optical-only fetch succeeds and is labelled in the manifest.
    sar_status = "ok"
    orbit, sar_b, sar_a = None, [], []
    sar_b_items, sar_a_items = [], []
    try:
        sar_b_items = _stac_search("sentinel-1-grd", bbox, before_dt)
        sar_a_items = _stac_search("sentinel-1-grd", bbox, after_dt)
        orbit, sar_b, sar_a = select_sar_pair(sar_b_items, sar_a_items)
    except Exception as exc:  # noqa: BLE001 - degrade to optical-only, labelled
        sar_status = f"unavailable: {exc}"

    # Temporal median stacks (Fix 2): up to 3 near-date scenes/passes per
    # side, median-composited before writing (Copernicus openEO pattern).
    opt_stack_b = select_optical_stack(b_items, opt_b, max_cloud, bbox)
    opt_stack_a = select_optical_stack(a_items, opt_a, max_cloud, bbox)
    sar_stack_b = select_sar_stack(sar_b_items, sar_b, orbit) if sar_b else []
    sar_stack_a = select_sar_stack(sar_a_items, sar_a, orbit) if sar_a else []

    canonical, n_px = _canonical_from_asset(opt_b["assets"]["B04"]["href"], bbox)
    if n_px > MAX_CANONICAL_PIXELS:
        raise ValueError(
            f"AOI too large at 10 m ({canonical['shape'][1]}x{canonical['shape'][0]} px > "
            f"{MAX_CANONICAL_PIXELS}). Shrink the bbox; state-scale fetching needs async jobs.")

    job_dir.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "height": canonical["shape"][0],
               "width": canonical["shape"][1], "transform": canonical["transform"],
               "crs": canonical["crs"], "compress": "deflate"}

    def write_optical(items: list[dict], chosen: dict, dest: Path) -> None:
        # Parallel COG reads (IO-bound; executor.map preserves order).
        # Fix 6: median stacks tripled read volume — serial reads made
        # fetch wall-time the bottleneck (Houston 343s).
        from concurrent.futures import ThreadPoolExecutor

        def _read(args):
            key, href = args
            return _read_to_canonical(href, canonical, bbox, Resampling.nearest)

        tasks = [(key, it["assets"][key]["href"])
                 for key in ("B04", "B03", "B02", "B08") for it in items]
        with ThreadPoolExecutor(max_workers=4) as ex:
            fetched = list(ex.map(_read, tasks))
        bands = []
        per_band = len(items)
        for bi in range(4):
            per_scene = fetched[bi * per_band:(bi + 1) * per_band]
            bands.append(_temporal_median(per_scene).astype(np.uint16))
        # SCL codes are categorical: chosen scene's SCL is the cloud reference.
        bands.append(_read_to_canonical(chosen["assets"]["SCL"]["href"], canonical, bbox,
                                         Resampling.nearest))
        with rasterio.open(dest, "w", count=5, dtype="uint16", **profile) as out:
            for i, arr in enumerate(bands, start=1):
                out.write(arr, i)

    def _reproject_slice(href: str) -> np.ndarray:
        """Warp a whole SAR slice band onto the canonical grid.

        Sentinel-1 slices are rotated swaths in a rectangular raster;
        window-reading them in native geometry can land in nodata.
        Warping the band directly (as in scripts/fetch_sar_valencia.py,
        spike-verified) handles the rotation correctly.
        """
        dst = np.zeros(canonical["shape"], dtype=np.float32)
        with rasterio.open(_signed(href)) as src:
            reproject(source=rasterio.band(src, 1), destination=dst,
                      dst_transform=canonical["transform"], dst_crs=canonical["crs"],
                      dst_nodata=0, resampling=Resampling.average)
        return dst

    def write_sar(items: list[dict], dest: Path) -> None:
        out_bands = []
        # Group slice items by pass date, merge slices per pass, then
        # temporal-median across passes (0 = nodata outside swath).
        passes: dict[str, list[dict]] = {}
        for it in items:
            passes.setdefault(it["properties"]["datetime"][:10], []).append(it)
        # Parallel slice reprojects across passes/polarizations (Fix 6).
        from concurrent.futures import ThreadPoolExecutor

        flat = [(pol, it) for pol in ("vv", "vh") for it in items]
        with ThreadPoolExecutor(max_workers=4) as ex:
            slice_arrs = list(ex.map(lambda a: _reproject_slice(a[1]["assets"][a[0]]["href"]), flat))
        arr_by_key = {(pol, id(it)): arr for (pol, it), arr in zip(flat, slice_arrs)}
        for pol in ("vv", "vh"):
            pass_arrays = []
            for pass_items in passes.values():
                merged = None
                for it in pass_items:
                    arr = arr_by_key[(pol, id(it))]
                    if merged is None:
                        merged = arr
                    else:
                        take = arr > 0
                        merged[take] = arr[take]
                pass_arrays.append(merged)
            med = _temporal_median(pass_arrays, zero_is_nodata=True)
            out_bands.append(np.clip(np.nan_to_num(med), 0, 65535).astype(np.uint16))
        with rasterio.open(dest, "w", count=2, dtype="uint16", **profile) as out:
            for i, arr in enumerate(out_bands, start=1):
                out.write(arr, i)

    write_optical(opt_stack_b, opt_b, job_dir / "optical_before.tif")
    write_optical(opt_stack_a, opt_a, job_dir / "optical_after.tif")
    files = ["optical_before.tif", "optical_after.tif"]
    if sar_stack_b and sar_stack_a:
        write_sar(sar_stack_b, job_dir / "sar_before.tif")
        write_sar(sar_stack_a, job_dir / "sar_after.tif")
        files += ["sar_before.tif", "sar_after.tif"]

    def scene(item):
        return {"id": item["id"], "datetime": item["properties"].get("datetime"),
                "cloud_cover_pct": item["properties"].get("eo:cloud_cover")}

    manifest = {
        "bbox_lonlat": bbox,
        "windows": {"before": [payload["before_start"], payload["before_end"]],
                    "after": [payload["after_start"], payload["after_end"]]},
        "optical_before": scene(opt_b),
        "optical_after": scene(opt_a),
        "compositing": {
            "method": "temporal_median",
            "optical_before_scenes": [i["id"] for i in opt_stack_b],
            "optical_after_scenes": [i["id"] for i in opt_stack_a],
            "sar_before_passes": sorted({i["properties"]["datetime"][:10] for i in sar_stack_b}),
            "sar_after_passes": sorted({i["properties"]["datetime"][:10] for i in sar_stack_a}),
            "note": "Spectral bands median-composited across near-date scenes; "
                    "SCL cloud reference taken from the chosen tightest-bracket scene.",
        },
        "sar_status": sar_status,
        "sar_relative_orbit": orbit,
        "sar_before_items": [i["id"] for i in sar_stack_b],
        "sar_after_items": [i["id"] for i in sar_stack_a],
        "grid": {"width": canonical["shape"][1], "height": canonical["shape"][0],
                 "crs": str(canonical["crs"])},
        "files": files,
    }
    (job_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
