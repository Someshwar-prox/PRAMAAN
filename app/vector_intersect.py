"""OSM vector intersection: measured flood mask vs roads/places (Task 4).

Deterministic, no shapely: features are tested by sampling points into
the measured mask on the optical grid. Overpass failures degrade to
`vector_status: "unavailable"` -- never fail a job. Results cached per
AOI on disk. Disable with PRAMAAN_VECTOR=off.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform as warp_transform

BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_CACHE = BASE_DIR / "cache" / "vector"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
TIMEOUT_S = 25


def vector_enabled() -> bool:
    return os.environ.get("PRAMAAN_VECTOR", "on").strip().lower() not in ("off", "0", "false")


def mask_to_geojson(mask: np.ndarray, transform, crs) -> dict:
    """Polygonize a boolean mask to simplified WGS84 GeoJSON (requires >=3px polys handled by shapes)."""
    feats = []
    for geom, _val in shapes(mask.astype(np.uint8), mask=mask, transform=transform):
        coords = _round_coords(geom["coordinates"])
        feats.append({"type": "Feature", "geometry": {"type": geom["type"], "coordinates": coords},
                      "properties": {}})
    return {"type": "FeatureCollection", "features": feats}


def _round_coords(coords, nd=6):
    if isinstance(coords, (list, tuple)):
        if coords and isinstance(coords[0], (int, float)):
            return [round(float(coords[0]), nd), round(float(coords[1]), nd)]
        return [_round_coords(c, nd) for c in coords]
    return coords


def _seg_km(a, b) -> float:
    lat = math.radians((a[1] + b[1]) / 2)
    dx = (b[0] - a[0]) * 111.32 * math.cos(lat)
    dy = (b[1] - a[1]) * 111.32
    return math.hypot(dx, dy)


def overpass_query(bbox: list[float], timeout: int = TIMEOUT_S) -> dict:
    """Query Overpass for roads / places / hospitals / schools in bbox. Cached per AOI."""
    VECTOR_CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(json.dumps([round(v, 6) for v in bbox]).encode()).hexdigest()[:16]
    cache_file = VECTOR_CACHE / f"{key}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text())
        except Exception:  # noqa: BLE001 - corrupt/partial cache = miss, re-query
            pass

    south, west, north, east = bbox[1], bbox[0], bbox[3], bbox[2]
    q = f"""[out:json][timeout:{timeout}];
(
  way["highway"]({south},{west},{north},{east});
  node["place"]({south},{west},{north},{east});
  node["amenity"~"hospital|school"]({south},{west},{north},{east});
  way["amenity"~"hospital|school"]({south},{west},{north},{east});
);
out geom;"""
    data = urllib.parse.urlencode({"data": q}).encode()
    req = urllib.request.Request(OVERPASS_URL, data=data,
                                 headers={"User-Agent": "Pramaan/0.1 (satellite evidence demo)"})
    with urllib.request.urlopen(req, timeout=timeout + 10) as r:
        payload = json.loads(r.read().decode())
    # Atomic write: concurrent readers never see a partial JSON cache.
    tmp = cache_file.with_name(f"{cache_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, cache_file)
    return payload


def intersect_features(mask: np.ndarray, transform, crs, payload: dict) -> dict:
    """Sample OSM features into the flood mask (optical grid). Deterministic counts."""
    elements = payload.get("elements", [])
    nodes = {e["id"]: e for e in elements if e.get("type") == "node" and "lat" in e}

    def hits(lonlat_points: list[tuple[float, float]]) -> bool:
        if not lonlat_points:
            return False
        xs, ys = warp_transform("EPSG:4326", crs,
                                [p[0] for p in lonlat_points], [p[1] for p in lonlat_points])
        for x, y in zip(xs, ys):
            r, c = rasterio.transform.rowcol(transform, x, y)
            if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1] and mask[r, c]:
                return True
        return False

    roads_km = 0.0
    road_features, roads_affected = [], []
    places, hospitals, schools = [], [], []
    place_geo, road_geo = [], []

    for e in elements:
        tags = e.get("tags", {}) or {}
        name = tags.get("name", "")
        if e.get("type") == "way" and "highway" in tags:
            geom_nodes = e.get("geometry") or []
            pts = [(n["lon"], n["lat"]) for n in geom_nodes]
            hit_km = 0.0
            segs_on = []
            for a, b in zip(pts, pts[1:]):
                # sample segment at ~20 m steps
                seg_len = _seg_km(a, b)
                steps = max(2, int(seg_len / 0.02) + 1)
                samples = [(a[0] + (b[0] - a[0]) * t / steps, a[1] + (b[1] - a[1]) * t / steps)
                           for t in range(steps + 1)]
                if hits(samples):
                    hit_km += seg_len
                    segs_on.append([list(a), list(b)])
            if hit_km > 0:
                roads_km += hit_km
                label = name or tags.get("ref", "") or tags.get("highway", "road")
                roads_affected.append({"name": label, "km": round(hit_km, 2)})
                for seg in segs_on:
                    road_geo.append({"type": "Feature",
                                     "geometry": {"type": "LineString", "coordinates": seg},
                                     "properties": {"name": label, "km": round(hit_km, 2)}})
        elif e.get("type") == "node" and "place" in tags:
            if hits([(e["lon"], e["lat"])]):
                item = {"name": name, "place": tags.get("place", ""),
                        "lon": e["lon"], "lat": e["lat"]}
                places.append(item)
                place_geo.append({"type": "Feature",
                                  "geometry": {"type": "Point", "coordinates": [e["lon"], e["lat"]]},
                                  "properties": {**item, "kind": "place"}})
        elif e.get("type") in ("node", "way") and tags.get("amenity") in ("hospital", "school"):
            if e.get("type") == "node":
                pt = (e["lon"], e["lat"])
            else:
                gn = e.get("geometry") or []
                if not gn:
                    continue
                pt = (sum(n["lon"] for n in gn) / len(gn), sum(n["lat"] for n in gn) / len(gn))
            if hits([pt]):
                item = {"name": name, "lon": pt[0], "lat": pt[1]}
                (hospitals if tags["amenity"] == "hospital" else schools).append(item)
                place_geo.append({"type": "Feature",
                                  "geometry": {"type": "Point", "coordinates": list(pt)},
                                  "properties": {**item, "kind": tags["amenity"]}})

    roads_affected.sort(key=lambda r: -r["km"])
    return {
        "status": "ok",
        "source": "OpenStreetMap via Overpass API",
        "queried_at_unix": int(time.time()),
        "affected_roads": {"count": len(roads_affected), "road_km": round(roads_km, 2),
                           "roads": roads_affected[:50]},
        "affected_places": {"count": len(places), "places": places[:50]},
        "critical_sites": {"hospitals": hospitals[:20], "schools": schools[:20],
                           "hospital_count": len(hospitals), "school_count": len(schools)},
        "roads_geojson": {"type": "FeatureCollection", "features": road_geo[:500]},
        "places_geojson": {"type": "FeatureCollection", "features": place_geo[:200]},
        "method": "OSM features sampled into the measured flood mask "
                  "(optical gain + SAR candidate under cloud) on the optical grid.",
    }


def vector_intersection(mask: np.ndarray, transform, crs, bbox_lonlat: list[float]) -> dict:
    """Full pipeline with graceful fallback. Never raises."""
    if not vector_enabled():
        return {"status": "unavailable", "reason": "disabled via PRAMAAN_VECTOR=off"}
    try:
        payload = overpass_query(bbox_lonlat)
        return intersect_features(mask, transform, crs, payload)
    except Exception as exc:  # network, timeout, rate-limit: degrade honestly
        return {"status": "unavailable",
                "reason": f"OpenStreetMap/Overpass unavailable ({type(exc).__name__}: {exc}); "
                          "village/road impacts are not measured in this run."}
