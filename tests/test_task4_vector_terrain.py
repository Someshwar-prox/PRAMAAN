"""Task 4: terrain slope filter + OSM vector intersection (mocked network)."""

import numpy as np
import rasterio
import pytest
from rasterio.transform import from_bounds

from app import terrain, vector_intersect
from app.controller import route_question


def write_optical(path, shape=(30, 30)):
    bands = [np.full(shape, 1000, np.uint16) for _ in range(5)]
    transform = from_bounds(0.0, 0.0, 0.01, 0.01, width=shape[1], height=shape[0])
    with rasterio.open(path, "w", driver="GTiff", height=shape[0], width=shape[1],
                       count=5, dtype="uint16", crs="EPSG:4326", transform=transform) as out:
        for i, b in enumerate(bands, 1):
            out.write(b, i)
    return path


def test_slope_degrees_flat_and_steep():
    flat = terrain.slope_degrees(np.zeros((5, 5)), 10.0, 10.0)
    assert np.allclose(flat, 0.0)
    ramp = np.tile(np.arange(5, dtype=float) * 20.0, (5, 1))  # 20 m per 10 m px
    steep = terrain.slope_degrees(ramp, 10.0, 10.0)
    assert steep[2, 2] == pytest.approx(np.degrees(np.arctan(2.0)), abs=0.1)


def test_slope_filtered_metrics_excludes_high_slope(tmp_path):
    opt = write_optical(tmp_path / "opt.tif")
    elevation = np.zeros((30, 30), dtype=np.float32)
    elevation[:, 15:] = np.arange(15) * 50.0  # steep right half (4326 -> deg res scaled)
    mask = np.ones((30, 30), dtype=bool)
    out = terrain.slope_filtered_metrics(
        opt, [0.0, 0.0, 0.01, 0.01], {"optical_gain": (mask, 0.09)}, 100.0,
        threshold_deg=15.0, elevation=elevation)
    assert out["status"] == "ok"
    f = out["filtered"]["optical_gain"]
    assert f["raw_km2"] == 0.09
    assert f["slope_filtered_km2"] < f["raw_km2"]  # steep half excluded
    assert f["excluded_high_slope_km2"] > 0


def _fake_payload():
    return {"elements": [
        {"type": "node", "id": 1, "lat": 0.005, "lon": 0.005,
         "tags": {"place": "village", "name": "Floodedpur"}},
        {"type": "node", "id": 2, "lat": 0.009, "lon": 0.009,
         "tags": {"amenity": "hospital", "name": "District Hospital"}},
        {"type": "node", "id": 3, "lat": 0.001, "lon": 0.001,
         "tags": {"place": "village", "name": "Drygram"}},
        {"type": "way", "id": 10, "tags": {"highway": "primary", "name": "River Road"},
         "geometry": [{"lat": 0.002, "lon": 0.002}, {"lat": 0.008, "lon": 0.008}]},
    ]}


def test_vector_intersection_counts(tmp_path):
    opt = write_optical(tmp_path / "opt.tif")
    with rasterio.open(opt) as src:
        transform, crs = src.transform, src.crs
    mask = np.zeros((30, 30), dtype=bool)
    mask[10:25, 10:25] = True  # central flood block covers node 2 (lat .009 -> row ~3? no: row from top)
    # rasterio row 0 is top (lat 0.01); lat 0.005 -> row 15, lon 0.005 -> col 15 (inside)
    out = vector_intersect.intersect_features(mask, transform, crs, _fake_payload())
    assert out["status"] == "ok"
    names = [p["name"] for p in out["affected_places"]["places"]]
    assert "Floodedpur" in names
    assert out["affected_roads"]["count"] >= 1
    assert out["affected_roads"]["road_km"] > 0
    assert out["roads_geojson"]["features"]


def test_vector_unavailable_fallback(monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("overpass timed out")

    monkeypatch.setattr(vector_intersect, "overpass_query", boom)
    out = vector_intersect.vector_intersection(
        np.zeros((5, 5), bool), rasterio.Affine.identity(), rasterio.crs.CRS.from_epsg(4326),
        [0, 0, 1, 1])
    assert out["status"] == "unavailable"
    assert "not measured" in out["reason"]


def test_controller_vector_availability():
    plan = route_question("which villages are cut off?",
                          {"optical_pair": True, "sar_pair": True, "vector": True})
    assert "vector_intersect" in plan["tools_run"]
    assert not any("vector data" in m for m in plan["missing_capabilities"])
    plan2 = route_question("which villages are cut off?",
                           {"optical_pair": True, "sar_pair": True})
    assert any("vector data" in m for m in plan2["missing_capabilities"])


def test_mask_geojson():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 2:5] = True
    gj = vector_intersect.mask_to_geojson(mask, rasterio.Affine(0.001, 0, 0, -0.001, 0, 0.01),
                                          rasterio.crs.CRS.from_epsg(4326))
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) >= 1
