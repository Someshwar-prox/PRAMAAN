"""V3.2: reference-water mask + terrain relief proxy."""

import numpy as np
import rasterio
from rasterio.transform import from_bounds

import app.terrain as terrain


def write_optical(path, shape=(30, 30)):
    bands = [np.full(shape, 1000, np.uint16) for _ in range(5)]
    transform = from_bounds(0.0, 0.0, 0.01, 0.01, width=shape[1], height=shape[0])
    with rasterio.open(path, "w", driver="GTiff", height=shape[0], width=shape[1],
                       count=5, dtype="uint16", crs="EPSG:4326", transform=transform) as out:
        for i, b in enumerate(bands, 1):
            out.write(b, i)
    return path


def test_occurrence_threshold():
    occ = np.array([[0, 50, 79, 80, 100]], dtype=np.uint8)
    mask = terrain.occurrence_to_mask(occ, 80)
    assert mask.tolist() == [[False, False, False, True, True]]


def test_terrain_arrays_relief_proxy(tmp_path):
    opt = write_optical(tmp_path / "opt.tif", shape=(80, 80))
    elevation = np.full((80, 80), 5.0, dtype=np.float32)   # valley floor
    elevation[:, 40:] = 50.0                                # plateau east
    arr = terrain.terrain_arrays(opt, [0, 0, 0.01, 0.01], elevation=elevation)
    # plateau interior: local min in 51px window is valley (5) -> relief 45
    assert arr["relief_m"][40, 60] == 45.0
    assert bool(arr["relief_high"][40, 60]) is True
    # valley floor: elevation equals local min -> relief 0
    assert arr["relief_m"][40, 10] == 0.0


def test_reference_water_cache_hit_no_network(monkeypatch, tmp_path):
    opt = write_optical(tmp_path / "opt.tif")
    monkeypatch.setattr(terrain, "DEM_CACHE", tmp_path / "cache")
    bbox = [0.0, 0.0, 0.01, 0.01]
    with rasterio.open(opt) as src:
        key = terrain._cache_key([round(v, 6) for v in bbox] + [80],
                                 src.transform, src.crs, (src.height, src.width))
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    expected = np.zeros((30, 30), dtype=bool)
    expected[10:15, 10:15] = True
    np.save(tmp_path / "cache" / f"refwater-{key}.npy", expected)

    def boom(*a, **k):
        raise AssertionError("network must not be called on cache hit")

    monkeypatch.setattr(terrain, "_stac_search", boom)
    got = terrain.fetch_reference_water_mask(bbox, opt)
    assert got.equals(expected) if hasattr(got, "equals") else bool((got == expected).all())


def test_reference_water_no_items_raises(monkeypatch, tmp_path):
    opt = write_optical(tmp_path / "opt.tif")
    monkeypatch.setattr(terrain, "DEM_CACHE", tmp_path / "cache2")
    monkeypatch.setattr(terrain, "_stac_search", lambda *a, **k: [])
    try:
        terrain.fetch_reference_water_mask([0, 0, 0.01, 0.01], opt)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "No JRC" in str(e)
