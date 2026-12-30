"""Task 3: intake structurer -- mismatched CRS SAR, missing SCL, PNG/JPG rejection."""

import io

import numpy as np
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from app.intake import (
    build_dataset_manifest,
    inspect_file,
    normalize_optical_pair,
    normalize_sar_pair,
)


def write_tif(path, bands, crs, bounds=(0.0, 0.0, 0.1, 0.1), dtype="uint16"):
    h = bands[0].shape[0]
    w = bands[0].shape[1]
    transform = from_bounds(*bounds, width=w, height=h)
    profile = {"driver": "GTiff", "height": h, "width": w, "count": len(bands),
               "dtype": dtype, "crs": crs, "transform": transform}
    with rasterio.open(path, "w", **profile) as out:
        for i, b in enumerate(bands, start=1):
            out.write(b, i)
    return path


def rand(shape, lo=100, hi=2000):
    return np.random.default_rng(7).integers(lo, hi, shape).astype(np.uint16)


def test_missing_scl_optical_downgraded_and_disclosed(tmp_path):
    shape = (20, 20)
    before = write_tif(tmp_path / "b.tif", [rand(shape) for _ in range(4)], "EPSG:4326")
    after = write_tif(tmp_path / "a.tif", [rand(shape) for _ in range(4)], "EPSG:4326")

    entry = inspect_file(before, "before.tif")
    assert entry["band_roles"] == ["R", "G", "B", "NIR"]
    manifest = build_dataset_manifest({"optical_before": entry})
    assert manifest["capabilities"]["cloud_masked_by_scl"] is False
    assert any("missing-SCL" in d for d in manifest["downgrades"])

    out = normalize_optical_pair(before, after, tmp_path / "norm")
    assert out["missing_scl"] is True
    with rasterio.open(out["before"]) as src:
        assert src.count == 5
        scl = src.read(5)
        assert set(np.unique(scl)) == {4}  # synthetic all-clear SCL


def test_mismatched_crs_sar_auto_aligned(tmp_path):
    shape = (24, 24)
    optical = write_tif(tmp_path / "opt.tif",
                        [rand(shape) for _ in range(5)], "EPSG:4326")
    # SAR in a different CRS (UTM 33N) covering roughly the same area
    sar_bands = [rand(shape).astype(np.float32) for _ in range(2)]
    sar_before = write_tif(tmp_path / "sarb.tif", sar_bands, "EPSG:32633",
                           bounds=(500000.0, 0.0, 511000.0, 11000.0), dtype="float32")
    sar_after = write_tif(tmp_path / "sara.tif", sar_bands, "EPSG:32633",
                          bounds=(500000.0, 0.0, 511000.0, 11000.0), dtype="float32")

    out = normalize_sar_pair(sar_before, sar_after, optical, tmp_path / "norm")
    assert out["reprojected"] is True
    with rasterio.open(out["before"]) as s, rasterio.open(optical) as o:
        assert s.count == 2
        assert (s.width, s.height) == (o.width, o.height)
        assert s.crs == o.crs


def test_mismatched_crs_optical_pair_aligned(tmp_path):
    shape = (20, 20)
    before = write_tif(tmp_path / "b.tif", [rand(shape) for _ in range(5)], "EPSG:4326")
    after = write_tif(tmp_path / "a.tif", [rand(shape) for _ in range(5)], "EPSG:3857",
                      bounds=(0.0, 0.0, 11132.0, 11000.0))
    out = normalize_optical_pair(before, after, tmp_path / "norm")
    assert out["reprojected"] is True
    with rasterio.open(out["before"]) as b, rasterio.open(out["after"]) as a:
        assert b.crs == a.crs
        assert (b.width, b.height) == (a.width, a.height)
        assert b.count == 5


def test_prepared_aligned_passes_through(tmp_path):
    shape = (16, 16)
    p1 = write_tif(tmp_path / "b.tif", [rand(shape) for _ in range(5)], "EPSG:4326")
    p2 = write_tif(tmp_path / "a.tif", [rand(shape) for _ in range(5)], "EPSG:4326")
    out = normalize_optical_pair(p1, p2, tmp_path / "norm")
    assert out["before"] == p1 and out["after"] == p2
    assert out["missing_scl"] is False


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (120, 40, 40)).save(buf, format="PNG")
    return buf.getvalue()


def test_png_quarantined_in_intake_endpoint(tmp_path):
    from fastapi.testclient import TestClient

    import app.main as main

    client = TestClient(main.app)
    r = client.post("/api/intake", files={
        "sar_before": ("screenshot.png", _png_bytes(), "image/png"),
        "optical_before": ("ok.tif", open(tmp_path / "ok.tif", "wb") and _tif_bytes(tmp_path), "image/tiff"),
    })
    assert r.status_code == 200, r.text
    body = r.json()
    rejected = body["manifest"]["rejected"]
    assert len(rejected) == 1
    assert rejected[0]["code"] == "not_georeferenced_raster"
    assert "georeferencing" in rejected[0]["explanation"]


def _tif_bytes(tmp_path):
    shape = (10, 10)
    p = write_tif(tmp_path / "ok_src.tif", [rand(shape) for _ in range(5)], "EPSG:4326")
    return p.read_bytes()


def test_png_rejected_structured_in_ask(tmp_path):
    from fastapi.testclient import TestClient

    import app.main as main

    client = TestClient(main.app)
    r = client.post("/api/ask", files={
        "s2_before": ("photo.png", _png_bytes(), "image/png"),
        "s2_after": ("photo2.png", _png_bytes(), "image/png"),
    })
    assert r.status_code == 400, r.text
    detail = r.json()["detail"]
    assert detail["code"] == "not_georeferenced_raster"
    assert "GeoTIFF" in detail["explanation"]
