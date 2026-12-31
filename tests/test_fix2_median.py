"""Fix 2: temporal median stacks in autofetch."""

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

import app.autofetch as autofetch


def _item(iid, dt, bbox, val=100, cloud=10.0):
    return {"id": iid, "bbox": bbox,
            "properties": {"datetime": dt, "eo:cloud_cover": cloud},
            "assets": {k: {"href": f"https://example.test/{val}.tif"}
                       for k in ("B04", "B03", "B02", "B08", "SCL", "vv", "vh")}}


def test_temporal_median_helper():
    a = np.full((2, 2), 90, np.uint16)
    b = np.full((2, 2), 100, np.uint16)
    c = np.full((2, 2), 500, np.uint16)
    assert autofetch._temporal_median([a, b, c])[0, 0] == 100
    assert autofetch._temporal_median([b]) is b
    # SAR: 0 is nodata -> excluded from median
    s1 = np.array([[10.0, 0.0]], dtype=np.float32)
    s2 = np.array([[30.0, 40.0]], dtype=np.float32)
    med = autofetch._temporal_median([s1, s2], zero_is_nodata=True)
    assert med[0, 0] == 20.0 and med[0, 1] == 40.0


def test_select_optical_stack_window_and_cap():
    bbox = [0, 0, 1, 1]
    chosen = _item("S2_X_T30SYJ_20241026", "2024-10-26T10:00:00Z", bbox)
    near = _item("S2_X_T30SYJ_20241024", "2024-10-24T10:00:00Z", bbox)
    far = _item("S2_X_T30SYJ_20241010", "2024-10-10T10:00:00Z", bbox)
    cloudy = _item("S2_X_T30SYJ_20241025", "2024-10-25T10:00:00Z", bbox, cloud=95.0)
    other_tile = _item("S2_X_T31SYJ_20241026", "2024-10-26T10:00:00Z", bbox)
    stack = autofetch.select_optical_stack(
        [chosen, near, far, cloudy, other_tile], chosen, 60.0, bbox)
    assert [s["id"] for s in stack] == [chosen["id"], near["id"]]


def test_select_sar_stack_passes():
    bbox = [0, 0, 1, 1]

    def sar(iid, dt, orb=110):
        it = _item(iid, dt, bbox)
        it["properties"]["sat:relative_orbit"] = orb
        return it

    chosen = [sar("S1_20241020", "2024-10-20T06:00:00Z")]
    near = sar("S1_20241024", "2024-10-24T06:00:00Z")
    far = sar("S1_20241120", "2024-11-20T06:00:00Z")
    wrong_orbit = sar("S1_20241021", "2024-10-21T06:00:00Z", orb=99)
    stack = autofetch.select_sar_stack(
        chosen + [near, far, wrong_orbit], chosen, 110)
    assert [s["id"] for s in stack] == ["S1_20241020", "S1_20241024"]


def test_fetch_job_median_composited_manifest(monkeypatch, tmp_path):
    bbox = [94.895, 27.40, 95.005, 27.50]
    b_chosen = _item("S2A_X_T46RGR_20240522", "2024-05-22T04:00:00Z", bbox, val=100)
    b_near = _item("S2A_X_T46RGR_20240520", "2024-05-20T04:00:00Z", bbox, val=90)
    b_far = _item("S2A_X_T46RGR_20240510", "2024-05-10T04:00:00Z", bbox, val=999)
    a_chosen = _item("S2B_X_T46RGR_20240726", "2024-07-26T04:00:00Z", bbox, val=200)

    def fake_search(collection, bb, dt, limit=200):
        if collection == "sentinel-1-grd":
            return []
        return [b_chosen, b_near, b_far] if "2024-05" in dt else [a_chosen]

    def fake_read(href, canonical, bb, resampling=None):
        val = int(href.rsplit("/", 1)[1].split(".")[0])
        return np.full((4, 4), val, dtype=np.uint16)

    monkeypatch.setattr(autofetch, "_stac_search", fake_search)
    monkeypatch.setattr(autofetch, "_canonical_from_asset",
                        lambda href, bb: ({"shape": (4, 4),
                                           "transform": Affine(10, 0, 0, 0, -10, 0),
                                           "crs": CRS.from_epsg(32633)}, 16))
    monkeypatch.setattr(autofetch, "_read_to_canonical", fake_read)

    manifest = autofetch.fetch_job(
        {"bbox": bbox, "before_start": "2024-05-15", "before_end": "2024-05-31",
         "after_start": "2024-07-20", "after_end": "2024-07-31"},
        tmp_path / "job2")
    comp = manifest["compositing"]
    assert comp["method"] == "temporal_median"
    assert set(comp["optical_before_scenes"]) == {b_chosen["id"], b_near["id"]}
    # median(100 chosen, 90 near) -> per-band median of 2 = 95
    with rasterio.open(tmp_path / "job2" / "optical_before.tif") as src:
        assert src.read(1)[0, 0] == 95
        assert src.read(5)[0, 0] == 100  # SCL from chosen scene
