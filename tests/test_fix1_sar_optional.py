"""Fix 1: SAR-optional fetch (optical-only graceful degradation)."""

import time

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

import app.autofetch as autofetch
from app import jobs


def _item(iid, dt, bbox):
    return {"id": iid, "bbox": bbox,
            "properties": {"datetime": dt, "eo:cloud_cover": 10.0},
            "assets": {k: {"href": f"https://example.test/{k}.tif"}
                       for k in ("B04", "B03", "B02", "B08", "SCL", "vv", "vh")}}


def test_fetch_job_optical_only_when_no_sar(monkeypatch, tmp_path):
    bbox = [94.895, 27.40, 95.005, 27.50]
    before = _item("S2A_X_T46RGR_1", "2024-05-22T04:00:00Z", bbox)
    after = _item("S2B_X_T46RGR_2", "2024-07-26T04:00:00Z", bbox)

    def fake_search(collection, bb, dt, limit=200):
        if collection == "sentinel-1-grd":
            return []  # no SAR pair in windows
        return [before] if "2024-05" in dt else [after]

    monkeypatch.setattr(autofetch, "_stac_search", fake_search)
    monkeypatch.setattr(autofetch, "_canonical_from_asset",
                        lambda href, bb: ({"shape": (4, 4),
                                           "transform": Affine(10, 0, 0, 0, -10, 0),
                                           "crs": CRS.from_epsg(32633)}, 16))
    monkeypatch.setattr(autofetch, "_read_to_canonical",
                        lambda href, canonical, bb, resampling=None: np.zeros((4, 4), dtype=np.uint16))

    manifest = autofetch.fetch_job(
        {"bbox": bbox, "before_start": "2024-05-15", "before_end": "2024-05-31",
         "after_start": "2024-07-20", "after_end": "2024-07-31"},
        tmp_path / "job1")
    assert manifest["sar_status"].startswith("unavailable")
    assert manifest["sar_relative_orbit"] is None
    assert manifest["files"] == ["optical_before.tif", "optical_after.tif"]
    assert (tmp_path / "job1" / "optical_before.tif").exists()
    assert not (tmp_path / "job1" / "sar_before.tif").exists()


def test_jobs_pipeline_optical_only(monkeypatch, tmp_path):
    monkeypatch.setattr(jobs, "FETCH_ROOT", tmp_path)
    seen = {}

    def fake_fetch(payload, job_dir):
        job_dir.mkdir(parents=True, exist_ok=True)
        for name in ("optical_before.tif", "optical_after.tif"):
            (job_dir / name).write_bytes(b"fake")
        return {"sar_status": "unavailable: no pair"}

    monkeypatch.setattr(jobs, "autofetch_job", fake_fetch)
    monkeypatch.setattr(jobs, "analyse_pair",
                        lambda *a, **k: {"pair_checks": [{"name": "x", "status": "pass", "detail": "ok"}]})

    def fake_build(q, b, a, sarb, sara):
        seen["build_sar"] = (sarb, sara)
        return {"intent": "flood_water", "optical": {"primary_gain_km2": 1.0},
                "sar": {"available": False}}, []

    monkeypatch.setattr(jobs, "build_facts", fake_build)

    def fake_ask(q, facts, trace, b, a, sarb, sara):
        seen["ask_sar"] = (sarb, sara)
        return {"answer": "ok", "verifier": {"passed": True, "checked": 0},
                "answer_source": "model", "provider": "t", "model": "m"}

    monkeypatch.setattr(jobs, "engine_ask", fake_ask)
    job_id = jobs.submit_job({"bbox": [0, 0, 0.1, 0.1], "before_start": "2024-01-01",
                              "before_end": "2024-01-02", "after_start": "2024-01-03",
                              "after_end": "2024-01-04"})
    deadline = time.time() + 15
    while time.time() < deadline:
        st = jobs.get_job(job_id)
        if st and st.status in ("done", "error", "cancelled"):
            break
        time.sleep(0.05)
    state = jobs.get_job(job_id)
    assert state.status == "done", state.error
    assert seen["build_sar"] == (None, None)
    assert seen["ask_sar"] == (None, None)
    align = [p for ev, p in state.events if ev == "stage" and p["node"] == "align_sar" and p["status"] == "done"]
    assert "optical-only" in align[0]["detail"]


def test_fetch_fusion_guard_optical_only(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import app.main as main

    monkeypatch.setattr(main, "FETCH_ROOT", tmp_path)
    job_id = "d" * 32
    job_dir = tmp_path / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "optical_before.tif").write_bytes(b"fake")
    client = TestClient(main.app)
    r = client.get(f"/api/fetch/{job_id}/fusion")
    assert r.status_code == 400
    assert "optical-only" in r.json()["detail"]
