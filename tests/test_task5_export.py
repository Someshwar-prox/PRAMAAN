"""Task 5: audit export formats + endpoint behaviour."""

import io
import json
import time
import zipfile

import pytest


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("PRAMAAN_DEM", "off")
    monkeypatch.setenv("PRAMAAN_VECTOR", "off")
    from fastapi.testclient import TestClient

    import app.main as main

    return TestClient(main.app)


def test_sample_export_json(client):
    r = client.get("/api/sample/export", params={"format": "json"})
    assert r.status_code == 200, r.text[:500]
    body = r.json()
    assert body["source"] == "bundled-valencia-sample"
    assert body["facts"]["optical"]["primary_gain_km2"] == pytest.approx(3.597, abs=0.01)
    assert body["verifier"]["passed"] is True


def test_sample_export_geojson(client):
    r = client.get("/api/sample/export", params={"format": "geojson"})
    assert r.status_code == 200, r.text[:500]
    gj = r.json()
    assert gj["type"] == "FeatureCollection"
    kinds = [f["properties"].get("kind") for f in gj["features"]]
    assert "measured_flood_extent_candidate" in kinds
    assert "aoi_bbox" in kinds


def test_sample_export_pdf(client):
    r = client.get("/api/sample/export", params={"format": "pdf"})
    assert r.status_code == 200, r.text[:500]
    assert r.content[:4] == b"%PDF"
    assert len(r.content) > 5000


def test_sample_export_zip(client):
    r = client.get("/api/sample/export", params={"format": "zip"})
    assert r.status_code == 200, r.text[:500]
    z = zipfile.ZipFile(io.BytesIO(r.content))
    names = z.namelist()
    assert "report.pdf" in names and "extent.geojson" in names and "audit.json" in names
    assert "evidence.png" in names
    audit = json.loads(z.read("audit.json"))
    assert audit["facts"]["sar"]["areas_km2"]["sar_candidate_under_cloud"] == pytest.approx(14.537, abs=0.05)


def test_export_bad_format_and_unknown_job(client):
    assert client.get("/api/sample/export", params={"format": "docx"}).status_code == 400
    assert client.get("/api/jobs/" + "c" * 32 + "/export").status_code == 404


def test_job_export_after_mocked_pipeline(monkeypatch, tmp_path, client):
    from app import jobs
    import app.main as main

    monkeypatch.setattr(jobs, "FETCH_ROOT", tmp_path)
    monkeypatch.setattr(main, "FETCH_ROOT", tmp_path)

    def fake_fetch(payload, job_dir):
        job_dir.mkdir(parents=True, exist_ok=True)
        for name in ("optical_before.tif", "optical_after.tif", "sar_before.tif", "sar_after.tif"):
            (job_dir / name).write_bytes(b"fake")
        return {}

    monkeypatch.setattr(jobs, "autofetch_job", fake_fetch)
    monkeypatch.setattr(jobs, "analyse_pair",
                        lambda *a, **k: {"pair_checks": [{"name": "x", "status": "pass", "detail": "ok"}]})
    monkeypatch.setattr(jobs, "build_facts",
                        lambda *a, **k: ({"intent": "flood_water", "footprint_lonlat": [0, 0, 1, 1],
                                          "optical": {"primary_gain_km2": 1.0}, "sar": {"available": False}}, []))
    monkeypatch.setattr(jobs, "engine_ask",
                        lambda *a, **k: {"answer": "ok", "facts": {}, "verifier": {"passed": True, "checked": 0},
                                         "answer_source": "model", "provider": "t", "model": "m"})
    job_id = jobs.submit_job({"bbox": [0, 0, 0.1, 0.1], "before_start": "2024-01-01",
                              "before_end": "2024-01-02", "after_start": "2024-01-03",
                              "after_end": "2024-01-04"})
    deadline = time.time() + 15
    while time.time() < deadline:
        st = jobs.get_job(job_id)
        if st and st.status in ("done", "error", "cancelled"):
            break
        time.sleep(0.05)
    assert jobs.get_job(job_id).status == "done"

    r = client.get(f"/api/jobs/{job_id}/export", params={"format": "json"})
    assert r.status_code == 200, r.text[:500]
    assert r.json()["job_id"] == job_id
