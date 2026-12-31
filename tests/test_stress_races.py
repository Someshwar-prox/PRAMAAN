"""Pressure/race regressions (2026-12-31 stress audit):
concurrent cache writes, cancel-during-answer, multi-consumer SSE, registry eviction.
"""

import asyncio
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.transform import from_bounds

import app.terrain as terrain
import app.vector_intersect as vector
from app import jobs


def _write_tif(path, arr, dtype):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype=dtype, crs="EPSG:4326",
                       transform=from_bounds(0, 0, 0.01, 0.01, arr.shape[1], arr.shape[0])) as d:
        d.write(arr, 1)
    return path


def test_concurrent_reference_water_cache_writes(monkeypatch, tmp_path):
    opt = _write_tif(tmp_path / "opt.tif", np.full((40, 40), 1000, np.uint16), "uint16")
    gsw_arr = np.zeros((40, 40), np.uint8)
    gsw_arr[10:20, 10:20] = 90
    gsw = _write_tif(tmp_path / "gsw.tif", gsw_arr, "uint8")
    monkeypatch.setattr(terrain, "DEM_CACHE", tmp_path / "cache")
    monkeypatch.setattr(terrain, "_stac_search",
                        lambda *a, **k: [{"id": "x", "assets": {"occurrence": {"href": str(gsw)}}}])
    monkeypatch.setattr(terrain, "_signed", lambda h: h)

    def work(_i):
        return int(terrain.fetch_reference_water_mask([0, 0, 0.01, 0.01], opt).sum())

    with ThreadPoolExecutor(max_workers=8) as ex:
        sums = list(ex.map(work, range(16)))
    assert sums == [100] * 16


def test_concurrent_vector_cache_writes(monkeypatch, tmp_path):
    monkeypatch.setattr(vector, "VECTOR_CACHE", tmp_path / "vcache")

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"elements": []}).encode()

    monkeypatch.setattr(vector.urllib.request, "urlopen", lambda req, timeout=None: FakeResp())
    with ThreadPoolExecutor(max_workers=8) as ex:
        outs = list(ex.map(lambda _i: vector.overpass_query([0, 0, 1, 1]), range(16)))
    assert all(o == {"elements": []} for o in outs)
    # cache file on disk must be valid JSON after the race
    cached = list((tmp_path / "vcache").glob("*.json"))
    assert json.loads(cached[0].read_text()) == {"elements": []}


def _mock_fast_pipeline(monkeypatch, tmp_path, engine_sleep=0.0):
    monkeypatch.setattr(jobs, "FETCH_ROOT", tmp_path)

    def fake_fetch(payload, job_dir):
        job_dir.mkdir(parents=True, exist_ok=True)
        for n in ("optical_before.tif", "optical_after.tif"):
            (job_dir / n).write_bytes(b"f")
        return {}

    monkeypatch.setattr(jobs, "autofetch_job", fake_fetch)
    monkeypatch.setattr(jobs, "analyse_pair",
                        lambda *a, **k: {"pair_checks": [{"name": "x", "status": "pass", "detail": "ok"}]})
    monkeypatch.setattr(jobs, "build_facts", lambda *a, **k: ({"intent": "flood_water"}, []))

    def fake_ask(*a, **k):
        time.sleep(engine_sleep)
        return {"answer": "ok", "verifier": {"passed": True, "checked": 0},
                "answer_source": "model", "provider": "t", "model": "m"}

    monkeypatch.setattr(jobs, "engine_ask", fake_ask)


def _wait(job_id, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = jobs.get_job(job_id)
        if st and st.status in ("done", "error", "cancelled"):
            return st
        time.sleep(0.02)
    raise AssertionError("job did not finish")


PAYLOAD = {"bbox": [0, 0, 0.1, 0.1], "before_start": "2024-01-01", "before_end": "2024-01-02",
           "after_start": "2024-01-03", "after_end": "2024-01-04"}


def test_cancel_during_answer_wins(monkeypatch, tmp_path):
    _mock_fast_pipeline(monkeypatch, tmp_path, engine_sleep=0.6)
    job_id = jobs.submit_job(dict(PAYLOAD))
    time.sleep(0.15)  # pipeline is inside the slow answer call by now
    assert jobs.cancel_job(job_id) is True
    st = _wait(job_id)
    assert st.status == "cancelled"
    assert st.result is None
    assert "complete" not in [e for e, _ in st.events]


def test_concurrent_sse_consumers(monkeypatch, tmp_path):
    _mock_fast_pipeline(monkeypatch, tmp_path)
    job_id = jobs.submit_job(dict(PAYLOAD))
    assert _wait(job_id).status == "done"

    async def collect(jid):
        out = []
        async for chunk in jobs.job_event_stream(jid):
            out.append(chunk)
        return "".join(out)

    texts = asyncio.run(_gather3(job_id, collect))
    assert all("event: complete" in t for t in texts)


async def _gather3(job_id, collect):
    return await asyncio.gather(*[collect(job_id) for _ in range(3)])


def test_registry_evicts_stale_finished(monkeypatch, tmp_path):
    _mock_fast_pipeline(monkeypatch, tmp_path)
    stale = jobs.JobState(job_id="e" * 32, status="done")
    stale.created_at = time.time() - 7200
    jobs._job_registry[stale.job_id] = stale
    try:
        job_id = jobs.submit_job(dict(PAYLOAD))  # submit triggers eviction
        assert jobs.get_job("e" * 32) is None
        assert _wait(job_id).status == "done"
    finally:
        jobs._job_registry.pop("e" * 32, None)
