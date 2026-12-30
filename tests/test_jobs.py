"""Task 1: async job runner + SSE stream tests (pipeline mocked, no network/LLM)."""

import asyncio
import threading
import time

import pytest

from app import jobs


SMALL_PAYLOAD = {
    "bbox": [0.0, 0.0, 0.1, 0.1],  # ~123 km2 at equator, under the 160 km2 cap
    "before_start": "2024-10-20",
    "before_end": "2024-10-28",
    "after_start": "2024-10-29",
    "after_end": "2024-11-05",
    "question": "Where did the floodwater spread?",
}


def _wait_done(job_id, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = jobs.get_job(job_id)
        if state and state.status in ("done", "error", "cancelled"):
            return state
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish within {timeout}s")


@pytest.fixture
def mock_pipeline(monkeypatch, tmp_path):
    monkeypatch.setattr(jobs, "FETCH_ROOT", tmp_path)

    def fake_fetch(payload, job_dir):
        job_dir.mkdir(parents=True, exist_ok=True)
        for name in ("optical_before.tif", "optical_after.tif", "sar_before.tif", "sar_after.tif"):
            (job_dir / name).write_bytes(b"fake")
        return {"optical_before": {"id": "S2B-test", "datetime": "2024-10-26T00:00:00Z"},
                "optical_after": {"id": "S2A-test", "datetime": "2024-10-31T00:00:00Z"},
                "sar_relative_orbit": 110}

    monkeypatch.setattr(jobs, "autofetch_job", fake_fetch)
    monkeypatch.setattr(
        jobs, "analyse_pair",
        lambda *a, **k: {"pair_checks": [{"name": "overlap", "status": "pass", "detail": "ok"}]},
    )
    monkeypatch.setattr(
        jobs, "build_facts",
        lambda *a, **k: (
            {"intent": "flood_water",
             "footprint_lonlat": SMALL_PAYLOAD["bbox"],
             "optical": {"primary_gain_km2": 3.597},
             "sar": {"areas_km2": {"sar_candidate_under_cloud": 14.537}}},
            ["Checks: pass"],
        ),
    )
    monkeypatch.setattr(
        jobs, "engine_ask",
        lambda *a, **k: {"answer": "measured answer", "facts": {},
                         "verifier": {"passed": True, "checked": 3},
                         "answer_source": "model", "provider": "test", "model": "m"},
    )
    return tmp_path


def test_job_runs_all_six_nodes(mock_pipeline):
    job_id = jobs.submit_job(dict(SMALL_PAYLOAD))
    state = _wait_done(job_id)
    assert state.status == "done", state.error
    assert state.result["answer"] == "measured answer"

    stage_events = [p for ev, p in state.events if ev == "stage"]
    done_nodes = [p["node"] for p in stage_events if p["status"] == "done"]
    assert done_nodes == list(jobs.CANONICAL_NODES)
    active_nodes = [p["node"] for p in stage_events if p["status"] == "active"]
    assert active_nodes == list(jobs.CANONICAL_NODES)
    assert [ev for ev, _ in state.events][-1] == "end"


def test_sse_stream_replays_and_completes(mock_pipeline):
    job_id = jobs.submit_job(dict(SMALL_PAYLOAD))
    _wait_done(job_id)

    async def collect():
        out = []
        async for chunk in jobs.job_event_stream(job_id):
            out.append(chunk)
        return "".join(out)

    text = asyncio.run(collect())
    assert "event: status" in text
    assert "event: stage" in text
    assert "event: complete" in text
    assert '"node": "fetch"' in text
    assert '"node": "answer"' in text


def test_aoi_cap_rejected_before_any_fetch(mock_pipeline):
    big = dict(SMALL_PAYLOAD, bbox=[0.0, 0.0, 1.0, 1.0])  # ~12,300 km2
    with pytest.raises(ValueError, match="exceeds cap"):
        jobs.submit_job(big)


def test_cancellation(monkeypatch, tmp_path):
    monkeypatch.setattr(jobs, "FETCH_ROOT", tmp_path)
    release = threading.Event()

    def slow_fetch(payload, job_dir):
        release.wait(timeout=5)
        job_dir.mkdir(parents=True, exist_ok=True)
        return {}

    monkeypatch.setattr(jobs, "autofetch_job", slow_fetch)
    job_id = jobs.submit_job(dict(SMALL_PAYLOAD))
    # give worker a moment to enter fetch, then cancel
    time.sleep(0.2)
    assert jobs.cancel_job(job_id) is True
    release.set()
    state = _wait_done(job_id)
    assert state.status == "cancelled"
    assert jobs.cancel_job(job_id) is False  # already terminal


def test_api_endpoints(monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main

    monkeypatch.setattr(main, "submit_job", lambda payload: "a" * 32)
    client = TestClient(main.app)

    assert client.get("/health").json()["status"] == "ok"

    r = client.post("/api/jobs/fetch", json=SMALL_PAYLOAD)
    assert r.status_code == 200, r.text
    assert r.json() == {"job_id": "a" * 32, "status": "pending"}

    r = client.post("/api/jobs/fetch", json={"bbox": [0, 0, 0.1, 0.1]})
    assert r.status_code == 400

    assert client.get("/api/jobs/" + "b" * 32).status_code == 404
    assert client.get("/api/jobs/not-a-job").status_code == 404
    assert client.post("/api/jobs/" + "b" * 32 + "/cancel").status_code == 404
