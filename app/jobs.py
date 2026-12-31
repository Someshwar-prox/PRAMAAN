"""Async job runner with SSE streaming for long-running pipeline jobs.

Design:
- ThreadPoolExecutor(max_workers=2) to bound RAM (large rasters in memory).
- Per-job event history (thread-safe list + lock). Worker threads append
  stage events; SSE consumers replay history then poll for new events.
  This avoids binding queue objects to a specific asyncio event loop.
- Job registry dict: job_id -> JobState.
- 6 canonical pipeline nodes: fetch, align_sar, checks, measure, verify, answer.
- Worker runs the pipeline with an `emit(node, status, detail, metrics)` callback.
- Cancellation sets a flag checked between stages; best-effort (no thread kill).
- Hard AOI cap (<= 160 km2) enforced at the job boundary, before any fetch.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from app.autofetch import fetch_job as autofetch_job
from app.engine import ask as engine_ask, build_facts
from app.geo_checks import analyse_pair
from app.plan import area_km2

BASE_DIR = Path(__file__).resolve().parent.parent
FETCH_ROOT = BASE_DIR / "cache" / "fetches"

MAX_WORKERS = 2
MAX_AOI_AREA_KM2 = 160.0
CANONICAL_NODES = ("fetch", "align_sar", "checks", "measure", "verify", "answer")


@dataclass
class JobState:
    job_id: str
    status: str = "pending"  # pending | running | done | error | cancelled
    result: Optional[dict] = None
    error: Optional[str] = None
    events: list[tuple[str, dict]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    future: Optional[Any] = None
    cancelled: bool = False
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None

    def push_event(self, event: str, payload: dict) -> None:
        with self.lock:
            self.events.append((event, payload))

    def events_since(self, index: int) -> list[tuple[str, dict]]:
        with self.lock:
            return list(self.events[index:])


_job_registry: dict[str, JobState] = {}
_executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _keepalive() -> str:
    return ": keepalive\n\n"


def make_emit_callback(job_state: JobState) -> Callable:
    def emit(node: str, status: str, detail: str, metrics: Optional[dict] = None) -> None:
        if job_state.cancelled:
            return
        payload: dict[str, Any] = {"node": node, "status": status, "detail": detail}
        if metrics is not None:
            payload["metrics"] = metrics
        job_state.push_event("stage", payload)

    return emit


def _check_cancelled(job_state: JobState) -> None:
    if job_state.cancelled:
        raise RuntimeError("Job cancelled")


def _run_pipeline(job_id: str, payload: dict, emit: Callable) -> dict:
    """Execute fetch -> align_sar -> checks -> measure -> verify -> answer."""
    job_state = _job_registry[job_id]
    bbox = [float(x) for x in payload["bbox"]]

    aoi_area = area_km2(bbox)
    if aoi_area > MAX_AOI_AREA_KM2:
        emit("fetch", "error", f"AOI area {aoi_area:.1f} km2 exceeds cap of {MAX_AOI_AREA_KM2} km2")
        raise ValueError(
            f"AOI area {aoi_area:.1f} km2 exceeds cap of {MAX_AOI_AREA_KM2} km2. Shrink the box."
        )

    job_state.started_at = time.time()
    job_dir = FETCH_ROOT / job_id

    # Node 1: fetch (includes SAR reprojection onto optical grid in autofetch)
    emit("fetch", "active", "Searching catalogue and downloading scenes…")
    t0 = time.time()
    try:
        manifest = autofetch_job(payload, job_dir)
    except Exception as exc:
        emit("fetch", "error", f"Fetch failed: {exc}")
        raise
    emit("fetch", "done", "Scenes fetched and prepared",
         {"duration_s": round(time.time() - t0, 2), "manifest": manifest})
    _check_cancelled(job_state)

    s2_before = job_dir / "optical_before.tif"
    s2_after = job_dir / "optical_after.tif"
    # Optical-only fetch (Fix 1): SAR files may legitimately be absent.
    sar_before = job_dir / "sar_before.tif" if (job_dir / "sar_before.tif").exists() else None
    sar_after = job_dir / "sar_after.tif" if (job_dir / "sar_after.tif").exists() else None
    if (sar_before is None) != (sar_after is None):
        sar_before = sar_after = None

    # Node 2: align_sar (performed inside fetch_job; reported as its own node)
    if sar_before and sar_after:
        emit("align_sar", "active", "SAR reprojected onto optical grid during fetch")
        emit("align_sar", "done", "SAR aligned to optical grid", {"duration_s": 0.0})
    else:
        emit("align_sar", "done", "SAR unavailable for this AOI/windows — optical-only run",
             {"sar_available": False})
    _check_cancelled(job_state)

    # Node 3: checks
    emit("checks", "active", "Running pair compatibility checks…")
    t0 = time.time()
    pair = analyse_pair(s2_before, s2_after, "optical_before.tif", "optical_after.tif")
    failed = [c for c in pair["pair_checks"] if c["status"] == "fail"]
    if failed:
        names = "; ".join(f"{c['name']}: {c['detail']}" for c in failed)
        emit("checks", "error", f"Incompatible inputs: {names}")
        raise ValueError(f"Incompatible inputs, refusing to measure: {names}")
    warns = [c["name"] for c in pair["pair_checks"] if c["status"] == "warn"]
    emit("checks", "done", "Pair checks passed" + (f" (warnings: {', '.join(warns)})" if warns else ""),
         {"duration_s": round(time.time() - t0, 2), "warnings": warns})
    _check_cancelled(job_state)

    # Node 4: measure (deterministic tools via build_facts)
    question = payload.get("question", "Where did the floodwater spread?")
    emit("measure", "active", "Measuring optical water (NDWI)" +
         (" and SAR candidate…" if sar_before else " (SAR unavailable)…"))
    t0 = time.time()
    facts, trace = build_facts(question, s2_before, s2_after, sar_before, sar_after)
    optical = facts.get("optical") or {}
    sar = facts.get("sar") or {}
    emit("measure", "done", "Measurement complete", {
        "duration_s": round(time.time() - t0, 2),
        "optical_gain_km2": optical.get("primary_gain_km2"),
        "sar_candidate_km2": (sar.get("areas_km2") or {}).get("sar_candidate_under_cloud"),
        "intent": facts.get("intent"),
    })
    _check_cancelled(job_state)

    # Node 5: verify (numeric verifier runs inside engine_ask; prep node here)
    emit("verify", "active", "Preparing facts packet for grounded answer…")
    emit("verify", "done", "Facts packet ready", {"duration_s": 0.0})
    _check_cancelled(job_state)

    # Node 6: answer (LLM + verifier + fallback)
    emit("answer", "active", "Generating grounded answer…")
    t0 = time.time()
    try:
        result = engine_ask(question, facts, trace, s2_before, s2_after, sar_before, sar_after)
    except RuntimeError as exc:
        emit("answer", "error", f"Answer generation failed: {exc}")
        raise
    _check_cancelled(job_state)  # cancel during the long LLM call still wins
    emit("answer", "done", "Answer ready", {
        "duration_s": round(time.time() - t0, 2),
        "verifier_passed": result.get("verifier", {}).get("passed"),
        "verifier_checked": result.get("verifier", {}).get("checked"),
        "answer_source": result.get("answer_source"),
        "provider": result.get("provider"),
        "model": result.get("model"),
    })

    job_state.completed_at = time.time()
    return result


def submit_job(payload: dict) -> str:
    """Submit a new async job. Returns job_id. Raises ValueError on bad payload/cap."""
    bbox = [float(x) for x in payload["bbox"]]
    aoi_area = area_km2(bbox)
    if aoi_area > MAX_AOI_AREA_KM2:
        raise ValueError(
            f"AOI area {aoi_area:.1f} km2 exceeds cap of {MAX_AOI_AREA_KM2} km2. Shrink the box."
        )

    # Bound registry growth (stress finding): evict stale/capped finished jobs on submit.
    cleanup_old_jobs(max_age_seconds=3600)
    finished = sorted(
        (js for js in _job_registry.values() if js.status in ("done", "error", "cancelled")),
        key=lambda js: js.created_at)
    for stale in finished[: max(0, len(finished) - 200)]:
        del _job_registry[stale.job_id]

    job_id = uuid.uuid4().hex
    job_state = JobState(job_id=job_id)
    _job_registry[job_id] = job_state

    def worker() -> None:
        job_state.status = "running"
        emit = make_emit_callback(job_state)
        try:
            result = _run_pipeline(job_id, payload, emit)
            if job_state.cancelled:
                raise RuntimeError("Job cancelled")
            job_state.result = result
            job_state.status = "done"
            job_state.push_event("complete", {"job_id": job_id, "result": result})
        except Exception as exc:  # noqa: BLE001 - job boundary must capture all
            job_state.error = str(exc)
            job_state.status = "cancelled" if job_state.cancelled else "error"
            job_state.push_event("error", {"job_id": job_id, "error": str(exc)})
        finally:
            if job_state.completed_at is None:
                job_state.completed_at = time.time()
            job_state.push_event("end", {"job_id": job_id})

    job_state.future = _executor.submit(worker)
    return job_id


def get_job(job_id: str) -> Optional[JobState]:
    return _job_registry.get(job_id)


def cancel_job(job_id: str) -> bool:
    job_state = _job_registry.get(job_id)
    if not job_state or job_state.status in ("done", "error", "cancelled"):
        return False
    job_state.cancelled = True
    return True


async def job_event_stream(job_id: str):
    """Async generator yielding SSE events: replay history, then poll live."""
    job_state = _job_registry.get(job_id)
    if not job_state:
        yield _sse_event("error", {"error": "Job not found"})
        return

    yield _sse_event("status", {"job_id": job_id, "status": job_state.status})
    index = 0
    last_keepalive = time.time()
    while True:
        new_events = job_state.events_since(index)
        if new_events:
            for event_type, payload in new_events:
                index += 1
                yield _sse_event(event_type, payload)
                if event_type == "end":
                    return
            continue
        if job_state.status in ("done", "error", "cancelled"):
            # Drain any final events then end
            remaining = job_state.events_since(index)
            for event_type, payload in remaining:
                yield _sse_event(event_type, payload)
            return
        now = time.time()
        if now - last_keepalive >= 15.0:
            yield _keepalive()
            last_keepalive = now
        await asyncio.sleep(0.1)


def cleanup_old_jobs(max_age_seconds: int = 3600) -> int:
    now = time.time()
    to_remove = [
        jid for jid, js in _job_registry.items()
        if js.status in ("done", "error", "cancelled") and (now - js.created_at) > max_age_seconds
    ]
    for jid in to_remove:
        del _job_registry[jid]
    return len(to_remove)
