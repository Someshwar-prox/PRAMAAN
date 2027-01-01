"""Pramaan -- Brick 1: GeoTIFF ingestion and input compatibility checks.

Run from the PRAMAAN/ directory:
    .venv/bin/uvicorn app.main:app --reload --port 8000
Then open http://localhost:8000
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path

import os

import rasterio
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from app.autofetch import fetch_job
from app.chat import chat_message
from app.engine import ask as engine_ask
from app.engine import build_facts
from app.geo_checks import analyse_pair
from app.jobs import (
    cancel_job,
    cleanup_old_jobs,
    get_job,
    job_event_stream,
    submit_job,
)
from app.llm_client import provider_config
from app.masks import compute_masks, render_overlay
from app.plan import preflight as plan_preflight
from app.plan import resolve_plan, suggest as geocode_suggest
from app.preview import preview_corners_lonlat, render_preview, render_preview_geo
from app.ui_actions import empty_ui_actions
from app.sar_fusion import compute_fusion, render_fusion_overlay

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SAMPLE_BEFORE = BASE_DIR / "data" / "valencia" / "before_20241026.tif"
SAMPLE_AFTER = BASE_DIR / "data" / "valencia" / "after_20241031.tif"
SAMPLE_SAR_BEFORE = BASE_DIR / "data" / "valencia" / "sar_before_20241020.tif"
SAMPLE_SAR_AFTER = BASE_DIR / "data" / "valencia" / "sar_after_20241101.tif"
UPLOAD_ROOT = BASE_DIR / "uploads"
FETCH_ROOT = BASE_DIR / "cache" / "fetches"


def _load_dotenv() -> None:
    """Load PRAMAAN/.env into the environment (never overriding real env)."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


_load_dotenv()

app = FastAPI(title="Pramaan", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "bricks": [1, 2, 3, 4, 5]}


@app.get("/favicon.ico")
def favicon() -> Response:
    svg = (b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
           b'<rect width="32" height="32" fill="#17191c"/>'
           b'<rect x="6" y="6" width="20" height="20" fill="none" stroke="#E69F00" stroke-width="3"/>'
           b'<rect x="13" y="13" width="6" height="6" fill="#E69F00"/></svg>')
    return Response(svg, media_type="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def _validate_raster(path: Path, filename: str) -> None:
    try:
        with rasterio.open(path) as src:
            if src.count == 0 or src.width == 0 or src.height == 0:
                raise ValueError("raster has no bands or empty dimensions")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read '{filename}' as a GeoTIFF: {exc}",
        ) from exc


async def _save_upload(upload: UploadFile, dest: Path) -> None:
    if not upload.filename or not upload.filename.lower().endswith((".tif", ".tiff")):
        from app.intake import rejection as _intake_rejection

        raise HTTPException(status_code=400, detail=_intake_rejection(upload.filename or ""))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        while chunk := await upload.read(1024 * 1024):
            out.write(chunk)
    if dest.stat().st_size == 0:
        raise HTTPException(status_code=400,
                            detail=f"'{upload.filename}' is empty.")


@app.post("/api/checks")
async def checks(before: UploadFile = File(...), after: UploadFile = File(...)) -> dict:
    token = uuid.uuid4().hex
    work = UPLOAD_ROOT / token
    before_path = work / "before.tif"
    after_path = work / "after.tif"
    await _save_upload(before, before_path)
    await _save_upload(after, after_path)
    _validate_raster(before_path, before.filename or "before")
    _validate_raster(after_path, after.filename or "after")
    result = analyse_pair(before_path, after_path,
                          before.filename or "before.tif",
                          after.filename or "after.tif")
    result["before"]["preview_corners_lonlat"] = preview_corners_lonlat(before_path)
    result["before"]["preview_url"] = f"/api/preview/{token}/before"
    result["after"]["preview_url"] = f"/api/preview/{token}/after"
    return result


@app.get("/api/preview/{token}/{which}")
def preview(token: str, which: str) -> Response:
    if which not in ("before", "after") or not re.fullmatch(r"[0-9a-f]{32}", token):
        raise HTTPException(status_code=404, detail="Preview not found.")
    path = UPLOAD_ROOT / token / f"{which}.tif"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Preview not found.")
    return Response(render_preview_geo(path), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/sample/checks")
def sample_checks() -> dict:
    if not SAMPLE_BEFORE.exists() or not SAMPLE_AFTER.exists():
        raise HTTPException(
            status_code=500,
            detail="Bundled sample data missing. Run: "
                   ".venv/bin/python scripts/fetch_valencia_data.py")
    result = analyse_pair(SAMPLE_BEFORE, SAMPLE_AFTER,
                          SAMPLE_BEFORE.name, SAMPLE_AFTER.name)
    result["before"]["preview_corners_lonlat"] = preview_corners_lonlat(SAMPLE_BEFORE)
    result["before"]["preview_url"] = "/api/sample/preview/before"
    result["after"]["preview_url"] = "/api/sample/preview/after"
    return result


@app.get("/api/sample/preview/{which}")
def sample_preview(which: str) -> Response:
    path = {"before": SAMPLE_BEFORE, "after": SAMPLE_AFTER}.get(which)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Sample preview not found.")
    return Response(render_preview_geo(path), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


def _brick2_gate(before_path: Path, after_path: Path,
                 before_name: str, after_name: str) -> None:
    pair = analyse_pair(before_path, after_path, before_name, after_name)
    failed = [c for c in pair["pair_checks"] if c["status"] == "fail"]
    if failed:
        names = "; ".join(f"{c['name']}: {c['detail']}" for c in failed)
        raise HTTPException(
            status_code=400,
            detail=f"Refused to compute on incompatible inputs. {names}")


def _mask_stats(before_path: Path, after_path: Path) -> dict:
    try:
        stats = compute_masks(before_path, after_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    stats.pop("_masks", None)
    return stats


@app.post("/api/masks")
async def masks(before: UploadFile = File(...), after: UploadFile = File(...)) -> dict:
    token = uuid.uuid4().hex
    work = UPLOAD_ROOT / token
    before_path = work / "before.tif"
    after_path = work / "after.tif"
    await _save_upload(before, before_path)
    await _save_upload(after, after_path)
    _validate_raster(before_path, before.filename or "before")
    _validate_raster(after_path, after.filename or "after")
    _brick2_gate(before_path, after_path,
                 before.filename or "before.tif", after.filename or "after.tif")
    result = _mask_stats(before_path, after_path)
    result["overlay_url"] = f"/api/masks/preview/{token}"
    return result


@app.get("/api/masks/preview/{token}")
def masks_preview(token: str) -> Response:
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise HTTPException(status_code=404, detail="Overlay not found.")
    before_path = UPLOAD_ROOT / token / "before.tif"
    after_path = UPLOAD_ROOT / token / "after.tif"
    if not before_path.exists() or not after_path.exists():
        raise HTTPException(status_code=404, detail="Overlay not found.")
    return Response(render_overlay(before_path, after_path),
                    media_type="image/png",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/sample/masks")
def sample_masks() -> dict:
    if not SAMPLE_BEFORE.exists() or not SAMPLE_AFTER.exists():
        raise HTTPException(
            status_code=500,
            detail="Bundled sample data missing. Run: "
                   ".venv/bin/python scripts/fetch_valencia_data.py")
    _brick2_gate(SAMPLE_BEFORE, SAMPLE_AFTER,
                 SAMPLE_BEFORE.name, SAMPLE_AFTER.name)
    result = _mask_stats(SAMPLE_BEFORE, SAMPLE_AFTER)
    result["overlay_url"] = "/api/sample/masks/preview"
    return result


@app.get("/api/sample/masks/preview")
def sample_masks_preview() -> Response:
    if not SAMPLE_BEFORE.exists() or not SAMPLE_AFTER.exists():
        raise HTTPException(status_code=404, detail="Sample overlay not found.")
    return Response(render_overlay(SAMPLE_BEFORE, SAMPLE_AFTER),
                    media_type="image/png",
                    headers={"Cache-Control": "no-store"})


def _fusion_stats(s2b, s2a, sarb, sara) -> dict:
    try:
        stats = compute_fusion(s2b, s2a, sarb, sara)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    stats.pop("_classes", None)
    stats.pop("_valid_sar", None)
    return stats


@app.post("/api/fusion")
async def fusion(s2_before: UploadFile = File(...), s2_after: UploadFile = File(...),
                 sar_before: UploadFile = File(...), sar_after: UploadFile = File(...)) -> dict:
    token = uuid.uuid4().hex
    work = UPLOAD_ROOT / token
    paths = {"s2_before": work / "s2_before.tif", "s2_after": work / "s2_after.tif",
             "sar_before": work / "sar_before.tif", "sar_after": work / "sar_after.tif"}
    for upload, key in [(s2_before, "s2_before"), (s2_after, "s2_after"),
                        (sar_before, "sar_before"), (sar_after, "sar_after")]:
        await _save_upload(upload, paths[key])
        _validate_raster(paths[key], upload.filename or key)
    _brick2_gate(paths["s2_before"], paths["s2_after"],
                 s2_before.filename or "s2_before.tif",
                 s2_after.filename or "s2_after.tif")
    result = _fusion_stats(paths["s2_before"], paths["s2_after"],
                           paths["sar_before"], paths["sar_after"])
    result["overlay_url"] = f"/api/fusion/preview/{token}"
    return result


@app.get("/api/fusion/preview/{token}")
def fusion_preview(token: str) -> Response:
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise HTTPException(status_code=404, detail="Overlay not found.")
    work = UPLOAD_ROOT / token
    paths = [work / f"{k}.tif" for k in ("s2_before", "s2_after", "sar_before", "sar_after")]
    if not all(p.exists() for p in paths):
        raise HTTPException(status_code=404, detail="Overlay not found.")
    return Response(render_fusion_overlay(*paths), media_type="image/png",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/sample/fusion")
def sample_fusion() -> dict:
    samples = [SAMPLE_BEFORE, SAMPLE_AFTER, SAMPLE_SAR_BEFORE, SAMPLE_SAR_AFTER]
    if not all(p.exists() for p in samples):
        raise HTTPException(
            status_code=500,
            detail="Bundled sample data missing. Run scripts/fetch_valencia_data.py "
                   "and scripts/fetch_sar_valencia.py")
    _brick2_gate(SAMPLE_BEFORE, SAMPLE_AFTER, SAMPLE_BEFORE.name, SAMPLE_AFTER.name)
    result = _fusion_stats(SAMPLE_BEFORE, SAMPLE_AFTER,
                           SAMPLE_SAR_BEFORE, SAMPLE_SAR_AFTER)
    result["overlay_url"] = "/api/sample/fusion/preview"
    return result


@app.get("/api/sample/fusion/preview")
def sample_fusion_preview() -> Response:
    samples = [SAMPLE_BEFORE, SAMPLE_AFTER, SAMPLE_SAR_BEFORE, SAMPLE_SAR_AFTER]
    if not all(p.exists() for p in samples):
        raise HTTPException(status_code=404, detail="Sample fusion overlay not found.")
    return Response(
        render_fusion_overlay(SAMPLE_BEFORE, SAMPLE_AFTER,
                              SAMPLE_SAR_BEFORE, SAMPLE_SAR_AFTER),
        media_type="image/png", headers={"Cache-Control": "no-store"})


DEFAULT_QUESTION = "Where did the floodwater spread, and which villages are cut off?"


def _run_ask(question: str, s2b: Path, s2a: Path,
             sarb: Path | None, sara: Path | None,
             intake_meta: dict | None = None) -> dict:
    _brick2_gate(s2b, s2a, s2b.name, s2a.name)  # refusal before any AI call
    config = provider_config()
    if config is None:
        raise HTTPException(
            status_code=503,
            detail="AI engine not configured: set OPENROUTER_API_KEY (dev) "
                   "or NEBIUS_API_KEY (submission) in PRAMAAN/.env.")
    try:
        facts, trace = build_facts(question, s2b, s2a, sarb, sara, intake_meta=intake_meta)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        result = engine_ask(question, facts, trace, s2b, s2a, sarb, sara)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=f"AI call failed: {exc}") from exc
    return result


@app.get("/api/sample/ask")
def sample_ask(question: str = DEFAULT_QUESTION) -> dict:
    samples = [SAMPLE_BEFORE, SAMPLE_AFTER, SAMPLE_SAR_BEFORE, SAMPLE_SAR_AFTER]
    if not all(p.exists() for p in samples):
        raise HTTPException(
            status_code=500,
            detail="Bundled sample data missing. Run scripts/fetch_valencia_data.py "
                   "and scripts/fetch_sar_valencia.py")
    result = _run_ask(question, SAMPLE_BEFORE, SAMPLE_AFTER,
                      SAMPLE_SAR_BEFORE, SAMPLE_SAR_AFTER)
    result["overlay_url"] = "/api/sample/fusion/preview"
    return result


@app.post("/api/ask")
async def ask(s2_before: UploadFile = File(...), s2_after: UploadFile = File(...),
              sar_before: UploadFile | None = File(default=None),
              sar_after: UploadFile | None = File(default=None),
              question: str = Form(DEFAULT_QUESTION)) -> dict:
    token = uuid.uuid4().hex
    work = UPLOAD_ROOT / token
    paths: dict[str, Path | None] = {
        "s2_before": work / "s2_before.tif", "s2_after": work / "s2_after.tif",
        "sar_before": work / "sar_before.tif" if sar_before else None,
        "sar_after": work / "sar_after.tif" if sar_after else None}
    for upload, key in [(s2_before, "s2_before"), (s2_after, "s2_after")]:
        await _save_upload(upload, paths[key])
        _validate_raster(paths[key], upload.filename or key)
    for upload, key in [(sar_before, "sar_before"), (sar_after, "sar_after")]:
        if upload is not None:
            await _save_upload(upload, paths[key])
            _validate_raster(paths[key], upload.filename or key)
    # Intake normalization (Task 3): align optical pair, synthetic-SCL
    # downgrade when absent, reproject SAR onto the optical grid.
    # Already-aligned prepared inputs pass through unchanged.
    from app.intake import normalize_optical_pair, normalize_sar_pair

    try:
        opt_norm = normalize_optical_pair(paths["s2_before"], paths["s2_after"],
                                          work / "normalized")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    intake_meta: dict = {
        "missing_scl": bool(opt_norm["missing_scl"]),
        "optical_reprojected": bool(opt_norm["reprojected"]),
        "sar_reprojected": False,
        "cloud_masking": "missing-scl-downgrade" if opt_norm["missing_scl"] else "scl",
        "source": "upload-intake",
    }
    if opt_norm["before"] != paths["s2_before"]:
        (work / "s2_before.tif").write_bytes(Path(opt_norm["before"]).read_bytes())
    if opt_norm["after"] != paths["s2_after"]:
        (work / "s2_after.tif").write_bytes(Path(opt_norm["after"]).read_bytes())
    paths["s2_before"], paths["s2_after"] = work / "s2_before.tif", work / "s2_after.tif"
    if paths["sar_before"] and paths["sar_after"]:
        try:
            sar_norm = normalize_sar_pair(paths["sar_before"], paths["sar_after"],
                                          paths["s2_before"], work / "normalized")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        intake_meta["sar_reprojected"] = bool(sar_norm["reprojected"])
        if sar_norm["before"] != paths["sar_before"]:
            (work / "sar_before.tif").write_bytes(Path(sar_norm["before"]).read_bytes())
        if sar_norm["after"] != paths["sar_after"]:
            (work / "sar_after.tif").write_bytes(Path(sar_norm["after"]).read_bytes())
    result = _run_ask(question, paths["s2_before"], paths["s2_after"],
                      paths["sar_before"] if paths["sar_before"] else None,
                      paths["sar_after"] if paths["sar_after"] else None,
                      intake_meta=intake_meta)
    result["intake"] = intake_meta
    if paths["sar_before"]:
        result["overlay_url"] = f"/api/fusion/preview/{token}"
    else:  # Brick 2 overlay endpoint expects before.tif/after.tif names
        (work / "before.tif").write_bytes(paths["s2_before"].read_bytes())
        (work / "after.tif").write_bytes(paths["s2_after"].read_bytes())
        result["overlay_url"] = f"/api/masks/preview/{token}"
    return result


async def _save_raw(upload: UploadFile, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        while chunk := await upload.read(1024 * 1024):
            out.write(chunk)


@app.post("/api/intake")
async def intake(optical_before: UploadFile | None = File(default=None),
                 optical_after: UploadFile | None = File(default=None),
                 sar_before: UploadFile | None = File(default=None),
                 sar_after: UploadFile | None = File(default=None)) -> dict:
    """Messy-data intake: manifest + band roles + normalization preview.

    Non-georeferenced files (PNG/JPG) are quarantined in `rejected`
    with a structured explanation instead of failing the whole request.
    """
    from app.intake import build_dataset_manifest, inspect_file
    from app.intake import normalize_optical_pair, normalize_sar_pair

    token = uuid.uuid4().hex
    work = UPLOAD_ROOT / token
    slots = {"optical_before": optical_before, "optical_after": optical_after,
             "sar_before": sar_before, "sar_after": sar_after}
    entries: dict[str, dict] = {}
    saved: dict[str, Path] = {}
    for slot, upload in slots.items():
        if upload is None:
            continue
        filename = upload.filename or slot
        dest = work / f"{slot}{Path(filename).suffix.lower() or '.bin'}"
        await _save_raw(upload, dest)
        saved[slot] = dest
        entries[slot] = inspect_file(dest, filename)

    manifest = build_dataset_manifest(entries)
    normalization: dict | None = None
    ob, oa = saved.get("optical_before"), saved.get("optical_after")
    if (ob and oa and entries.get("optical_before", {}).get("status") == "ok"
            and entries.get("optical_after", {}).get("status") == "ok"):
        try:
            opt_norm = normalize_optical_pair(ob, oa, work / "normalized")
            normalization = {
                "missing_scl": bool(opt_norm["missing_scl"]),
                "optical_reprojected": bool(opt_norm["reprojected"]),
                "sar_reprojected": False,
            }
            sb, sa = saved.get("sar_before"), saved.get("sar_after")
            if (sb and sa and entries.get("sar_before", {}).get("status") == "ok"
                    and entries.get("sar_after", {}).get("status") == "ok"):
                sar_norm = normalize_sar_pair(sb, sa, Path(opt_norm["before"]),
                                              work / "normalized")
                normalization["sar_reprojected"] = bool(sar_norm["reprojected"])
        except ValueError as exc:
            normalization = {"error": str(exc)}
    return {"token": token, "manifest": manifest, "normalization": normalization}


def _job_dir(job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404, detail="Fetch job not found.")
    job_dir = FETCH_ROOT / job_id
    if not (job_dir / "optical_before.tif").exists():
        raise HTTPException(status_code=404, detail="Fetch job not found.")
    return job_dir


@app.post("/api/fetch")
def fetch_scenes(payload: dict = Body(...)) -> dict:
    job_id = uuid.uuid4().hex
    job_dir = FETCH_ROOT / job_id
    try:
        manifest = fetch_job(payload, job_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Catalogue fetch failed: {exc}") from exc
    return {"job_id": job_id, "manifest": manifest}


@app.get("/api/fetch/{job_id}/checks")
def fetch_checks(job_id: str) -> dict:
    job_dir = _job_dir(job_id)
    result = analyse_pair(job_dir / "optical_before.tif",
                          job_dir / "optical_after.tif",
                          "optical_before.tif", "optical_after.tif")
    result["before"]["preview_corners_lonlat"] = preview_corners_lonlat(job_dir / "optical_before.tif")
    result["before"]["preview_url"] = f"/api/fetch/{job_id}/preview/before"
    result["after"]["preview_url"] = f"/api/fetch/{job_id}/preview/after"
    return result


@app.get("/api/fetch/{job_id}/preview/{which}")
def fetch_preview(job_id: str, which: str) -> Response:
    if which not in ("before", "after"):
        raise HTTPException(status_code=404, detail="Preview not found.")
    path = _job_dir(job_id) / f"optical_{which}.tif"
    return Response(render_preview_geo(path), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/fetch/{job_id}/masks")
def fetch_masks(job_id: str) -> dict:
    job_dir = _job_dir(job_id)
    try:
        stats = compute_masks(job_dir / "optical_before.tif",
                              job_dir / "optical_after.tif")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    stats.pop("_masks", None)
    stats["overlay_url"] = f"/api/fetch/{job_id}/masks/preview"
    return stats


@app.get("/api/fetch/{job_id}/masks/preview")
def fetch_masks_preview(job_id: str) -> Response:
    job_dir = _job_dir(job_id)
    return Response(
        render_overlay(job_dir / "optical_before.tif", job_dir / "optical_after.tif"),
        media_type="image/png", headers={"Cache-Control": "no-store"})


def _sar_paths(job_dir: Path):
    """(sar_before, sar_after) Paths if both exist, else (None, None) — optical-only job."""
    b, a = job_dir / "sar_before.tif", job_dir / "sar_after.tif"
    return (b, a) if b.exists() and a.exists() else (None, None)


_NO_SAR_DETAIL = "SAR not available for this fetch job (optical-only fetch: no same-orbit Sentinel-1 pair in the windows)."


@app.get("/api/fetch/{job_id}/fusion")
def fetch_fusion(job_id: str) -> dict:
    job_dir = _job_dir(job_id)
    sar_b, sar_a = _sar_paths(job_dir)
    if sar_b is None:
        raise HTTPException(status_code=400, detail=_NO_SAR_DETAIL)
    _brick2_gate(job_dir / "optical_before.tif", job_dir / "optical_after.tif",
                 "optical_before.tif", "optical_after.tif")
    result = _fusion_stats(job_dir / "optical_before.tif", job_dir / "optical_after.tif",
                           sar_b, sar_a)
    result["overlay_url"] = f"/api/fetch/{job_id}/fusion/preview"
    return result


@app.get("/api/fetch/{job_id}/fusion/preview")
def fetch_fusion_preview(job_id: str) -> Response:
    job_dir = _job_dir(job_id)
    sar_b, sar_a = _sar_paths(job_dir)
    if sar_b is None:
        raise HTTPException(status_code=400, detail=_NO_SAR_DETAIL)
    return Response(
        render_fusion_overlay(job_dir / "optical_before.tif",
                              job_dir / "optical_after.tif",
                              sar_b, sar_a),
        media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/fetch/{job_id}/ask")
def fetch_ask(job_id: str, question: str = DEFAULT_QUESTION) -> dict:
    job_dir = _job_dir(job_id)
    sar_b, sar_a = _sar_paths(job_dir)
    result = _run_ask(question, job_dir / "optical_before.tif",
                      job_dir / "optical_after.tif", sar_b, sar_a)
    result["overlay_url"] = (f"/api/fetch/{job_id}/fusion/preview" if sar_b
                             else f"/api/fetch/{job_id}/masks/preview")
    return result


# ---- Async Job Endpoints (Task 1) ----

@app.post("/api/jobs/fetch")
def jobs_fetch(payload: dict = Body(...)) -> dict:
    """Submit an async fetch+measure+answer job. Returns job_id immediately."""
    # Validate required fields
    required = ["bbox", "before_start", "before_end", "after_start", "after_end"]
    for field in required:
        if field not in payload:
            raise HTTPException(status_code=400, detail=f"Missing required field: {field}")
    try:
        job_id = submit_job(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (KeyError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid job payload: {exc}") from exc
    return {"job_id": job_id, "status": "pending"}


@app.get("/api/jobs/{job_id}")
def jobs_status(job_id: str) -> dict:
    """Poll job status/result (fallback for non-SSE clients)."""
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    job_state = get_job(job_id)
    if not job_state:
        raise HTTPException(status_code=404, detail="Job not found.")
    resp = {"job_id": job_id, "status": job_state.status}
    if job_state.result is not None:
        resp["result"] = job_state.result
    if job_state.error is not None:
        resp["error"] = job_state.error
    if job_state.started_at:
        resp["started_at"] = job_state.started_at
    if job_state.completed_at:
        resp["completed_at"] = job_state.completed_at
        if job_state.started_at:
            resp["duration_s"] = round(job_state.completed_at - job_state.started_at, 2)
    return resp


@app.get("/api/jobs/{job_id}/stream")
async def jobs_stream(job_id: str):
    """Server-Sent Events stream for live pipeline progress."""
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    job_state = get_job(job_id)
    if not job_state:
        raise HTTPException(status_code=404, detail="Job not found.")

    from fastapi.responses import StreamingResponse

    async def event_generator():
        async for event in job_event_stream(job_id):
            yield event

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )


@app.post("/api/jobs/{job_id}/cancel")
def jobs_cancel(job_id: str) -> dict:
    """Request job cancellation (best-effort)."""
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    ok = cancel_job(job_id)
    if not ok:
        job_state = get_job(job_id)
        if not job_state:
            raise HTTPException(status_code=404, detail="Job not found.")
        if job_state.status in ("done", "error", "cancelled"):
            raise HTTPException(status_code=400, detail=f"Job already {job_state.status}")
    return {"job_id": job_id, "cancelled": ok, "status": get_job(job_id).status}


# ---- Audit export (Task 5) ----

def _export_payload(source: str, job_id: str | None):
    """Resolve (meta, facts, trace, answer, verifier, paths) for export."""
    import time as _time

    from app.exporter import build_geojson, build_json_bundle, build_pdf, build_zip

    if source == "job":
        state = get_job(job_id or "")
        if not state:
            raise HTTPException(status_code=404, detail="Job not found.")
        if state.status != "done" or not state.result:
            raise HTTPException(status_code=409, detail=f"Job not finished (status: {state.status}).")
        result = state.result
        job_dir = FETCH_ROOT / job_id
        paths = {"optical_before": job_dir / "optical_before.tif",
                 "optical_after": job_dir / "optical_after.tif",
                 "sar_before": job_dir / "sar_before.tif",
                 "sar_after": job_dir / "sar_after.tif"}
        manifest = None
        mf = job_dir / "manifest.json"
        if mf.exists():
            import json as _json

            manifest = _json.loads(mf.read_text())
        meta = {"source": "async-job", "job_id": job_id,
                "question": (result.get("facts") or {}).get("question"),
                "manifest": manifest, "exported_at": int(_time.time()),
                "answer_source": result.get("answer_source")}
        return meta, result["facts"], result.get("trace", []), result.get("answer"), result.get("verifier"), paths

    # bundled sample
    from app.engine import _template_fallback, build_facts as _bf
    from app.verifier import verify_answer as _va

    facts, trace = _bf(DEFAULT_QUESTION, SAMPLE_BEFORE, SAMPLE_AFTER,
                       SAMPLE_SAR_BEFORE, SAMPLE_SAR_AFTER)
    answer = _template_fallback(facts)
    meta = {"source": "bundled-valencia-sample", "job_id": None,
            "question": DEFAULT_QUESTION, "manifest": None,
            "exported_at": int(_time.time()), "answer_source": "templated-fallback"}
    paths = {"optical_before": SAMPLE_BEFORE, "optical_after": SAMPLE_AFTER,
             "sar_before": SAMPLE_SAR_BEFORE, "sar_after": SAMPLE_SAR_AFTER}
    return meta, facts, trace, answer, _va(answer, facts), paths


def _export_response(source: str, job_id: str | None, fmt: str):
    import json as _json

    from fastapi.responses import Response as _Resp

    from app.exporter import build_geojson, build_json_bundle, build_pdf, build_zip

    fmt = (fmt or "json").lower()
    if fmt not in ("pdf", "geojson", "json", "zip"):
        raise HTTPException(status_code=400, detail="format must be pdf|geojson|json|zip")
    meta, facts, trace, answer, verifier, paths = _export_payload(source, job_id)
    stem = f"pramaan-{job_id or 'sample'}"
    headers = {"Content-Disposition": f'attachment; filename="{stem}.{fmt}"'}
    if fmt == "json":
        body = _json.dumps(build_json_bundle(meta, facts, trace, answer, verifier, paths), indent=2)
        return _Resp(body, media_type="application/json", headers=headers)
    if fmt == "geojson":
        body = _json.dumps(build_geojson(facts, paths), indent=2)
        return _Resp(body, media_type="application/geo+json", headers=headers)
    if fmt == "pdf":
        return _Resp(build_pdf(meta, facts, trace, answer, verifier, paths),
                     media_type="application/pdf", headers=headers)
    return _Resp(build_zip(meta, facts, trace, answer, verifier, paths),
                 media_type="application/zip", headers=headers)


@app.get("/api/jobs/{job_id}/export")
def jobs_export(job_id: str, format: str = "json"):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    return _export_response("job", job_id, format)


@app.get("/api/sample/export")
def sample_export(format: str = "json"):
    return _export_response("sample", None, format)


@app.post("/api/plan/resolve")
def plan_resolve(payload: dict = Body(...)) -> dict:
    text = str(payload.get("text", "")).strip()
    if not text:
        raise HTTPException(status_code=400, detail="Field 'text' is required.")
    try:
        return resolve_plan(text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Place resolution failed: {exc}") from exc


@app.get("/api/geocode/suggest")
def geocode_suggest_endpoint(q: str = "") -> dict:
    """Autocomplete proxy (Photon-only, cached; PIN-aware). Never Nominatim."""
    return {"query": q, "suggestions": geocode_suggest(q)}


@app.get("/api/sample/preview-geo/{which}")
def sample_preview_geo(which: str) -> Response:
    path = {"before": SAMPLE_BEFORE, "after": SAMPLE_AFTER}.get(which)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Sample preview not found.")
    return Response(render_preview_geo(path), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.post("/api/chat")
def chat(payload: dict = Body(...)) -> dict:
    message = str(payload.get("message", "")).strip()
    if not message:
        raise HTTPException(status_code=400, detail="Field 'message' is required.")
    try:
        result = chat_message(message, payload.get("current_plan"),
                              history=payload.get("history"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Chat failed: {exc}") from exc
    # Deterministic ui_actions (never LLM-built): plan drafts fit to their box.
    if "ui_actions" not in result:
        draft = result.get("draft") or {}
        bbox = draft.get("bbox")
        actions = empty_ui_actions(bbox)
        if result.get("mode") == "plan" and bbox:
            actions["fit_bbox"] = bbox
        result["ui_actions"] = actions
    return result


@app.post("/api/plan/preflight")
def plan_preflight_endpoint(payload: dict = Body(...)) -> dict:
    try:
        bbox = [float(x) for x in payload["bbox"]]
        before = payload.get("before_window") or [payload["before_start"], payload["before_end"]]
        after = payload.get("after_window") or [payload["after_start"], payload["after_end"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Need bbox [minlon,minlat,maxlon,maxlat] and before/after windows.") from exc
    try:
        return plan_preflight(bbox, list(before), list(after),
                              float(payload.get("max_cloud_pct", 60)))
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Catalogue preflight failed: {exc}") from exc
