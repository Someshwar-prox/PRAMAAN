# Pramaan

Ask a plain-English question about satellite images and see the answer
with its evidence on the map — proof, not just a reply. Pramaan
(pramaan = proof) is for people who must decide quickly, without
needing GIS expertise.

## What it does

- **Ask by place or upload.** Type a place name, PIN code, or
  coordinates with before/after times, or upload GeoTIFF pairs. Free
  text becomes a draft box with a catalogue preflight; messy uploads
  go through an intake structurer (manifest, band-role detection,
  SAR-to-optical-grid alignment, missing-SCL downgrade labels).
  PNG/JPG screenshots are rejected with a structured explanation —
  they have no georeferencing, so no area can be measured from them.
- **Fetch real scenes.** Sentinel-2 + Sentinel-1 are fetched from the
  Planetary Computer STAC catalogue (same-tile optical pair, ≥80% box
  coverage; same-relative-orbit SAR pair), clipped to your box and
  aligned onto one grid. Fetch runs as an async job with live SSE
  pipeline stages (Fetch → Align SAR → Checks → Measure → Verify →
  Answer), hard 160 km² AOI cap.
- **Measure deterministically.** NDWI open-water gain on pixels clear
  (per SCL) on both dates, with a threshold-sensitivity table; SAR
  candidate water under cloud as a *labelled candidate*, validated
  against optical on clear pixels (precision/recall/F1 printed);
  Copernicus DEM slope-filtered figures reported alongside raw
  metrics; OpenStreetMap intersections (roads km, affected villages,
  hospitals/schools) measured from the flood mask via Overpass —
  gracefully "unavailable" when Overpass/DEM cannot be reached,
  never invented.
- **Answer with a verifier.** A deterministic controller routes the
  question, tools compute every number into a facts packet, the model
  writes from the facts only, and a numeric verifier checks every
  number in the draft (one correction retry, then a templated
  facts-only fallback). The UI executes deterministic `ui_actions`:
  proof chips isolate/zoom the exact evidence layer, and a
  before/after swipe slider compares scenes.
- **Audit export.** One click downloads a PDF/GeoJSON/JSON-trace/ZIP
  bundle: scene IDs, CRS, clear-sky %, sensitivity table, SAR
  validation, DEM summary, OSM tables, verified Q&A, imagery.

![Pramaan answering on the bundled Valencia pair: plain-English answer
from measured facts only, with the fused evidence map and the
server-computed facts beside it](assets/brick4-answer.png)

*Bundled pair: optical gain 3.597 km² on clear pixels; SAR candidate
under cloud 14.537 km² (candidate, not merged measured extent);
village/road impacts only from the measured OSM intersection.*

Sample data: Contains modified Copernicus Sentinel data 2024
(see `data/README.md`).

## Architecture

```text
Browser (plain HTML/CSS/JS, MapLibre GL 6.23.1 CDN, no build step)
  │  chat · plan cards · SSE pipeline pills · swipe slider · proof chips
  ▼
FastAPI (app/main.py)
  ├─ intake      messy uploads → manifest + normalization (app/intake.py)
  ├─ plan/chat   text → PlanDraft + STAC preflight (app/plan.py, chat.py)
  ├─ jobs        ThreadPool(2) async fetch/measure/answer + SSE (app/jobs.py)
  ├─ autofetch   Planetary Computer STAC → aligned COG clips (app/autofetch.py)
  ├─ checks      pair compatibility (app/geo_checks.py)
  ├─ masks       NDWI/NDVI on SCL-clear pixels (app/masks.py)
  ├─ sar_fusion  SAR candidate under cloud + validation (app/sar_fusion.py)
  ├─ terrain     Copernicus DEM slope overlay (app/terrain.py)
  ├─ vector      OSM Overpass intersection (app/vector_intersect.py)
  ├─ controller  deterministic intent routing (app/controller.py)
  ├─ engine      facts packet → model → verifier (app/engine.py)
  ├─ verifier    every number must trace to facts (app/verifier.py)
  ├─ vision      3-panel critic payload, PRAMAAN_VISION_MODE (app/vision.py)
  ├─ llm_client  Nebius-only if key set, else NVIDIA→OpenRouter dev
  └─ exporter    PDF/GeoJSON/JSON/ZIP audit bundles (app/exporter.py)

External (read-only): Planetary Computer STAC/COGs · Photon geocoding ·
postalpincode.in (PIN lookup) · Overpass/OSM · Copernicus DEM GLO-30
```

## Benchmark (bundled Valencia pair, deterministic — no model involved)

Reproduce: `.venv/bin/python scripts/eval_benchmark.py`

| Metric | Value |
|---|---|
| Clear-sky both dates | 25.64% |
| Optical new water @ NDWI ≥ 0.2 | 3.597 km² (sensitivity 2.697 @0.0 → 0.411 @0.3) |
| SAR candidate under cloud | 14.537 km² (candidate only) |
| SAR rule validation on clear pixels | P 0.45 · R 0.522 · F1 0.483 |
| High-slope (>15°) fraction of AOI | ~1.2% (slope-filtered optical gain unchanged at 3.597 km²) |

The benchmark also runs adversarial verifier checks (drifted numbers
and the percent-unit trap must be rejected) and writes structured
failures to `logs/failure_log.jsonl`.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
# tests (dev deps): .venv/bin/pip install -r requirements-dev.txt && .venv/bin/python -m pytest tests/ -q
```

Then open http://localhost:8000

Docker (single container, backend + static frontend):

```bash
docker build -t pramaan .
docker run --rm -p 8000:8000 --env-file .env pramaan
```

## Configuration

Keys live in `PRAMAAN/.env` (gitignored, never commit values):

- `NEBIUS_API_KEY` — when set, inference uses Nebius Token Factory
  **only** (submission mode; no routers/fallbacks).
- Dev only (no Nebius key): `NVIDIA_API_KEY` first, then
  `OPENROUTER_API_KEY` fallback on failure.
- `PRAMAAN_VISION_MODE=auto|on|off` (default `auto`): vision attempt
  with automatic facts-only retry on provider 503s.
- `PRAMAAN_DEM=off`, `PRAMAAN_VECTOR=off` disable the DEM/OSM
  enrichments (jobs then report them unavailable instead of failing).

## Honest limitations

- Areas are measured only where the sky was clear on both dates
  (unless the input has no SCL band — then results are labelled
  unmasked downgrades). Cloud-covered area is never extrapolated.
- SAR figures are *candidates* with moderate agreement to optical
  (F1 ≈ 0.48 on the bundled pair) in uncalibrated relative dB for
  this pipeline; they need recalibration per scene/sensor.
- Village/road impacts come from OpenStreetMap completeness where
  you ask; an intersection means "inside the measured flood extent",
  not proof a settlement is cut off. Overpass/DEM outages degrade
  those sections to "unavailable" rather than failing the run.
- AOI cap is 160 km² per job (RAM-safe); fetch is minutes-scale and
  runs async with SSE progress.
- Dev image input on free inference tiers is intermittently
  unavailable upstream; the engine retries facts-only and discloses
  it in the trace. The Nebius image path is exercised by the same
  code with no rewrite.
