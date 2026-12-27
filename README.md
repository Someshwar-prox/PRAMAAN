# Pramaan

Ask a plain-English question about satellite images and see the answer
with its evidence on the map — proof, not just a reply. Pramaan
(pramaan = proof) is for people who must decide quickly, without
needing GIS expertise.

## What works now

Upload a "before" and an "after" satellite image (GeoTIFF). Pramaan
shows both previews and checks whether the pair is compatible — same
area, same map reference, same resolution — reporting honest pass,
warning, or fail results with the measured values. Or use the bundled
real Valencia flood pair with one click.

Next bricks add flood/change detection on the map and plain-English
answers grounded in that evidence.

Sample data: Contains modified Copernicus Sentinel data 2024
(see `data/README.md`).

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
```

Then open http://localhost:8000
