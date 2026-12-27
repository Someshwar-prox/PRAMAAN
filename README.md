# Pramaan

Ask a plain-English question about satellite images and see the answer
with its evidence on the map — proof, not just a reply. Pramaan
(pramaan = proof) is for people who must decide quickly, without
needing GIS expertise.

## What works now

Upload a "before" and an "after" satellite image (GeoTIFF). Pramaan
shows both previews and checks whether the pair is compatible — same
area, same map reference, same resolution — reporting honest pass,
warning, or fail results with the measured values.

It also measures new water between the two dates (NDWI), on pixels
clear of cloud on both dates, with the cloudy fraction and a
threshold-sensitivity table shown openly. Or use the bundled real
Valencia flood pair with one click for either step.

Radar (Sentinel-1) then covers the cloudy parts as a labelled
candidate layer — areas are split by evidence source and disagreements
shown, never merged into one silent number.

Next brick: plain-English answers grounded in that evidence.

![Brick 3 fused evidence map on the bundled Valencia pair: optical gain
on clear sky, SAR candidate under cloud, disagreements shown, areas
split by evidence source](assets/brick3-fusion.png)

*Brick 3 on the bundled pair: optical new-water gain 3.597 km² on
clear pixels; SAR candidate under cloud 14.537 km² — a candidate, not
measured extent (agreement with optical on clear pixels: precision
0.45, F1 0.483, printed in the picture).*

Sample data: Contains modified Copernicus Sentinel data 2024
(see `data/README.md`).

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
```

Then open http://localhost:8000
