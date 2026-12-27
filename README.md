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

Next bricks add radar (SAR) coverage of the cloudy parts and
plain-English answers grounded in that evidence.

![Brick 2 on the bundled Valencia pair: water-gain overlay (cyan = new
water, grey = cloud-excluded) and measured areas on clear pixels only](assets/brick2-water-gain.png)

*Brick 2 result on the bundled pair: clear on both dates 25.6% of the
area; new water measured on clear pixels = 3.597 km² at NDWI ≥ 0.2
(threshold-sensitivity table in the picture). Cloudy parts are
excluded, not guessed over — radar comes in a later brick.*

Sample data: Contains modified Copernicus Sentinel data 2024
(see `data/README.md`).

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
```

Then open http://localhost:8000
