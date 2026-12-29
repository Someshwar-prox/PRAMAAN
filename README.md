# Pramaan

Ask a plain-English question about satellite images and see the answer
with its evidence on the map — proof, not just a reply. Pramaan
(pramaan = proof) is for people who must decide quickly, without
needing GIS expertise.

## What works now

No files handy? Pick a place and before/after dates: Pramaan fetches
Sentinel-2 + Sentinel-1 scenes from the open catalogue, clips them to
your box, and aligns SAR onto the optical grid automatically. The
input API also turns free text (place name, PIN code, coordinates,
dates) into a draft box with a catalogue preflight before fetching.

Or upload a "before" and an "after" satellite image (GeoTIFF). Pramaan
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

Finally, ask a plain-English question: a deterministic controller
picks the tools for your question and data, the engine answers only
from those measured facts, and a numeric verifier checks every
number in the draft before you see it — with the evidence map, its
limits, and an execution trace beside the answer. It says "not
measured" rather than invent village names or totals under clouds.

![Brick 4 answering on the bundled Valencia pair: plain-English answer
from measured facts only, with the fused evidence map and the
server-computed facts beside it](assets/brick4-answer.png)

*Brick 4 on the bundled pair: optical gain 3.597 km² on clear pixels;
SAR candidate under cloud 14.537 km² (candidate, not measured extent);
villages/roads are not in the facts and are not invented.*

Sample data: Contains modified Copernicus Sentinel data 2024
(see `data/README.md`).

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
```

Then open http://localhost:8000
