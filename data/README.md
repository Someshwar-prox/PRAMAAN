# Bundled sample data — Valencia flood pair (real Copernicus data)

Contains modified Copernicus Sentinel data 2024.

Two real Sentinel-2 L2A GeoTIFFs, window-clipped to a small area south of
Valencia, Spain (lon/lat bbox [-0.55, 39.35, -0.35, 39.50]). They bracket
the flood of the evening of 29 October 2024 (Copernicus EMS activation
EMSR773; EU Space Programme published a before/after visualisation of
the same 26/31 October 2024 acquisitions).

| File | Sentinel-2 item | Acquired (UTC) | Catalogue cloud cover |
|---|---|---|---|
| `valencia/before_20241026.tif` | S2A_MSIL2A_20241026T105131_R051_T30SYJ_20241026T150453 | 2024-10-26 | 20.93% (tile level) |
| `valencia/after_20241031.tif` | S2B_MSIL2A_20241031T105109_R051_T30SYJ_20241031T133016 | 2024-10-31 | 56.35% (tile level) |

- Source: Microsoft Planetary Computer STAC (`sentinel-2-l2a` collection),
  accessed 2026-12-27. Reproduce or refresh with
  `scripts/fetch_valencia_data.py`.
- Licence: Copernicus Sentinel data licence — free, full and open access
  with attribution (this notice). See
  https://cds.climate.copernicus.eu/licences/ec-sentinel
- Band order in both files: 1 = Red (B04), 2 = Green (B03),
  3 = Blue (B02), 4 = Near-infrared (B08), 5 = SCL scene classification
  (native 20 m, nearest-neighbour resampled to 10 m);
  EPSG:32630, uint16.
- Catalogue cloud percentages are whole-tile values, not measurements
  of the clipped area.

## Sentinel-1 SAR pair (Brick 3, same licence/attribution)

Contains modified Copernicus Sentinel data 2024. Relative orbit 110,
VV+VH GRD amplitude average-resampled onto the Sentinel-2 grid above
(100% of the AOI covered), uint16 DN, EPSG:32630, band1 = VV, band2 = VH.
Reproduce with `scripts/fetch_sar_valencia.py` (needs the Sentinel-2
files first for the destination grid).

| File | Sentinel-1 items | Acquired (UTC) |
|---|---|---|
| `valencia/sar_before_20241020.tif` | S1A_IW_GRDH_1SDV_20241020T060207_20241020T060232_056182_06E074 + …T060232_20241020T060257… | 2024-10-20 |
| `valencia/sar_after_20241101.tif` | S1A_IW_GRDH_1SDV_20241101T060207_20241101T060232_056357_06E766 + …T060232_20241101T060257… | 2024-11-01 |

DN amplitude is uncalibrated; Brick 3 thresholds use relative dB
derived from these files and must be recalibrated for other scenes.
