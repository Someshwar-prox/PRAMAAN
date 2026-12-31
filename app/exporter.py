"""Audit-ready export bundle (Task 5): PDF + GeoJSON + JSON trace (+ ZIP).

Sources are the deterministic facts packet + job/sample rasters. The PDF
is generated with fpdf2 (pure Python). Nothing here invents numbers:
every figure comes from facts/manifests computed by the pipeline.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import rasterio

from app.masks import compute_masks, render_overlay
from app.sar_fusion import compute_fusion, render_fusion_overlay
from app.vector_intersect import mask_to_geojson


def _scene_lines(manifest: dict | None, paths: dict) -> list[str]:
    if manifest:
        lines = []
        for key in ("optical_before", "optical_after"):
            s = manifest.get(key) or {}
            lines.append(f"{key}: {s.get('id')} at {s.get('datetime')} (cloud {s.get('cloud_cover_pct')}%)")
        lines.append(f"SAR relative orbit: {manifest.get('sar_relative_orbit') or 'unavailable (optical-only fetch)'}")
        if manifest.get("sar_status"):
            lines.append(f"SAR status: {manifest.get('sar_status')}")
        for key in ("sar_before_items", "sar_after_items"):
            for item in manifest.get(key) or []:
                lines.append(f"{key}: {item}")
        return lines
    return [f"bundled sample file: {Path(p).name}" for p in paths.values() if p]


def _crs_of(path: Path | None) -> str | None:
    if not path or not Path(path).exists():
        return None
    try:
        with rasterio.open(path) as src:
            return str(src.crs) if src.crs else None
    except Exception:
        return None


def _combined_masks(paths: dict):
    """Recompute measured masks on the source rasters (deterministic)."""
    s2b, s2a = paths.get("optical_before"), paths.get("optical_after")
    sarb, sara = paths.get("sar_before"), paths.get("sar_after")
    optical = compute_masks(s2b, s2a)
    om = optical.pop("_masks")
    combined = om["gain"].copy()
    classes = None
    if sarb and sara and Path(sarb).exists() and Path(sara).exists():
        fusion = compute_fusion(s2b, s2a, sarb, sara)
        classes = fusion.pop("_classes")
        combined |= classes["sar_candidate_under_cloud"]
    with rasterio.open(s2b) as src:
        transform, crs = src.transform, src.crs
    return combined, transform, crs, optical, classes


def build_geojson(facts: dict, paths: dict) -> dict:
    combined, transform, crs, _opt, _cls = _combined_masks(paths)
    flood = mask_to_geojson(combined, transform, crs)
    for f in flood["features"]:
        f["properties"] = {"kind": "measured_flood_extent_candidate",
                           "note": "optical gain on clear pixels + SAR candidate under cloud"}
    features = list(flood["features"])
    vec = facts.get("vector") or {}
    for key in ("roads_geojson", "places_geojson"):
        gj = vec.get(key) or {}
        features.extend(gj.get("features", []))
    bbox = facts.get("footprint_lonlat")
    if bbox:
        ring = [[bbox[0], bbox[3]], [bbox[2], bbox[3]], [bbox[2], bbox[1]], [bbox[0], bbox[1]], [bbox[0], bbox[3]]]
        features.insert(0, {"type": "Feature",
                            "geometry": {"type": "Polygon", "coordinates": [ring]},
                            "properties": {"kind": "aoi_bbox"}})
    return {"type": "FeatureCollection", "features": features}


def build_json_bundle(meta: dict, facts: dict, trace: list, answer: str | None,
                      verifier: dict | None, paths: dict) -> dict:
    return {
        "product": "Pramaan audit export",
        "exported_at_unix": meta.get("exported_at"),
        "source": meta.get("source"),
        "job_id": meta.get("job_id"),
        "question": meta.get("question"),
        "manifest": meta.get("manifest"),
        "scene_lines": _scene_lines(meta.get("manifest"), paths),
        "crs": _crs_of(paths.get("optical_before")),
        "facts": facts,
        "trace": trace,
        "answer": answer,
        "verifier": verifier,
        "answer_source": meta.get("answer_source"),
    }


def _compress(data: bytes, max_side: int = 1000) -> bytes:
    """Downscale+JPEG an export image (audit fix: 1400px PNGs made 10-18MB bundles)."""
    from PIL import Image

    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((max_side, max_side))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=80)
    return out.getvalue()


def _png_images(paths: dict) -> dict[str, bytes]:
    from app.preview import render_preview_geo

    imgs = {}
    try:
        imgs["before.jpg"] = _compress(render_preview_geo(Path(paths["optical_before"])))
        imgs["after.jpg"] = _compress(render_preview_geo(Path(paths["optical_after"])))
    except Exception:
        pass
    try:
        if (paths.get("sar_before") and paths.get("sar_after")
                and Path(paths["sar_before"]).exists() and Path(paths["sar_after"]).exists()):
            raw = render_fusion_overlay(
                Path(paths["optical_before"]), Path(paths["optical_after"]),
                Path(paths["sar_before"]), Path(paths["sar_after"]))
        else:
            raw = render_overlay(Path(paths["optical_before"]),
                                 Path(paths["optical_after"]))
        imgs["evidence.jpg"] = _compress(raw)
    except Exception:
        pass
    return imgs


def build_pdf(meta: dict, facts: dict, trace: list, answer: str | None,
              verifier: dict | None, paths: dict, geojson_data: dict | None = None) -> bytes:
    from fpdf import FPDF

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("helvetica", "B", 16)
    pdf.cell(0, 10, "Pramaan - satellite evidence audit", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", "", 10)

    def section(title):
        pdf.ln(4)
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("helvetica", "", 10)

    def line(text):
        import textwrap

        s = str(text) if text is not None else "-"
        # fpdf core fonts are latin-1: map common science glyphs to ASCII.
        for a, b in (("≥", ">="), ("≤", "<="), ("²", "2"), ("—", "-"),
                     ("–", "-"), ("·", "."), ("›", ">"), ("‹", "<")):
            s = s.replace(a, b)
        s = s.encode("latin-1", "replace").decode("latin-1")
        # Wrap long unbreakable tokens (scene IDs) so fpdf never starves.
        for chunk in textwrap.wrap(s, width=92, break_long_words=True,
                                   replace_whitespace=False) or ["-"]:
            pdf.multi_cell(0, 5, chunk, new_x="LMARGIN", new_y="NEXT")

    section("Provenance")
    line(f"Source: {meta.get('source')}  Job: {meta.get('job_id') or '-'}")
    line(f"Question: {meta.get('question') or '-'}")
    line(f"Footprint (lon/lat bbox): {facts.get('footprint_lonlat')}")
    line(f"CRS: {_crs_of(paths.get('optical_before'))}")
    for s in _scene_lines(meta.get("manifest"), paths):
        line(s)

    section("Optical measurement (NDWI, SCL-clear pixels only)")
    opt = facts.get("optical") or {}
    if opt:
        line(f"Clear on both dates: {opt.get('clear_fraction_both_dates')}")
        line(f"Cloud excluded before {opt.get('cloud_excluded_before_percent')}% / "
             f"after {opt.get('cloud_excluded_after_percent')}%")
        line(f"Primary threshold NDWI >= {opt.get('primary_threshold_ndwi')}: "
             f"before {opt.get('primary_water_before_km2')} km2, "
             f"after {opt.get('primary_water_after_km2')} km2, "
             f"gain {opt.get('primary_gain_km2')} km2")
        line("Sensitivity (gain km2 by threshold):")
        for s in opt.get("sensitivity_gain_km2_by_threshold", []):
            line(f"  NDWI >= {s.get('ndwi_at_least')}: {s.get('gain_km2')} km2")
        line(f"NDVI clear mean before {opt.get('ndvi_clear_mean_before')}, "
             f"after {opt.get('ndvi_clear_mean_after')}, delta {opt.get('ndvi_clear_delta')}")
    else:
        line("No optical facts in this run.")

    section("SAR fusion (candidate layer)")
    sar = facts.get("sar") or {}
    if sar.get("available"):
        v = sar.get("validation_on_clear") or {}
        line(f"Rule: {sar.get('rule')}")
        line(f"Validation on clear pixels: precision {v.get('precision')}, "
             f"recall {v.get('recall')}, F1 {v.get('f1')}")
        for k, val in (sar.get("areas_km2") or {}).items():
            line(f"  {k}: {val} km2")
    else:
        line("SAR not available in this run.")

    section("Terrain (DEM slope sanity)")
    ter = facts.get("terrain") or {}
    if ter.get("status") == "ok":
        line(f"High-slope (>{ter.get('slope_threshold_deg')} deg) fraction of AOI: "
             f"{ter.get('high_slope_fraction_of_aoi')} ({ter.get('high_slope_km2_in_aoi')} km2)")
        for name, f in (ter.get("filtered") or {}).items():
            line(f"  {name}: raw {f.get('raw_km2')} km2, slope-filtered "
                 f"{f.get('slope_filtered_km2')} km2")
    else:
        line(f"Not measured ({ter.get('reason', 'unavailable')})")

    section("OSM vector intersection")
    vec = facts.get("vector") or {}
    if vec.get("status") == "ok":
        line(f"Affected places: {vec['affected_places']['count']}; "
             f"roads: {vec['affected_roads']['count']} ({vec['affected_roads']['road_km']} km)")
        for p in vec["affected_places"]["places"][:25]:
            line(f"  place: {p.get('name')} ({p.get('place')}) at {p.get('lat')}, {p.get('lon')}")
        for r in vec["affected_roads"]["roads"][:25]:
            line(f"  road: {r.get('name')} - {r.get('km')} km in flood extent")
        cs = vec.get("critical_sites") or {}
        line(f"Hospitals affected: {cs.get('hospital_count')}; schools: {cs.get('school_count')}")
    else:
        line(f"Not measured ({vec.get('reason') or vec.get('status') or 'not requested'})")

    section("Verified answer")
    if verifier is not None:
        line(f"Numeric verifier: passed={verifier.get('passed')} "
             f"checked={verifier.get('checked')} unverified={verifier.get('unverified')} "
             f"source={meta.get('answer_source')}")
    line(answer or "(no model answer in this export)")

    section("Trace")
    for t in trace:
        line(f"- {t}")

    # Embedded imagery (best effort; report never fails on image errors)
    imgs = _png_images(paths)
    if imgs:
        pdf.add_page()
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 8, "Imagery (before / after / evidence)", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("helvetica", "", 10)
        for name, data in imgs.items():
            try:
                pdf.cell(0, 6, name, new_x="LMARGIN", new_y="NEXT")
                pdf.image(io.BytesIO(data), w=170)
                pdf.ln(4)
            except Exception:
                line(f"({name} could not be embedded)")
    return bytes(pdf.output())


def build_zip(meta, facts, trace, answer, verifier, paths) -> bytes:
    bundle = build_json_bundle(meta, facts, trace, answer, verifier, paths)
    geo = build_geojson(facts, paths)
    pdf_bytes = build_pdf(meta, facts, trace, answer, verifier, paths, geo)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("audit.json", json.dumps(bundle, indent=2))
        z.writestr("extent.geojson", json.dumps(geo, indent=2))
        z.writestr("report.pdf", pdf_bytes)
        for name, data in _png_images(paths).items():
            z.writestr(name, data)
    return buf.getvalue()
