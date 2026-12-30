"""Deterministic UI actions for grounded answers (Task 2).

Built in Python from the facts packet / intent -- never by the LLM.
The frontend executes these verbatim: show layers, dim others, fit the
map to the measured footprint, and render clickable proof chips.
"""

from __future__ import annotations


def empty_ui_actions(bbox: list[float] | None = None) -> dict:
    return {
        "show_layers": [],
        "dim_other_layers": [],
        "fit_bbox": bbox,
        "evidence_chips": [],
    }


def build_ui_actions(facts: dict) -> dict:
    """Derive display actions strictly from measured facts."""
    if not facts:
        return empty_ui_actions()
    bbox = facts.get("footprint_lonlat")
    chips: list[dict] = []
    show: list[str] = []

    optical = facts.get("optical")
    if optical:
        show += ["after", "evidence"]
        gain = optical.get("primary_gain_km2")
        if gain is not None:
            chips.append({
                "label": f"Optical new water {gain} km² (NDWI ≥ {optical.get('primary_threshold_ndwi')})",
                "layer": "evidence",
                "bbox": bbox,
            })
        delta = optical.get("ndvi_clear_delta")
        if delta is not None:
            chips.append({
                "label": f"NDVI change {delta:+}",
                "layer": "after",
                "bbox": bbox,
            })

    sar = facts.get("sar") or {}
    if sar.get("available"):
        if "evidence" not in show:
            show.append("evidence")
        areas = sar.get("areas_km2") or {}
        cand = areas.get("sar_candidate_under_cloud")
        if cand is not None:
            chips.append({
                "label": f"SAR candidate under cloud {cand} km² (candidate only)",
                "layer": "evidence",
                "bbox": bbox,
            })
        agree = areas.get("both_agree_gain")
        if agree is not None:
            chips.append({
                "label": f"Optical+SAR agree {agree} km²",
                "layer": "evidence",
                "bbox": bbox,
            })

    if not show and bbox:
        show = ["after"]

    dim = [layer for layer in ("before", "after", "evidence") if layer not in show]
    return {
        "show_layers": show,
        "dim_other_layers": dim,
        "fit_bbox": bbox,
        "evidence_chips": chips,
    }
