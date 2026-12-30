"""Brick 5 controller: deterministic intent routing (no AI classification).

Rules are ordered and documented so behaviour is predictable and
testable. The router sees the question text plus what data is actually
present, and returns a plan: intent, tools to run, tools skipped with
reasons, and missing capabilities. Unsupported intents still run the
pair checks (so the refusal is grounded in the actual files) but no
measurement tools whose data does not exist.
"""

from __future__ import annotations

import re


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


def route_question(question: str, availability: dict) -> dict:
    q = question.lower()
    sar_present = bool(availability.get("sar_pair"))

    flood_terms = _has(r"flood|inundat|submerged|under ?water|water (spread|grow|increas)", q) \
        or _has(r"\bwater\b", q)
    crop_terms = _has(r"crop|vegetation|ndvi|greener|browner|growing|harvest|crop fail", q)
    weather_terms = _has(r"rain|rainfall|precipitation|storm surge|temperature|heatwave", q)
    quake_terms = _has(r"earthquake|quake|seismic|ground shaking|tremor", q)
    community_terms = _has(r"village|road|settlement|cut off|accessible|evacuat", q)
    change_terms = _has(r"what changed|changed|difference|before and after|damage", q)

    tools_run = ["pair_checks"]
    skipped: list[dict] = []
    missing: list[str] = []
    notes: list[str] = []

    def add_optical_with_sar():
        for t in ("ndwi_water", "ndvi_from_optical"):
            if t not in tools_run:
                tools_run.append(t)
        if sar_present:
            tools_run.append("sar_candidate")
        else:
            skipped.append({"tool": "sar_candidate",
                            "reason": "no SAR pair provided; cloudy areas remain unmeasured"})

    if community_terms:
        if availability.get("vector"):
            tools_run.append("vector_intersect")
        else:
            missing.append("vector data (village/road locations) to name cut-off settlements or roads")

    if quake_terms:
        intent = "earthquake_unsupported"
        missing.append("SAR coherence / seismic catalogue data (not derivable from these images)")
    elif weather_terms and crop_terms:
        intent = "crop_vegetation"
        add_optical_with_sar()
        missing.append("rainfall/weather data to explain causes (NDVI shows condition, not cause)")
        notes.append("Crop condition can be reported from NDVI; causes need weather data.")
    elif weather_terms:
        intent = "weather_unsupported"
        missing.append("rainfall/weather datasets joined to this footprint and period")
    elif crop_terms and not flood_terms:
        intent = "crop_vegetation"
        add_optical_with_sar()
        notes.append("NDVI reports vegetation condition change; it does not by itself explain why.")
    elif flood_terms or change_terms:
        intent = "flood_water" if flood_terms else "general_change"
        add_optical_with_sar()
        if crop_terms:
            notes.append("Crop-related wording detected; NDVI facts included, flood/water remains primary.")
    else:
        intent = "general_measurement"
        add_optical_with_sar()
        notes.append("No specific measured tool matched the wording; optical+SAR baseline facts are provided.")

    if intent == "crop_vegetation" and community_terms:
        pass  # missing vector already recorded above

    return {
        "intent": intent,
        "tools_run": tools_run,
        "tools_skipped": skipped,
        "missing_capabilities": missing,
        "notes": notes,
        "data_present": availability,
    }
