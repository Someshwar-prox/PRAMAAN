"""Brick 5 engine: route -> measure (Bricks 1-3) -> answer -> verify.

The model never measures. Deterministic controller decides which
tools run for a question given the data present; Bricks 1-3 compute
every number; the model writes from the facts packet; the numeric
verifier checks every number in the draft against the packet before
anything reaches the user (one correction retry, then a templated
facts-only fallback).
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from PIL import Image

from app.controller import route_question
from app.geo_checks import analyse_pair
from app.llm_client import chat_completion, provider_configs
from app.masks import compute_masks, render_overlay
from app.sar_fusion import compute_fusion, render_fusion_overlay
from app.verifier import verify_answer

SYSTEM_PROMPT = """You are Pramaan, an assistant for a district disaster \
officer with no GIS training. Answer in plain English, briefly.

Hard rules:
- Use ONLY the numbers and facts in the FACTS JSON. Never invent \
numbers, place names, village names, or road names.
- Stay within the controller plan in the facts: if a capability is \
listed as missing, say it is not measured / not available.
- Optical water area is measured only where the sky was clear on \
both dates. Always state the clear-sky percentage when you quote \
an optical area. Exception: if facts.intake.missing_scl is true, \
say the input had no SCL cloud band, cloud masking was downgraded, \
and optical areas are unmasked estimates -- never claim clear-sky \
accuracy for that case.
- SAR figures are CANDIDATE water, not measured flood extent. \
Report them as candidates with their uncertainty, never merged \
into a single total flood number.
- NDVI shows vegetation condition change only; it does not by \
itself explain causes (rainfall, soil, irrigation).
- facts.likelihood.classes_km2 gives per-pixel evidence classes \
(confirmed_optical, likely_sar, possible_sar, permanent_water, \
terrain_excluded, cloud_no_evidence, dry_clear). Quote likely_sar \
and possible_sar as candidates with those class names, never as \
measured extent. Mention every facts.likelihood.advisories code \
in plain words (what is uncertain and why).
- Village/road/facility names may be mentioned ONLY if they appear \
in facts.vector (measured OSM intersection). If facts.vector.status \
is "unavailable" or "not_requested", say those impacts are not \
measured in this run. Terrain slope-filtered figures in \
facts.terrain are alongside the raw metrics, never instead of them.
- If the FACTS do not contain something the user asks for, say \
clearly that it is not measured in the provided facts.
- Be concise: every sentence must earn its place. Structure: \
(1) short answer in 1-2 sentences, (2) at most 5 evidence bullets \
with the key numbers only, (3) limits in at most 2 short lines. \
Plain words a non-expert can understand; no repetition of the \
same figure in multiple bullets."""


def build_facts(question: str, s2_before: Path, s2_after: Path,
                sar_before: Path | None, sar_after: Path | None,
                intake_meta: dict | None = None) -> tuple[dict, list[str]]:
    """Route, then measure. Raises ValueError (refusal) on failed pair
    checks -- callers must surface this BEFORE any AI call."""
    trace: list[str] = []
    pair = analyse_pair(s2_before, s2_after, s2_before.name, s2_after.name)
    failed = [c for c in pair["pair_checks"] if c["status"] == "fail"]
    if failed:
        names = "; ".join(f"{c['name']}: {c['detail']}" for c in failed)
        raise ValueError(f"Incompatible inputs, refusing to answer: {names}")
    warns = [c["name"] for c in pair["pair_checks"] if c["status"] == "warn"]
    trace.append("Checks: pass" + (f" (warnings: {', '.join(warns)})" if warns else ""))

    sar_present = sar_before is not None and sar_after is not None
    plan = route_question(question, {"optical_pair": True, "sar_pair": sar_present})
    trace.append(
        f"Controller: intent={plan['intent']} tools={plan['tools_run']}"
        + (f" missing={plan['missing_capabilities']}" if plan["missing_capabilities"] else ""))

    facts: dict = {
        "schema_version": 2,
        "footprint_lonlat": pair["before"]["bounds_lonlat"],
        "intent": plan["intent"],
        "tools_run": plan["tools_run"],
        "tools_skipped": plan["tools_skipped"],
        "missing_capabilities": plan["missing_capabilities"],
        "controller_notes": plan["notes"],
        "pair_compatible": True,
    }

    _opt_masks = None
    _sar_classes = None
    _pixel_area_m2 = None
    if "ndwi_water" in plan["tools_run"] or "ndvi_from_optical" in plan["tools_run"]:
        optical = compute_masks(s2_before, s2_after)
        _opt_masks = optical.pop("_masks", None)
        _pixel_area_m2 = optical.get("pixel_area_m2")
        trace.append(
            f"Optical: gain {optical['primary']['gain_km2']} km2 at "
            f"NDWI>={optical['primary_threshold']}, clear {optical['clear_fraction']:.1%}")
        facts["optical"] = {
            "clear_fraction_both_dates": optical["clear_fraction"],
            # Already percents (0.42 means 0.42%, NOT a fraction):
            "cloud_excluded_before_percent": optical["cloud_excluded_before_pct"],
            "cloud_excluded_after_percent": optical["cloud_excluded_after_pct"],
            "primary_threshold_ndwi": optical["primary_threshold"],
            "primary_water_before_km2": optical["primary"]["water_before_km2"],
            "primary_water_after_km2": optical["primary"]["water_after_km2"],
            "primary_gain_km2": optical["primary"]["gain_km2"],
            "sensitivity_gain_km2_by_threshold": [
                {"ndwi_at_least": s["threshold"], "gain_km2": s["gain_km2"]}
                for s in optical["sensitivity"]],
            "ndvi_clear_mean_before": optical["ndvi_clear_mean_before"],
            "ndvi_clear_mean_after": optical["ndvi_clear_mean_after"],
            "ndvi_clear_delta": optical["ndvi_clear_delta"],
        }
    else:
        facts["optical"] = None

    if "sar_candidate" in plan["tools_run"] and sar_present:
        fusion = compute_fusion(s2_before, s2_after, sar_before, sar_after)
        _sar_classes = fusion.pop("_classes", None)
        fusion.pop("_valid_sar", None)
        v = fusion["sar_validation_on_clear"]
        trace.append(
            f"SAR candidate: {fusion['areas_km2']['sar_candidate_under_cloud']} km2 "
            f"under cloud (validation on clear px: P={v['precision']} R={v['recall']} F1={v['f1']})")
        facts["sar"] = {
            "available": True,
            "rule": fusion["sar_rule"],
            "areas_km2": fusion["areas_km2"],
            "validation_on_clear": v,
        }
    else:
        facts["sar"] = {"available": False}

    # ---- Task 4 enrichment: DEM slope sanity + OSM vector intersection ----
    _vector_ok = False
    if _opt_masks is not None and _pixel_area_m2:
        import rasterio as _rasterio

        with _rasterio.open(s2_before) as _src:
            _transform, _crs = _src.transform, _src.crs
        bbox_ll = facts.get("footprint_lonlat")

        # Terrain (alongside raw metrics; baseline numbers unchanged)
        from app.terrain import dem_enabled, slope_filtered_metrics

        if dem_enabled() and bbox_ll:
            named: dict = {}
            if facts.get("optical"):
                named["optical_gain"] = (_opt_masks["gain"],
                                         facts["optical"]["primary_gain_km2"])
            if _sar_classes is not None and facts.get("sar", {}).get("available"):
                named["sar_candidate_under_cloud"] = (
                    _sar_classes["sar_candidate_under_cloud"],
                    facts["sar"]["areas_km2"]["sar_candidate_under_cloud"])
            try:
                facts["terrain"] = slope_filtered_metrics(
                    s2_before, bbox_ll, named, _pixel_area_m2)
                trace.append(
                    f"Terrain: slope filter (>{facts['terrain']['slope_threshold_deg']} deg) "
                    f"high-slope fraction {facts['terrain']['high_slope_fraction_of_aoi']:.1%}")
            except Exception as exc:  # noqa: BLE001 - degrade, never fail the job
                facts["terrain"] = {"status": "unavailable",
                                    "reason": f"DEM unavailable ({type(exc).__name__}); "
                                              "slope-filtered figures not measured in this run."}
                trace.append(f"Terrain: unavailable ({type(exc).__name__})")
        else:
            facts["terrain"] = {"status": "unavailable", "reason": "disabled (PRAMAAN_DEM=off)"}

        # Likelihood classes (V3.3): per-pixel evidence partition.
        # Reference water from JRC-GSW when reachable; persistent-water
        # proxy otherwise (labelled). Terrain arrays reused when DEM ok.
        from app.likelihood import compute_classes
        from app.terrain import fetch_reference_water_mask, terrain_arrays

        _ref_water, _ref_source = None, "persistent_water_before_scene"
        if bbox_ll and dem_enabled():
            try:
                _ref_water = fetch_reference_water_mask(bbox_ll, s2_before)
                _ref_source = "jrc-gsw-occurrence>=80"
            except Exception:  # noqa: BLE001 - proxy fallback, labelled
                _ref_water = None
        _high_slope = _relief_high = None
        if (facts.get("terrain") or {}).get("status") == "ok" and bbox_ll:
            try:
                _tarr = terrain_arrays(s2_before, bbox_ll)
                _high_slope, _relief_high = _tarr["high_slope"], _tarr["relief_high"]
            except Exception:  # noqa: BLE001 - classes degrade (terrain_excluded=0)
                _high_slope = _relief_high = None
        facts["likelihood"] = compute_classes(
            _opt_masks,
            _sar_classes if (facts.get("sar") or {}).get("available") else None,
            _pixel_area_m2,
            reference_water=_ref_water,
            high_slope=_high_slope,
            relief_high=_relief_high,
            sar_validation=(facts.get("sar") or {}).get("validation_on_clear"),
            optical_gain_km2=(facts.get("optical") or {}).get("primary_gain_km2"),
            clear_fraction=(facts.get("optical") or {}).get("clear_fraction_both_dates"),
            reference_source=_ref_source,
        )
        trace.append(
            "Likelihood: confirmed_optical "
            f"{facts['likelihood']['classes_km2'].get('confirmed_optical')} km2, likely_sar "
            f"{facts['likelihood']['classes_km2'].get('likely_sar')} km2, possible_sar "
            f"{facts['likelihood']['classes_km2'].get('possible_sar')} km2 "
            f"(reference water: {_ref_source})")

        # Vector intersection (only when the question asks about settlements/roads)
        import re as _re

        if _re.search(r"village|road|settlement|cut off", question.lower()):
            from app.vector_intersect import vector_intersection

            combined = _opt_masks["gain"].copy()
            if _sar_classes is not None:
                combined |= _sar_classes["sar_candidate_under_cloud"]
            vec = vector_intersection(combined, _transform, _crs, bbox_ll)
            facts["vector"] = vec
            if vec.get("status") == "ok":
                _vector_ok = True
                if "vector_intersect" not in facts["tools_run"]:
                    facts["tools_run"] = [*facts["tools_run"], "vector_intersect"]
                facts["missing_capabilities"] = [
                    m for m in facts["missing_capabilities"]
                    if "vector data" not in m]
                trace.append(
                    f"Vector: {vec['affected_places']['count']} affected places, "
                    f"{vec['affected_roads']['count']} roads "
                    f"({vec['affected_roads']['road_km']} km) from OSM intersection")
            else:
                trace.append(f"Vector: unavailable - {vec.get('reason')}")
        else:
            facts["vector"] = {"status": "not_requested"}

    if intake_meta:
        facts["intake"] = intake_meta
        if intake_meta.get("missing_scl"):
            trace.append(
                "Intake: missing-SCL downgrade - synthetic all-clear SCL "
                "appended; cloud pixels are NOT masked, optical areas are "
                "unmasked estimates")
        if intake_meta.get("optical_reprojected") or intake_meta.get("sar_reprojected"):
            trace.append(
                f"Intake normalization: optical_reprojected="
                f"{bool(intake_meta.get('optical_reprojected'))} "
                f"sar_reprojected={bool(intake_meta.get('sar_reprojected'))}")

    facts["not_in_facts"] = [
        "rainfall amounts or causes of the flood",
        "anything outside the uploaded image footprint",
    ] + facts["missing_capabilities"]
    if not _vector_ok:
        facts["not_in_facts"].insert(
            0, "village or road names / which settlements are cut off "
               "(no measured OSM intersection in facts.vector)")
    if intake_meta and intake_meta.get("missing_scl"):
        facts["not_in_facts"].append(
            "cloud-masked (SCL) optical accuracy: input had no SCL band, "
            "so optical areas are unmasked estimates")

    # V3.1 availability matrix from what was actually measured.
    from app.availability import availability_block

    facts["availability"] = availability_block(
        optical_ready=facts.get("optical") is not None,
        sar_ready=bool((facts.get("sar") or {}).get("available")),
        dem=str((facts.get("terrain") or {}).get("status", "unknown")),
        vector=str((facts.get("vector") or {}).get("status", "unknown")),
    )
    return facts, trace


def _template_fallback(facts: dict) -> str:
    lines = ["Measured answer (templated fallback — model draft failed verification):"]
    if facts.get("optical"):
        o = facts["optical"]
        lines.append(
            f"- Optical new water: {o['primary_gain_km2']} km² "
            f"(NDWI ≥ {o['primary_threshold_ndwi']}), measured only where clear "
            f"on both dates ({o['clear_fraction_both_dates']:.1%} of the area).")
    if facts.get("sar", {}).get("available"):
        s = facts["sar"]
        lines.append(
            f"- SAR candidate new water under cloud: "
            f"{s['areas_km2']['sar_candidate_under_cloud']} km² "
            f"(candidate only, not measured extent; validation F1 "
            f"{s['validation_on_clear']['f1']}).")
    lk = facts.get("likelihood") or {}
    if lk.get("classes_km2"):
        c = lk["classes_km2"]
        lines.append(
            f"- Evidence classes: confirmed optical {c.get('confirmed_optical')} km², "
            f"likely SAR {c.get('likely_sar')} km², possible SAR {c.get('possible_sar')} km² "
            f"(permanent water {c.get('permanent_water')} km² and terrain-excluded "
            f"{c.get('terrain_excluded')} km² are not counted as flood).")
    for adv in lk.get("advisories", []):
        lines.append(f"- Advisory ({adv.get('code')}): {adv.get('detail')}")
    if facts.get("missing_capabilities"):
        lines.append("- Not measured: " + "; ".join(facts["missing_capabilities"]) + ".")
    if facts.get("intake", {}).get("missing_scl"):
        lines.append("- Cloud masking downgraded: input had no SCL band, so optical areas are unmasked estimates.")
    vec = facts.get("vector") or {}
    if vec.get("status") == "ok":
        names = ", ".join(p.get("name", "") for p in vec["affected_places"]["places"][:5] if p.get("name"))
        lines.append(
            f"- OSM intersection (measured): {vec['affected_places']['count']} affected "
            f"places ({names}), {vec['affected_roads']['count']} roads "
            f"({vec['affected_roads']['road_km']} km).")
    else:
        lines.append("- Village/road impacts are not measured in this run (no OSM intersection in facts).")
    lines.append("- Rainfall and causes are not in the measured facts.")
    return "\n".join(lines)


def ask(question: str, facts: dict, trace: list[str],
        s2_before: Path, s2_after: Path,
        sar_before: Path | None, sar_after: Path | None) -> dict:
    """Model call with provider fallback + verifier loop.

    Providers are tried in configured order (see llm_client): in dev
    mode NVIDIA first, OpenRouter only if NVIDIA generates no response
    (quota/5xx/timeout/network). When a Nebius key is present it is
    the sole provider. Verifier retry stays on the successful provider.
    """
    # Vision hook (Task 6): 3-panel critic payload unless mode=off.
    # auto/on attempt vision; provider 503s auto-retry facts-only below.
    from app.vision import build_critic_payload, vision_enabled, vision_mode

    if vision_enabled():
        try:
            overlay_png = build_critic_payload(s2_before, s2_after, sar_before, sar_after)
        except Exception:
            overlay_png = None
    else:
        overlay_png = None
        trace.append("Vision disabled via PRAMAAN_VISION_MODE=off; facts-only answering")
    # Model-facing facts: strip bulky GeoJSON geometry (kept in the
    # returned facts for UI/export; geometry in the prompt bloats the
    # context and can exhaust a reasoning model's output budget).
    import copy as _copy

    llm_facts = _copy.deepcopy(facts)
    _vec = llm_facts.get("vector") or {}
    _vec.pop("roads_geojson", None)
    _vec.pop("places_geojson", None)
    if isinstance(_vec.get("affected_roads"), dict):
        _vec["affected_roads"]["roads"] = _vec["affected_roads"].get("roads", [])[:20]
    user_text = (
        f"Question: {question}\n\nFACTS JSON:\n{json.dumps(llm_facts, indent=2)}")
    content: list[dict] = [{"type": "text", "text": user_text}]
    if overlay_png:
        # build_critic_payload already returns a sized JPEG composite.
        b64 = base64.b64encode(overlay_png).decode()
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })
    def _attempt(cfg: dict):
        import copy
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": copy.deepcopy(content)},
        ]
        try:
            return chat_completion(msgs, cfg)
        except RuntimeError as exc:
            if "503" not in str(exc) and "screening" not in str(exc).lower():
                raise
            trace.append(
                f"AI image context rejected by provider ({cfg['provider']}); "
                f"retried facts-only")
            msgs[1]["content"] = [{"type": "text", "text": user_text}]
            return chat_completion(msgs, cfg)

    configs = provider_configs()
    if not configs:
        raise RuntimeError("AI engine not configured: no provider key in .env")
    answer = usage = elapsed = None
    config = None
    last_exc: RuntimeError | None = None
    for cfg in configs:
        try:
            answer, usage, elapsed = _attempt(cfg)
            if not (answer or "").strip():
                trace.append(f"AI provider {cfg['provider']} returned an empty answer; "
                             f"{'trying next provider' if cfg is not configs[-1] else 'no providers left'}")
                answer = None
                continue
            config = cfg
            break
        except RuntimeError as exc:
            last_exc = exc
            trace.append(f"AI provider {cfg['provider']} failed, "
                         f"{'trying next provider' if cfg is not configs[-1] else 'no providers left'}: {str(exc)[:160]}")
    if answer is None:
        raise last_exc or RuntimeError("All AI providers returned empty answers")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "text", "text": user_text}]},
    ]
    verdict = verify_answer(answer, facts)
    trace.append(
        f"Verifier: checked={verdict['checked']} unverified={verdict['unverified']}")
    source = "model"
    if not verdict["passed"]:
        correction = (
            "Your previous answer contained numbers not in the FACTS JSON: "
            f"{verdict['unverified']}. Regenerate the answer using ONLY "
            "numbers present in the facts. Do not add any other numbers.")
        retry_msgs = messages + [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": correction},
        ]
        retry_msgs[1]["content"] = [{"type": "text", "text": user_text}]
        try:
            answer2, usage2, elapsed2 = chat_completion(retry_msgs, config)
        except RuntimeError as exc:
            trace.append(f"Verifier retry call failed ({str(exc)[:160]}); templated fallback")
            answer, verdict, source = _template_fallback(facts), verdict, "templated-fallback"
        else:
            elapsed = round(elapsed + elapsed2, 2)
            usage = usage2 or usage
            verdict2 = verify_answer(answer2, facts)
            trace.append(
                f"Verifier retry: checked={verdict2['checked']} unverified={verdict2['unverified']}")
            if verdict2["passed"]:
                answer, verdict, source = answer2, verdict2, "model-retry"
            else:
                answer, verdict, source = _template_fallback(facts), verdict2, "templated-fallback"
                trace.append("Verifier fallback: templated answer from facts")

    trace.append(
        f"AI call: provider={config['provider']} model={config['model']} "
        f"latency={elapsed}s tokens={usage.get('total_tokens', 'not returned')}")
    from app.ui_actions import build_ui_actions

    return {"answer": answer, "facts": facts, "trace": trace,
            "provider": config["provider"], "model": config["model"],
            "usage": usage, "elapsed_s": elapsed,
            "verifier": verdict, "answer_source": source,
            "ui_actions": build_ui_actions(facts)}
