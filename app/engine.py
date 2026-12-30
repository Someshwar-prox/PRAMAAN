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
- If the FACTS do not contain something the user asks for, say \
clearly that it is not measured in the provided facts.
- Structure: (1) short answer, (2) bullet list of evidence with \
the numbers, (3) limits/what is not known."""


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

    if "ndwi_water" in plan["tools_run"] or "ndvi_from_optical" in plan["tools_run"]:
        optical = compute_masks(s2_before, s2_after)
        optical.pop("_masks", None)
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
        fusion.pop("_classes", None)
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
        "village or road names / which settlements are cut off",
        "rainfall amounts or causes of the flood",
        "anything outside the uploaded image footprint",
    ] + plan["missing_capabilities"]
    if intake_meta and intake_meta.get("missing_scl"):
        facts["not_in_facts"].append(
            "cloud-masked (SCL) optical accuracy: input had no SCL band, "
            "so optical areas are unmasked estimates")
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
    if facts.get("missing_capabilities"):
        lines.append("- Not measured: " + "; ".join(facts["missing_capabilities"]) + ".")
    if facts.get("intake", {}).get("missing_scl"):
        lines.append("- Cloud masking downgraded: input had no SCL band, so optical areas are unmasked estimates.")
    lines.append("- Village/road names, rainfall and causes are not in the measured facts.")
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
    if sar_before is not None and sar_after is not None:
        overlay_png = render_fusion_overlay(s2_before, s2_after, sar_before, sar_after)
    else:
        overlay_png = render_overlay(s2_before, s2_after)
    user_text = (
        f"Question: {question}\n\nFACTS JSON:\n{json.dumps(facts, indent=2)}")
    content: list[dict] = [{"type": "text", "text": user_text}]
    if overlay_png:
        img = Image.open(io.BytesIO(overlay_png)).convert("RGB")
        img.thumbnail((512, 512))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
        b64 = base64.b64encode(buf.getvalue()).decode()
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
            config = cfg
            break
        except RuntimeError as exc:
            last_exc = exc
            trace.append(f"AI provider {cfg['provider']} failed, "
                         f"{'trying next provider' if cfg is not configs[-1] else 'no providers left'}: {str(exc)[:160]}")
    if answer is None:
        raise last_exc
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
