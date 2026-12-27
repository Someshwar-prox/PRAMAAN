"""Brick 4 engine: measured facts -> grounded plain-English answer.

The model never measures. Bricks 1-3 compute every number; this module
assembles those numbers into a facts packet and asks the configured
model (see llm_client) to write the answer using only that packet.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from PIL import Image

from app.geo_checks import analyse_pair
from app.llm_client import chat_completion
from app.masks import compute_masks
from app.sar_fusion import compute_fusion, render_fusion_overlay

SYSTEM_PROMPT = """You are Pramaan, an assistant for a district disaster \
officer with no GIS training. Answer in plain English, briefly.

Hard rules:
- Use ONLY the numbers and facts in the FACTS JSON. Never invent \
numbers, place names, village names, or road names.
- Optical water area is measured only where the sky was clear on \
both dates. Always state the clear-sky percentage when you quote \
an optical area.
- SAR figures are CANDIDATE water, not measured flood extent. \
Report them as candidates with their uncertainty, never merged \
into a single total flood number.
- If the FACTS do not contain something the user asks for (for \
example village or road names, rainfall, causes), say clearly \
that it is not measured in the provided facts. Do not guess.
- Structure: (1) short answer, (2) bullet list of evidence with \
the numbers, (3) limits/what is not known."""


def build_facts(s2_before: Path, s2_after: Path,
                sar_before: Path, sar_after: Path) -> tuple[dict, list[str]]:
    """Run Bricks 1-3 and assemble the facts packet + trace steps.

    Raises ValueError (refusal) if the pair checks fail -- callers
    must surface this BEFORE any AI call is made.
    """
    trace: list[str] = []
    pair = analyse_pair(s2_before, s2_after, s2_before.name, s2_after.name)
    failed = [c for c in pair["pair_checks"] if c["status"] == "fail"]
    if failed:
        names = "; ".join(f"{c['name']}: {c['detail']}" for c in failed)
        raise ValueError(f"Incompatible inputs, refusing to answer: {names}")
    warns = [c["name"] for c in pair["pair_checks"] if c["status"] == "warn"]
    trace.append("Brick 1 checks: pass" + (f" (warnings: {', '.join(warns)})" if warns else ""))

    optical = compute_masks(s2_before, s2_after)
    optical.pop("_masks", None)
    trace.append(
        f"Brick 2 optical: gain {optical['primary']['gain_km2']} km2 at "
        f"NDWI>={optical['primary_threshold']}, clear {optical['clear_fraction']:.1%}")

    fusion = compute_fusion(s2_before, s2_after, sar_before, sar_after)
    fusion.pop("_classes", None)
    fusion.pop("_valid_sar", None)
    v = fusion["sar_validation_on_clear"]
    trace.append(
        f"Brick 3 SAR candidate: {fusion['areas_km2']['sar_candidate_under_cloud']} km2 "
        f"under cloud (validation on clear px: P={v['precision']} R={v['recall']} F1={v['f1']})")

    facts = {
        "pair_compatible": True,
        "optical": {
            "clear_fraction_both_dates": optical["clear_fraction"],
            "cloud_excluded_before_pct": optical["cloud_excluded_before_pct"],
            "cloud_excluded_after_pct": optical["cloud_excluded_after_pct"],
            "primary_threshold_ndwi": optical["primary_threshold"],
            "primary_water_before_km2": optical["primary"]["water_before_km2"],
            "primary_water_after_km2": optical["primary"]["water_after_km2"],
            "primary_gain_km2": optical["primary"]["gain_km2"],
            "sensitivity_gain_km2_by_threshold": [
                {"ndwi_at_least": s["threshold"], "gain_km2": s["gain_km2"]}
                for s in optical["sensitivity"]],
        },
        "sar": {
            "rule": fusion["sar_rule"],
            "areas_km2": fusion["areas_km2"],
            "validation_on_clear": v,
        },
        "not_in_facts": [
            "village or road names / which settlements are cut off",
            "rainfall amounts or causes of the flood",
            "anything outside the uploaded image footprint",
        ],
    }
    return facts, trace


def ask(question: str, facts: dict, trace: list[str],
        s2_before: Path, s2_after: Path,
        sar_before: Path, sar_after: Path, config: dict) -> dict:
    """Call the configured model with facts (+ overlay image context)."""
    overlay_png = render_fusion_overlay(s2_before, s2_after, sar_before, sar_after)
    user_text = (
        f"Question: {question}\n\nFACTS JSON:\n{json.dumps(facts, indent=2)}")
    content: list[dict] = [{"type": "text", "text": user_text}]
    if overlay_png:
        # Downscale for the model call: context only (numbers come from
        # facts), and it keeps per-call token cost small on paid providers.
        img = Image.open(io.BytesIO(overlay_png)).convert("RGB")
        img.thumbnail((512, 512))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
        b64 = base64.b64encode(buf.getvalue()).decode()
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    try:
        answer, usage, elapsed = chat_completion(messages, config)
    except RuntimeError as exc:
        # Provider image path can fail independently of the text path
        # (observed: free-tier image screening 503s). Facts carry the
        # grounding, so fall back to a facts-only call and disclose it.
        if "503" not in str(exc) and "screening" not in str(exc).lower():
            raise
        trace.append("AI image context rejected by provider; retried facts-only")
        messages[1]["content"] = [{"type": "text", "text": user_text}]
        answer, usage, elapsed = chat_completion(messages, config)
    trace.append(
        f"AI call: provider={config['provider']} model={config['model']} "
        f"latency={elapsed}s tokens={usage.get('total_tokens', 'not returned')}")
    return {"answer": answer, "facts": facts, "trace": trace,
            "provider": config["provider"], "model": config["model"],
            "usage": usage, "elapsed_s": elapsed}
