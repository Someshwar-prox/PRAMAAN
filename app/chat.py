"""Chat layer (core): general conversation vs project plan drafts.

Deterministic mode detection first -- no AI call is spent deciding
whether a message is project work:
- general: greetings/help/concept questions -> model answers
  conversationally with NO measurement facts (and no invented
  measurements about any place).
- plan: the message carries a place/PIN/coords and/or project intent
  (flood, water, crops, change) -> resolve to a PlanDraft + catalogue
  preflight (existing plan.py), returned for the UI card to render.
- needs_place: project intent but nothing resolvable as a place ->
  one templated question with preset suggestions, no AI call.

Follow-ups against a caller-held current_plan (the last draft +
candidates, as returned here) are handled deterministically:
"widen dates by 7 days" and "use the second candidate".
"""

from __future__ import annotations

import re
from datetime import date, timedelta

from app.llm_client import chat_completion, provider_configs
from app.plan import _place_phrase, bbox_around_point, preflight, resolve_plan

PROJECT_TERMS = re.compile(
    r"flood|inundat|submerged|under ?water|\bwater\b|crop|vegetation|ndvi|"
    r"greener|browner|harvest|what changed|changed|damage|spread|"
    r"before and after|earthquake|rainfall", re.I)
GENERAL_PATTERNS = [
    re.compile(p, re.I) for p in (
        r"^\s*(hi|hello|hey|namaste)\b",
        r"\b(what is|what does|explain|meaning of|how does|how do i|help)\b",
        r"\b(what can you do|how to use|who are you)\b",
        r"\b(thanks|thank you|bye|goodbye)\b",
    )
]
# Definitional questions ("What is NDWI?") must reach the general guide
# even though they contain project keywords — manual-test flaw 2026-12-31:
# the keyword router geocoded noise words into a random Hungarian village.
# Measurement-intent phrasing still routes to the plan path.
DEFINITION_RE = re.compile(
    r"\b(what is|what does|what are|explain|meaning of|how does|define|definition)\b", re.I)
MEASURE_INTENT_RE = re.compile(
    r"\b(how much|how many|measure|extent in|spread in|km2|km²|flooded area)\b", re.I)


def _is_definitional(text: str) -> bool:
    return bool(DEFINITION_RE.search(text) and not MEASURE_INTENT_RE.search(text))
COORD_RE = re.compile(r"-?\d{1,3}\.\d+\s*,\s*-?\d{1,3}\.\d+")
PIN_RE = re.compile(r"\b\d{6}\b")

GENERAL_SYSTEM = """You are the Pramaan assistant, a friendly guide to a \
satellite-evidence tool. Answer in plain text with no emojis, about \
Pramaan, satellites, SAR/optical imagery, floods and crops in general \
terms.

BREVITY (strict): match the length to the question. Simple facts, \
greetings and thanks: ONE short sentence. Concepts ("what is NDWI"): \
2-4 short sentences maximum. Use a list only when the user asks for \
steps. Never pad with history, culture, examples or offers the user \
did not ask for. Do not pitch Pramaan unless the user asks about \
measuring a place or using the tool. End cleanly after answering.

STYLE (strict): never begin with filler like "As an AI", "Certainly", \
"Sure!", or "It's important to note". Never restate the user's \
question. No closing offers ("Let me know if you need anything \
else") unless it is a concrete next step. If the user asks for an \
exact word/line count, obey it exactly. If a word is ambiguous \
(Java, flood as verb/noun), answer the most common meaning in one \
sentence and name the other in a few words — do not dump both.

Hard rule: do NOT invent measurements about any specific place \
or date (no invented km2 figures, place-specific claims, or events). \
If the user asks to measure a real place, say in one sentence that a \
project draft is needed: a place name, PIN code, or coordinates plus \
before/after times, and Pramaan will fetch and measure it."""


def _is_general(text: str) -> bool:
    has_place_signal = bool(COORD_RE.search(text) or PIN_RE.search(text))
    if has_place_signal:
        return False
    return any(p.search(text) for p in GENERAL_PATTERNS)


def _shift_date(iso: str, days: int) -> str:
    y, m, d = (int(x) for x in iso.split("-"))
    return str(date(y, m, d) + timedelta(days=days))


def _followup_plan(text: str, current: dict | None) -> dict | None:
    """Handle widen/candidate follow-ups against a held plan, else None."""
    if not current:
        return None
    draft = current.get("draft") or {}
    low = text.lower()
    if "widen" in low and draft.get("bbox"):
        before = [_shift_date(draft["before_window"][0], -7), draft["before_window"][1]]
        after = [draft["after_window"][0], _shift_date(draft["after_window"][1], 7)]
        new_draft = {**draft, "before_window": before, "after_window": after}
        return {"mode": "plan",
                "reply": "Windows widened by 7 days on each side. "
                         "Preflight re-checked below — adjust the box or dates if needed.",
                "draft": new_draft,
                "candidates": current.get("candidates", []),
                "preflight": preflight(new_draft["bbox"], before, after)}
    m = re.search(r"(first|second|third|fourth|fifth|1|2|3|4|5)\s+(candidate|one|option)", low)
    if m and current.get("candidates"):
        words = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}
        idx = words.get(m.group(1), int(m.group(1)) - 1 if m.group(1).isdigit() else 0)
        cands = current["candidates"]
        if 0 <= idx < len(cands):
            c = cands[idx]
            bbox = bbox_around_point(c["lon"], c["lat"])
            new_draft = {**draft, "bbox": bbox, "place_label": c["label"],
                         "source": c.get("source", draft.get("source", "")),
                         "area_km2": 144.0}
            return {"mode": "plan",
                    "reply": f"Using candidate: {c['label']}. Draft updated and preflight re-checked.",
                    "draft": new_draft, "candidates": cands,
                    "preflight": preflight(bbox, new_draft["before_window"],
                                            new_draft["after_window"])}
    return None


_GENERIC_PHRASES = {"", "damage", "flood", "flooding", "water", "inundation",
                    "changed", "spread", "damage creek", "that place",
                    "this place", "there", "that location", "place"}


def _history_place_text(history, current_text: str) -> str | None:
    """Most recent earlier user text containing a usable place phrase.

    Enables natural references ("that place", "there") — the Hijj
    transcript failure where context lived only in the previous message.
    """
    if not history:
        return None
    for entry in reversed(history):
        if isinstance(entry, dict):
            prev = str(entry.get("text") or "")
        else:
            prev = str(entry)
        if not prev or prev.strip() == current_text.strip():
            continue
        phrase = _place_phrase(prev, None).strip().lower()
        if phrase and phrase not in _GENERIC_PHRASES and len(phrase) >= 3:
            return prev
    return None


def chat_message(message: str, current_plan: dict | None = None,
                 history: list | None = None) -> dict:
    text = message.strip()
    if not text:
        raise ValueError("Message is empty.")

    followup = _followup_plan(text, current_plan)
    if followup is not None:
        return followup

    has_project_terms = bool(PROJECT_TERMS.search(text))
    has_place_signal = bool(COORD_RE.search(text) or PIN_RE.search(text))

    # Routing architecture (manual-test fix 2026-12-31): project path only
    # when project terms/place signals/follow-ups are present. Everything
    # else — how tall, why, who won, jokes, trolls — goes to the general
    # guide instead of the robotic needs_place template. The old
    # pattern-list gate failed 7/12 random prompts in live testing.
    if ((_is_general(text) and not has_project_terms)
            or (_is_definitional(text) and not has_place_signal)
            or (not has_project_terms and not has_place_signal)):
        configs = provider_configs()
        if not configs:
            return {"mode": "general",
                    "reply": "Hello! I can help explore satellite changes — "
                             "tell me a place (name, PIN, or coordinates) and "
                             "before/after times, or upload prepared GeoTIFFs."}
        try:
            answer, _usage, _elapsed = chat_completion(
                [{"role": "system", "content": GENERAL_SYSTEM},
                 {"role": "user", "content": text}], configs[0])
            return {"mode": "general", "reply": answer}
        except RuntimeError:
            return {"mode": "general",
                    "reply": "Hello! AI conversation is temporarily unavailable, "
                             "but place drafts still work: give me a place name/PIN/"
                             "coordinates and before/after times."}

    if has_project_terms or has_place_signal:
        # Generic words alone ("damage", "flood") are not a place --
        # resolvers can otherwise geocode them to real creek names.
        phrase = _place_phrase(text, None).strip().lower()
        resolved = None
        if phrase in _GENERIC_PHRASES and not has_place_signal:
            # "that place" / generic-only ask: fall back to the place the
            # user mentioned earlier in this conversation, if any.
            hint = _history_place_text(history, text)
            if hint:
                try:
                    resolved = resolve_plan(hint)
                except ValueError:
                    resolved = None
            if resolved is None:
                return {"mode": "needs_place",
                        "reply": ("Which place do you mean? Give me a place name, "
                                  "a 6-digit PIN, or coordinates (e.g. 16.5062, 80.6480), "
                                  "plus roughly when ‘before’ and ‘after’ should be."),
                        "draft": None, "candidates": []}
        try:
            if resolved is None:
                resolved = resolve_plan(text)
        except ValueError as exc:
            # "that place" with a messy sentence: retry with the place from
            # earlier in this conversation before giving up (Hijj transcript).
            hint = _history_place_text(history, text)
            if hint:
                try:
                    resolved = resolve_plan(hint)
                except ValueError:
                    resolved = None
            if resolved is None:
                # Friendly copy: never dump the internal extracted phrase.
                detail = str(exc)
                if "Place not found" in detail or "No place, PIN, or coordinates found" in detail:
                    detail = "I couldn't find that place"
                return {"mode": "needs_place",
                        "reply": (f"{detail}. "
                                  "Try a nearby city/district name, a 6-digit PIN, "
                                  "coordinates like 16.5062, 80.6480, or a preset below."),
                        "draft": None, "candidates": []}
        draft = resolved["draft"]
        pf = resolved["preflight"]
        if resolved["status"] == "disambiguate":
            reply = (f"“{draft['place_label']}” is ambiguous — I found "
                     f"{len(resolved['candidates'])} candidates. "
                     "Tap the right one on the card (or draw the box on the map).")
        elif pf.get("ready"):
            ob, oa = pf["optical_before"], pf["optical_after"]
            sar_txt = (f"SAR orbit {pf.get('sar_relative_orbit')} ready."
                       if pf.get("sar_ready") else
                       "No SAR pair in these windows — fetch will run optical-only (labelled in the answer).")
            reply = (f"Draft ready for {draft['place_label']}: optical "
                     f"{ob['datetime'][:10]} ({ob['cloud_cover_pct']:.0f}% cloud) → "
                     f"{oa['datetime'][:10]} ({oa['cloud_cover_pct']:.0f}%), "
                     f"{sar_txt} "
                     "Check the card, then fetch & measure.")
        else:
            reply = (f"Draft for {draft['place_label']} is built, but the catalogue "
                     "preflight found no usable pair in those windows. "
                     "Try widening the dates (say “widen dates by 7 days”).")
        return {"mode": "plan", "reply": reply, "draft": draft,
                "candidates": resolved["candidates"], "preflight": pf}

    return {"mode": "needs_place",
            "reply": ("What place would you like to explore? Give me a place name, "
                      "a 6-digit PIN, or coordinates (e.g. 16.5062, 80.6480), "
                      "plus roughly when ‘before’ and ‘after’ should be."),
            "draft": None, "candidates": []}
