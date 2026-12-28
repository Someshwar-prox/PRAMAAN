"""Brick 5 verifier: every number in a draft answer must trace to facts.

Numbers are extracted from the draft, ignoring list markers. Each
extracted value must match a fact value (or a standard rounding of
it, or its percent form) within a small tolerance. The caller retries
the model once with the offending numbers named, then falls back to a
server-templated answer built directly from facts -- unverified model
numbers never reach the user.
"""

from __future__ import annotations

import re

_NUMBER_RE = re.compile(r"-?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\d+\.\d+")
_LIST_MARKER_RE = re.compile(r"(?m)^\s*(?:\(\d+\)|\d+\.)\s*")


def _allowed_values(facts: dict) -> list[float]:
    values: list[float] = []

    def walk(node, key: str = ""):
        if isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            values.append(float(node))
            # Fraction-form facts (0..1) may legitimately be quoted as
            # percents. Percent-form facts (keys saying pct/percent)
            # must NOT spawn a x100 variant -- that would wave through
            # a 100x unit error (0.42% miswritten as 42%).
            if "fraction" in key and 0.0 < float(node) < 1.0:
                values.append(float(node) * 100.0)
        elif isinstance(node, dict):
            for k, v in node.items():
                walk(v, str(k))
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v, key)

    walk(facts)
    return values


def _matches(token_value: float, decimals: int, allowed: list[float]) -> bool:
    for a in allowed:
        if round(a, decimals) == round(token_value, decimals):
            return True
        tol = max(0.011 * (10 ** -decimals), abs(a) * 0.006)
        if abs(a - token_value) <= tol:
            return True
    return False


def verify_answer(answer: str, facts: dict) -> dict:
    allowed = _allowed_values(facts)
    cleaned = _LIST_MARKER_RE.sub("", answer)
    unverified: list[str] = []
    checked = 0
    for match in _NUMBER_RE.finditer(cleaned):
        token = match.group(0).replace(",", "")
        # Ignore bare small integers that are enumerations/structure,
        # reference years are not expected in facts-based answers.
        try:
            value = float(token)
        except ValueError:
            continue
        decimals = len(token.split(".")[1]) if "." in token else 0
        if decimals == 0 and value in (1.0, 2.0, 3.0):
            continue
        checked += 1
        if not _matches(value, decimals, allowed):
            unverified.append(match.group(0))
    return {"checked": checked, "unverified": unverified, "passed": not unverified}
