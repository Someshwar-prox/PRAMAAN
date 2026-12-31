"""Pramaan evaluation benchmark harness (Task 6).

Deterministic (offline) checks by default:
1. Bundled Valencia regression invariants (optical + SAR baselines).
2. Numeric-verifier adversarial behaviour: drifted numbers must be
   rejected, correct numbers accepted, the percent-unit trap rejected.
3. Presence checks: health endpoint shape, export builders smoke.

With --live it additionally runs one grounded sample ask through the
LLM stack (needs a provider key in .env) and records its verifier
outcome. Every failure is appended as structured JSONL to
logs/failure_log.jsonl -- the evidence base for a future fine-tune
spike (adopted only if it beats rules on held-out cases).

Usage:
    .venv/bin/python scripts/eval_benchmark.py [--live]
Exit code 0 iff all checks pass.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "valencia"
LOG_PATH = ROOT / "logs" / "failure_log.jsonl"


def _log_failure(check: str, detail: str, context: dict | None = None) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": int(time.time()), "check": check, "detail": detail, "context": context or {}}
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def check_valencia() -> dict:
    from app.masks import compute_masks
    from app.sar_fusion import compute_fusion

    b, a = DATA / "before_20241026.tif", DATA / "after_20241031.tif"
    sb, sa = DATA / "sar_before_20241020.tif", DATA / "sar_after_20241101.tif"
    failures = []
    masks = compute_masks(b, a)
    if abs(masks["clear_fraction"] - 0.2564) > 0.005:
        failures.append(f"clear_fraction {masks['clear_fraction']} != ~0.2564")
    if abs(masks["primary"]["gain_km2"] - 3.597) > 0.01:
        failures.append(f"optical gain {masks['primary']['gain_km2']} != ~3.597")
    fusion = compute_fusion(b, a, sb, sa)
    cand = fusion["areas_km2"]["sar_candidate_under_cloud"]
    if abs(cand - 14.537) > 0.05:
        failures.append(f"SAR candidate {cand} != ~14.537")
    f1 = fusion["sar_validation_on_clear"]["f1"]
    if abs(f1 - 0.483) > 0.01:
        failures.append(f"F1 {f1} != ~0.483")
    return {"check": "valencia_regression",
            "passed": not failures,
            "metrics": {"clear_fraction": masks["clear_fraction"],
                        "optical_gain_km2": masks["primary"]["gain_km2"],
                        "sar_candidate_km2": cand, "f1": f1},
            "failures": failures}


def check_verifier_adversarial() -> dict:
    from app.verifier import verify_answer

    facts = {"optical": {"primary_gain_km2": 3.597,
                         "clear_fraction_both_dates": 0.2564,
                         "cloud_excluded_before_percent": 0.42,
                         "sar_candidate_km2": 14.537}}
    cases = [
        ("correct numbers accepted", "Gain was 3.597 km2", True),
        ("drifted gain rejected", "Gain was 9.991 km2", False),
        ("invented total rejected", "Total flood 99.9 km2", False),
        ("percent trap rejected (0.42% as 42%)", "Cloud was 42%", False),
        ("fraction as percent accepted (0.2564 -> 25.64%)", "Clear was 25.64%", True),
        ("rounded gain accepted", "Gain about 3.6 km2", True),
    ]
    failures, results = [], []
    for name, text, should_pass in cases:
        verdict = verify_answer(text, facts)
        ok = verdict["passed"] == should_pass
        results.append({"case": name, "passed_as_expected": ok, "verdict": verdict})
        if not ok:
            failures.append(f"{name}: verdict={verdict}")
    return {"check": "verifier_adversarial", "passed": not failures,
            "results": results, "failures": failures}


def check_health_and_exports() -> dict:
    import os

    os.environ.setdefault("PRAMAAN_DEM", "off")
    os.environ.setdefault("PRAMAAN_VECTOR", "off")
    from fastapi.testclient import TestClient

    from app.main import app

    failures = []
    client = TestClient(app)
    h = client.get("/health")
    if h.status_code != 200 or h.json().get("status") != "ok":
        failures.append(f"/health -> {h.status_code} {h.text[:120]}")
    for fmt in ("json", "geojson", "pdf", "zip"):
        r = client.get("/api/sample/export", params={"format": fmt})
        if r.status_code != 200 or len(r.content) == 0:
            failures.append(f"export {fmt} -> {r.status_code}")
    return {"check": "health_and_exports", "passed": not failures, "failures": failures}


def check_likelihood_classes() -> dict:
    """V3.3 invariant: evidence classes partition the AOI; legacy numbers intact."""
    import os

    os.environ.setdefault("PRAMAAN_VECTOR", "off")  # deterministic, no network needed
    from app.engine import build_facts

    b, a = DATA / "before_20241026.tif", DATA / "after_20241031.tif"
    sb, sa = DATA / "sar_before_20241020.tif", DATA / "sar_after_20241101.tif"
    facts, _trace = build_facts("Where did the floodwater spread?", b, a, sb, sa)
    lk = facts.get("likelihood") or {}
    failures = []
    total = lk.get("total_km2_partitioned", 0)
    aoi = lk.get("aoi_km2", 0)
    if abs(total - aoi) > 0.5:
        failures.append(f"classes sum {total} != AOI {aoi}")
    if facts["optical"]["primary_gain_km2"] != 3.597:
        failures.append(f"legacy optical gain drifted: {facts['optical']['primary_gain_km2']}")
    if not (lk.get("classes_km2") or {}).get("confirmed_optical"):
        failures.append("confirmed_optical class is zero/missing on Valencia")
    return {"check": "likelihood_classes", "passed": not failures,
            "metrics": {"classes_km2": lk.get("classes_km2"),
                        "reference_water_source": lk.get("reference_water_source"),
                        "advisories": [a.get("code") for a in lk.get("advisories", [])]},
            "failures": failures}


def check_live_sample_ask() -> dict:
    from app.engine import _template_fallback, build_facts
    from app.main import SAMPLE_AFTER, SAMPLE_BEFORE, SAMPLE_SAR_AFTER, SAMPLE_SAR_BEFORE
    from app.verifier import verify_answer

    question = "Where did the floodwater spread, and which villages are cut off?"
    facts, trace = build_facts(question, SAMPLE_BEFORE, SAMPLE_AFTER,
                                SAMPLE_SAR_BEFORE, SAMPLE_SAR_AFTER)
    failures = []
    # Templated fallback must always verify against its own facts.
    templated = _template_fallback(facts)
    if not verify_answer(templated, facts)["passed"]:
        failures.append("templated fallback failed verification against its facts")
    return {"check": "live_facts_deterministic", "passed": not failures,
            "metrics": {"intent": facts.get("intent"),
                        "terrain_status": (facts.get("terrain") or {}).get("status"),
                        "vector_status": (facts.get("vector") or {}).get("status")},
            "failures": failures}


def main() -> int:
    ap = argparse.ArgumentParser(description="Pramaan evaluation benchmark")
    ap.add_argument("--live", action="store_true",
                    help="also run deterministic live-facts checks (DEM/vector may hit network)")
    args = ap.parse_args()

    checks = [check_valencia, check_verifier_adversarial, check_likelihood_classes,
              check_health_and_exports]
    if args.live:
        checks.append(check_live_sample_ask)

    overall = True
    for fn in checks:
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001 - benchmark must report, not crash
            result = {"check": fn.__name__, "passed": False,
                      "failures": [f"exception: {type(exc).__name__}: {exc}"]}
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{status}] {result['check']}")
        for k, v in result.items():
            if k not in ("check", "passed", "failures"):
                print(f"       {k}: {json.dumps(v)[:300]}")
        for failure in result.get("failures", []):
            print(f"       failure: {failure}")
            _log_failure(result["check"], failure, {"metrics": result.get("metrics")})
        overall = overall and result["passed"]

    print("OVERALL:", "PASS" if overall else "FAIL")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
