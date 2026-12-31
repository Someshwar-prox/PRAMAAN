"""V3.1: availability matrix + measurement modes."""

from pathlib import Path

import app.plan as plan
from app.availability import assess_mode, availability_block
from app.engine import build_facts

DATA = Path(__file__).resolve().parent.parent / "data" / "valencia"
B, A = DATA / "before_20241026.tif", DATA / "after_20241031.tif"
SB, SA = DATA / "sar_before_20241020.tif", DATA / "sar_after_20241101.tif"
BBOX = [-0.55, 39.35, -0.35, 39.50]


def _item(iid, dt):
    return {"id": iid, "bbox": BBOX,
            "properties": {"datetime": dt, "eo:cloud_cover": 10.0},
            "assets": {}}


def test_assess_mode_matrix():
    assert assess_mode(True, True) == "fused"
    assert assess_mode(True, False) == "optical_only"
    assert assess_mode(False, True) == "sar_only"
    assert assess_mode(False, False) == "insufficient"
    assert assess_mode(True, True, within_limits=False) == "insufficient"
    blk = availability_block(True, False, dem="ok")
    assert blk["mode"] == "optical_only" and blk["dem"] == "ok"


def test_preflight_optical_only_mode(monkeypatch):
    def fake_search(collection, bbox, dt, limit=200):
        if collection == "sentinel-1-grd":
            return []
        if "2024-10-20" in dt:
            return [_item("S2_X_T30SYJ_A", "2024-10-26T10:00:00Z")]
        return [_item("S2_X_T30SYJ_B", "2024-10-31T10:00:00Z")]

    monkeypatch.setattr(plan, "_stac_search", fake_search)
    pf = plan.preflight(BBOX, ["2024-10-20", "2024-10-28"], ["2024-10-29", "2024-11-05"])
    assert pf["optical_ready"] is True
    assert pf["sar_ready"] is False
    assert pf["ready"] is True            # fetch can proceed optical-only
    assert pf["fully_ready"] is False
    assert pf["mode"] == "optical_only"
    assert pf["availability"]["sar"] == "none"


def test_build_facts_availability_block(monkeypatch):
    if not B.exists():
        return
    monkeypatch.setenv("PRAMAAN_DEM", "off")
    monkeypatch.setenv("PRAMAAN_VECTOR", "off")
    facts, _trace = build_facts("Where did the floodwater spread?",
                                B, A, SB, SA)
    av = facts["availability"]
    assert av["optical"] == "ok" and av["sar"] == "ok"
    assert av["mode"] == "fused"
    assert av["dem"] == "unavailable"  # PRAMAAN_DEM=off
