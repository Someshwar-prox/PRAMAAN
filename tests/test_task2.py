"""Task 2: suggest proxy caching, geo previews, deterministic ui_actions."""

from pathlib import Path

import app.plan as plan
from app.preview import preview_corners_lonlat, render_preview_geo
from app.ui_actions import build_ui_actions, empty_ui_actions

DATA = Path(__file__).resolve().parent.parent / "data" / "valencia"
BEFORE = DATA / "before_20241026.tif"


def test_suggest_uses_photon_and_caches(monkeypatch):
    plan._SUGGEST_CACHE.clear()
    calls = []

    def fake_photon(q):
        calls.append(q)
        return [{"label": "Valencia, Spain", "lon": -0.37, "lat": 39.47, "source": "photon"}]

    monkeypatch.setattr(plan, "_geocode_photon", fake_photon)
    first = plan.suggest("Valencia")
    second = plan.suggest("valencia")
    assert first == second
    assert len(calls) == 1  # second call served from cache
    assert first[0]["label"] == "Valencia, Spain"


def test_suggest_short_query_and_pin(monkeypatch):
    assert plan.suggest("va") == []
    seen = []
    monkeypatch.setattr(plan, "_pin_candidates",
                        lambda pin: seen.append(pin) or
                        [{"label": f"PIN {pin} district", "lon": 80.6, "lat": 16.5, "source": "pin"}])
    out = plan.suggest("522001")
    assert seen == ["522001"]
    assert out[0]["lon"] == 80.6


def test_preview_geo_corners_and_size():
    if not BEFORE.exists():
        return
    from PIL import Image
    import io

    png = render_preview_geo(BEFORE)
    img = Image.open(io.BytesIO(png))
    assert max(img.size) <= 1400
    corners = preview_corners_lonlat(BEFORE)
    assert corners is not None and len(corners) == 4
    # NW corner near the known Valencia bounds
    assert corners[0][0] == -0.555247 or abs(corners[0][0] - (-0.555)) < 0.01
    assert abs(corners[0][1] - 39.504) < 0.01


def test_ui_actions_from_facts():
    facts = {
        "footprint_lonlat": [-0.55, 39.35, -0.34, 39.50],
        "optical": {"primary_gain_km2": 3.597, "primary_threshold_ndwi": 0.2,
                    "ndvi_clear_delta": -0.076},
        "sar": {"available": True,
                "areas_km2": {"sar_candidate_under_cloud": 14.537, "both_agree_gain": 1.879}},
    }
    actions = build_ui_actions(facts)
    assert actions["fit_bbox"] == facts["footprint_lonlat"]
    assert "evidence" in actions["show_layers"]
    labels = [c["label"] for c in actions["evidence_chips"]]
    assert any("3.597" in label for label in labels)
    assert any("14.537" in label for label in labels)
    assert all(c["bbox"] == facts["footprint_lonlat"] for c in actions["evidence_chips"])


def test_ui_actions_empty_and_optical_only():
    assert build_ui_actions({}) == empty_ui_actions()
    actions = build_ui_actions({"footprint_lonlat": [0, 0, 1, 1],
                                  "optical": {"primary_gain_km2": 0.5, "primary_threshold_ndwi": 0.2},
                                  "sar": {"available": False}})
    assert actions["show_layers"] == ["after", "evidence"]
    assert actions["dim_other_layers"] == ["before"]


def test_suggest_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main

    monkeypatch.setattr(main, "geocode_suggest", lambda q: [{"label": "X", "lon": 1.0, "lat": 2.0, "source": "photon"}])
    client = TestClient(main.app)
    r = client.get("/api/geocode/suggest", params={"q": "Valencia"})
    assert r.status_code == 200, r.text
    assert r.json()["suggestions"][0]["label"] == "X"
    r = client.get("/api/sample/preview-geo/before")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"


def test_chat_response_has_ui_actions():
    from fastapi.testclient import TestClient

    import app.main as main

    client = TestClient(main.app)
    r = client.post("/api/chat", json={"message": "hello, what can you do?"})
    assert r.status_code == 200, r.text
    actions = r.json().get("ui_actions")
    assert actions is not None
    assert set(actions) == {"show_layers", "dim_other_layers", "fit_bbox", "evidence_chips"}
