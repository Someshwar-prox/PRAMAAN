"""Manual-test regression: natural phrasing must not pollute geocode queries."""

from app.plan import _place_phrase


def test_asheville_sentence_phrase_clean():
    text = ("Where did the floodwater spread near Asheville, North Carolina "
            "between 2024-09-25 and 2024-09-28?")
    assert _place_phrase(text, None) == "Asheville North Carolina"


def test_urgent_meena_phrase_extracts_place():
    text = ("URGENT: flood water entered near the hospital in Rampur, "
            "people are trapped on rooftops near the river, tell me affected villages NOW")
    assert _place_phrase(text, None) == "Rampur"


def test_geocode_ranks_exact_city_first(monkeypatch):
    import app.plan as plan

    plan._GEOCODE_CACHE.clear()

    def fake_photon(q):
        return [
            {"label": "Houston Texas Temple, Champion Forest, Texas, United States",
             "lon": -95.5, "lat": 30.0, "source": "photon", "name": "Houston Texas Temple"},
            {"label": "Houston, Texas, United States",
             "lon": -95.37, "lat": 29.76, "source": "photon", "name": "Houston"},
        ]

    monkeypatch.setattr(plan, "_geocode_photon", fake_photon)
    results = plan.geocode("Houston Texas")
    assert results[0]["name"] == "Houston"


def test_simple_place_still_works():
    assert _place_phrase("flood in Rampur last week", None) == "Rampur"
    assert _place_phrase("show me Valencia Spain", None) == "Valencia Spain"
