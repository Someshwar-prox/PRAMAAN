"""Manual-test regression: natural phrasing must not pollute geocode queries."""

from app.plan import _place_phrase


def test_asheville_sentence_phrase_clean():
    text = ("Where did the floodwater spread near Asheville, North Carolina "
            "between 2024-09-25 and 2024-09-28?")
    assert _place_phrase(text, None) == "Asheville North Carolina"


def test_simple_place_still_works():
    assert _place_phrase("flood in Rampur last week", None) == "Rampur"
    assert _place_phrase("show me Valencia Spain", None) == "Valencia Spain"
