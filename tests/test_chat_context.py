"""Hijj/Raipur transcript regressions: messy sentences, month dates, context."""

from datetime import date

import app.chat as chat
from app.plan import _parse_windows, _place_phrase


def test_hijj_messy_sentence_phrase_clean():
    text = ("yeah i want to do research regarding that place regarding flood increase "
            "and the place is hijj Al wusta oman")
    assert _place_phrase(text, None).lower() == "hijj al wusta oman"


def test_raipur_month_year_windows():
    before, after = _parse_windows(
        "flood increase in Raipur India this month 2026 march", date(2026, 12, 30))
    assert after == ["2026-03-01", "2026-03-31"]
    assert before[1] == "2026-02-28"


def test_that_place_falls_back_to_history(monkeypatch):
    calls = []

    def fake_resolve(text):
        calls.append(text)
        if "Hijj" not in text:
            raise ValueError("Place not found: 'yeah want research regarding increase'")
        return {"status": "ready",
                "draft": {"place_label": "Hijj, Al Wusta, Oman", "bbox": [57.0, 19.0, 57.1, 19.1],
                          "before_window": ["2024-01-01", "2024-01-07"],
                          "after_window": ["2024-01-08", "2024-01-15"]},
                "candidates": [],
                "preflight": {"ready": True, "optical_ready": True, "sar_ready": True,
                              "optical_before": {"datetime": "2024-01-02T00:00:00Z", "cloud_cover_pct": 5},
                              "optical_after": {"datetime": "2024-01-09T00:00:00Z", "cloud_cover_pct": 5},
                              "sar_relative_orbit": 1}}

    monkeypatch.setattr(chat, "resolve_plan", fake_resolve)
    out = chat.chat_message(
        "yeah i want to do research regarding that place regarding flood increase",
        current_plan=None,
        history=[{"role": "user", "text": "Hijj, Al Wusta, Oman"}])
    assert out["mode"] == "plan"
    assert out["draft"]["place_label"] == "Hijj, Al Wusta, Oman"
    assert any("Hijj" in c for c in calls)
