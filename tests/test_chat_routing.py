"""Manual-test regressions: definitional questions, thanks, Hinglish phrases."""

import app.chat as chat
from app.plan import _place_phrase


def _fake_general(monkeypatch):
    monkeypatch.setattr(chat, "provider_configs", lambda: [{"provider": "t", "model": "m"}])
    monkeypatch.setattr(chat, "chat_completion",
                        lambda msgs, cfg: ("NDWI is a water index comparing green and NIR bands.", {}, 0.1))


def test_general_prompt_enforces_brevity(monkeypatch):
    captured = {}

    def fake_chat(messages, cfg):
        captured["system"] = messages[0]["content"]
        return "Paris.", {}, 0.1

    monkeypatch.setattr(chat, "provider_configs", lambda: [{"provider": "t", "model": "m"}])
    monkeypatch.setattr(chat, "chat_completion", fake_chat)
    chat.chat_message("What is the capital of France?")
    assert "ONE short sentence" in captured["system"]
    assert "Never pad" in captured["system"]


def test_definitional_ndwi_question_goes_general(monkeypatch):
    _fake_general(monkeypatch)
    out = chat.chat_message("What is NDWI and how does it detect water?")
    assert out["mode"] == "general"
    assert "NDWI" in out["reply"]


def test_measurement_intent_still_routes_to_plan(monkeypatch):
    # No network: stub the resolver; assert routing reaches plan branch.
    def fake_resolve(text):
        return {"status": "ready",
                "draft": {"place_label": "Rampur", "bbox": [0, 0, 1, 1],
                          "before_window": ["2024-01-01", "2024-01-07"],
                          "after_window": ["2024-01-08", "2024-01-15"]},
                "candidates": [],
                "preflight": {"ready": True, "optical_ready": True, "sar_ready": True,
                              "optical_before": {"datetime": "2024-01-02T00:00:00Z", "cloud_cover_pct": 5},
                              "optical_after": {"datetime": "2024-01-09T00:00:00Z", "cloud_cover_pct": 5},
                              "sar_relative_orbit": 1}}

    monkeypatch.setattr(chat, "resolve_plan", fake_resolve)
    out = chat.chat_message("What is the flood extent in Rampur?")
    assert out["mode"] == "plan"


def test_thanks_is_general(monkeypatch):
    _fake_general(monkeypatch)
    out = chat.chat_message("thanks, bye!")
    assert out["mode"] == "general"


def test_hinglish_phrase_extracts_place():
    assert _place_phrase("Rampur me flood ki taaza khabar kya hai", None) == "Rampur"
