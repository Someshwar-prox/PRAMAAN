"""Task 6: vision hook modes, critic payload, benchmark harness."""

import importlib.util
import io
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "valencia"
B, A = DATA / "before_20241026.tif", DATA / "after_20241031.tif"
SB, SA = DATA / "sar_before_20241020.tif", DATA / "sar_after_20241101.tif"


def _load_benchmark():
    spec = importlib.util.spec_from_file_location(
        "eval_benchmark", ROOT / "scripts" / "eval_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_benchmark_verifier_adversarial():
    bench = _load_benchmark()
    result = bench.check_verifier_adversarial()
    assert result["passed"], result["failures"]


def test_benchmark_valencia_regression():
    if not B.exists():
        pytest.skip("bundled data missing")
    bench = _load_benchmark()
    result = bench.check_valencia()
    assert result["passed"], result["failures"]


def test_critic_payload_three_panels():
    if not B.exists():
        pytest.skip("bundled data missing")
    from app.vision import build_critic_payload

    jpg = build_critic_payload(B, A, SB, SA)
    img = Image.open(io.BytesIO(jpg))
    assert img.size == (1536, 512)


def test_vision_mode_off_sends_no_image(monkeypatch):
    from app import engine

    monkeypatch.setenv("PRAMAAN_VISION_MODE", "off")
    cfg = {"provider": "test", "model": "m", "base_url": "x", "api_key": "k"}
    monkeypatch.setattr(engine, "provider_configs", lambda: [cfg])
    captured = {}

    def fake_chat(messages, config):
        captured["messages"] = messages
        return "Gain 3.597 km2", {"total_tokens": 10}, 0.1

    monkeypatch.setattr(engine, "chat_completion", fake_chat)
    facts = {"optical": {"primary_gain_km2": 3.597, "clear_fraction_both_dates": 0.2564},
             "sar": {"available": False}, "intent": "flood_water",
             "footprint_lonlat": [0, 0, 1, 1], "missing_capabilities": [], "tools_run": []}
    trace: list[str] = []
    out = engine.ask("q?", facts, trace, B, A, None, None)
    content = captured["messages"][1]["content"]
    assert all(part.get("type") != "image_url" for part in content)
    assert any("PRAMAAN_VISION_MODE=off" in t for t in trace)
    assert out["answer"] == "Gain 3.597 km2"


def test_vision_mode_on_sends_image(monkeypatch):
    if not B.exists():
        pytest.skip("bundled data missing")
    from app import engine

    monkeypatch.setenv("PRAMAAN_VISION_MODE", "on")
    cfg = {"provider": "test", "model": "m", "base_url": "x", "api_key": "k"}
    monkeypatch.setattr(engine, "provider_configs", lambda: [cfg])
    captured = {}

    def fake_chat(messages, config):
        captured["messages"] = messages
        return "Gain 3.597 km2", {"total_tokens": 10}, 0.1

    monkeypatch.setattr(engine, "chat_completion", fake_chat)
    facts = {"optical": {"primary_gain_km2": 3.597, "clear_fraction_both_dates": 0.2564},
             "sar": {"available": False}, "intent": "flood_water",
             "footprint_lonlat": [0, 0, 1, 1], "missing_capabilities": [], "tools_run": []}
    engine.ask("q?", facts, [], B, A, None, None)
    content = captured["messages"][1]["content"]
    assert any(part.get("type") == "image_url" for part in content)


def test_dockerfile_and_license_present():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "uvicorn app.main:app" in dockerfile
    assert (ROOT / ".dockerignore").exists()
    assert "MIT License" in (ROOT / "LICENSE").read_text()
    assert "eval_benchmark" in (ROOT / "README.md").read_text()
