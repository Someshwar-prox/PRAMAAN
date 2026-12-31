"""Fix 4: provider precedence (Nebius present -> Nebius ONLY)."""

from app.llm_client import provider_config, provider_configs

KEYS = ("NEBIUS_API_KEY", "NVIDIA_API_KEY", "OPENROUTER_API_KEY",
        "LLM_BASE_URL", "LLM_MODEL")


def _clear(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)


def test_nebius_only_when_key_present(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", "test-nebius-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nv-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    configs = provider_configs()
    assert [c["provider"] for c in configs] == ["nebius-token-factory"]
    assert configs[0]["base_url"] == "https://api.tokenfactory.nebius.com/v1"
    assert provider_config()["provider"] == "nebius-token-factory"


def test_dev_order_nvidia_then_openrouter(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nv-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    assert [c["provider"] for c in provider_configs()] == ["nvidia-dev", "openrouter-dev"]


def test_no_keys_no_providers(monkeypatch):
    _clear(monkeypatch)
    assert provider_configs() == []
    assert provider_config() is None


def test_blank_nebius_falls_through_to_dev(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", "   ")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    assert [c["provider"] for c in provider_configs()] == ["openrouter-dev"]
