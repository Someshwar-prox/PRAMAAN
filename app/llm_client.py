"""Provider-configurable chat-completions client (Brick 4).

One OpenAI-compatible call path for all providers:
- Submission: Nebius Token Factory DIRECT (key NEBIUS_API_KEY) --
  required by the hackathon rules (no third-party router for the
  submitted project's inference). When the Nebius key is present it
  is the ONLY provider tried (no silent dev fallback).
- Development (no Nebius key): NVIDIA NIM direct (NVIDIA_API_KEY)
  first; OpenRouter free tier (OPENROUTER_API_KEY) is the fallback,
  used only if NVIDIA fails to generate a response (quota/429/402,
  5xx, timeout, network). (Verified 2026-12-28: NIM text calls work;
  its image path currently returns the same upstream "content safety
  screening unavailable" 503 as OpenRouter, so the engine's
  facts-only fallback remains essential.)

Keys are read from the environment only (see .env handling in
main.py). They are never returned, logged, or included in traces.
"""

from __future__ import annotations

import os
import time

import requests

TIMEOUT_S = 120


def provider_configs() -> list[dict]:
    """Ordered providers to try. Nebius present -> Nebius ONLY."""
    nebius_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if nebius_key:
        return [{
            "provider": "nebius-token-factory",
            "base_url": os.environ.get(
                "LLM_BASE_URL", "https://api.tokenfactory.nebius.com/v1"),
            "model": os.environ.get("LLM_MODEL", "nvidia/Nemotron-3.5-Super-VL"),
            "api_key": nebius_key,
        }]
    configs = []
    nv_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if nv_key:
        configs.append({
            "provider": "nvidia-dev",
            "base_url": os.environ.get(
                "LLM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            "model": os.environ.get(
                "LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
            "api_key": nv_key,
        })
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if or_key:
        configs.append({
            "provider": "openrouter-dev",
            "base_url": os.environ.get(
                "LLM_BASE_URL", "https://openrouter.ai/api/v1"),
            "model": os.environ.get(
                "LLM_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
            "api_key": or_key,
        })
    return configs


def provider_config() -> dict | None:
    """First-choice provider (back-compat helper), or None if unconfigured."""
    configs = provider_configs()
    return configs[0] if configs else None


def chat_completion(messages: list[dict], config: dict) -> tuple[str, dict, float]:
    """Return (answer_text, usage_dict, elapsed_seconds). Raises RuntimeError."""
    payload = {
        "model": config["model"],
        "messages": messages,
        "temperature": 0.2,
        # Nemotron VL is a reasoning model: much of the output budget is
        # spent on reasoning tokens before any answer text. 600 was
        # exhausted by reasoning alone (empty content) in testing.
        "max_tokens": 4096,
    }
    headers = {
        "Authorization": f"Bearer {config['api_key']}",
        "Content-Type": "application/json",
        "X-Title": "Pramaan",
    }
    start = time.time()
    try:
        resp = requests.post(
            f"{config['base_url'].rstrip('/')}/chat/completions",
            headers=headers, json=payload, timeout=TIMEOUT_S)
    except requests.RequestException as exc:
        raise RuntimeError(f"AI provider unreachable: {exc}") from exc
    elapsed = round(time.time() - start, 2)
    if resp.status_code != 200:
        detail = resp.text[:300]
        try:  # keep only the provider's error message, never its metadata
            detail = resp.json().get("error", {}).get("message", detail)
        except Exception:
            pass
        raise RuntimeError(
            f"AI provider returned HTTP {resp.status_code}: {detail}")
    data = resp.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected AI response shape: {str(data)[:300]}") from exc
    if isinstance(content, list):  # some providers return content parts
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content)
    return str(content).strip(), data.get("usage", {}) or {}, elapsed
