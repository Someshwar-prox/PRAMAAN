"""Vision-ready critic payload (Task 6).

Builds a 3-panel composite for the vision model: Before RGB | After RGB
| colour-coded evidence map. Controlled by PRAMAAN_VISION_MODE:
- auto (default): attempt vision; on provider 503/screening errors the
  engine auto-retries facts-only and discloses it in the trace.
- on:  always attempt vision (same fallback).
- off: never send images; facts-only answering.

Zero code change is needed when switching to Nebius Token Factory:
the same payload is sent to whichever provider is configured. If a
Nebius key is present it is the ONLY provider (see llm_client).
"""

from __future__ import annotations

import io
import os
from pathlib import Path

from PIL import Image

from app.masks import render_overlay
from app.preview import render_preview
from app.sar_fusion import render_fusion_overlay

PANEL = 512


def vision_mode() -> str:
    mode = os.environ.get("PRAMAAN_VISION_MODE", "auto").strip().lower()
    return mode if mode in ("auto", "on", "off") else "auto"


def vision_enabled() -> bool:
    return vision_mode() != "off"


def _panel(png_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    img.thumbnail((PANEL, PANEL))
    canvas = Image.new("RGB", (PANEL, PANEL), (16, 18, 20))
    canvas.paste(img, ((PANEL - img.width) // 2, (PANEL - img.height) // 2))
    return canvas


def build_critic_payload(s2_before: Path, s2_after: Path,
                         sar_before: Path | None, sar_after: Path | None) -> bytes:
    """Side-by-side Before | After | Evidence composite as JPEG bytes."""
    before = _panel(render_preview(s2_before, max_side=PANEL))
    after = _panel(render_preview(s2_after, max_side=PANEL))
    if sar_before is not None and sar_after is not None:
        evidence = _panel(render_fusion_overlay(s2_before, s2_after, sar_before, sar_after,
                                                 max_side=PANEL))
    else:
        evidence = _panel(render_overlay(s2_before, s2_after, max_side=PANEL))
    composite = Image.new("RGB", (PANEL * 3, PANEL), (16, 18, 20))
    composite.paste(before, (0, 0))
    composite.paste(after, (PANEL, 0))
    composite.paste(evidence, (PANEL * 2, 0))
    buf = io.BytesIO()
    composite.save(buf, format="JPEG", quality=82)
    return buf.getvalue()
