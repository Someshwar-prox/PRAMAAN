"""Availability matrix + measurement mode (Engine V3.1).

GFM-inspired: decide the measurement plan from what sensors actually
have for this place/window, instead of a fixed recipe. Modes:
- fused: optical + SAR both usable
- optical_only: optical usable, SAR unavailable (fetch still proceeds)
- sar_only: reserved (fetch currently needs an optical grid; reported
  honestly as insufficient until a SAR-only grid path exists)
- insufficient: nothing usable / AOI over cap
"""

from __future__ import annotations


def assess_mode(optical_ready: bool, sar_ready: bool, within_limits: bool = True) -> str:
    if not within_limits:
        return "insufficient"
    if optical_ready and sar_ready:
        return "fused"
    if optical_ready:
        return "optical_only"
    if sar_ready:
        return "sar_only"
    return "insufficient"


def availability_block(optical_ready: bool, sar_ready: bool,
                       dem: str = "unknown", vector: str = "unknown",
                       within_limits: bool = True) -> dict:
    return {
        "optical": "ok" if optical_ready else "none",
        "sar": "ok" if sar_ready else "none",
        "dem": dem,
        "vector": vector,
        "mode": assess_mode(optical_ready, sar_ready, within_limits),
    }
