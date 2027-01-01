"""Per-pixel likelihood classes (Engine V3.3, GFM-inspired).

Partition precedence (disjoint, sums to the AOI):
  permanent_water > terrain_excluded > confirmed_optical > likely_sar
  > possible_sar > cloud_no_evidence / dry_clear.

- confirmed_optical: NDWI gain on SCL-clear pixels.
- likely_sar: SAR candidate under cloud with plausible terrain prior
  (not relief-high).
- possible_sar: SAR signal with weak prior (relief-high) or SAR-only
  signal on clear pixels that optical contradicts.
Advisories flag scene-level trust problems instead of hiding them.
Legacy headline numbers (optical gain, SAR candidate) are untouched;
classes are additional, auditable facts.

Coherence detector (V3.4 spike, 2026-12-31): NO-GO for now.
Planetary Computer Sentinel-1 RTC/GRD carry intensity only (vv/vh);
interferometric coherence needs SLC phase + precise co-registration,
which this stack does not have. Deferred until an SLC source and
co-registration budget exist — labelled unavailable, never faked.
"""

from __future__ import annotations

import numpy as np


def compute_classes(optical_masks: dict, sar_classes: dict | None,
                    pixel_area_m2: float, reference_water: np.ndarray | None = None,
                    high_slope: np.ndarray | None = None,
                    relief_high: np.ndarray | None = None,
                    sar_validation: dict | None = None,
                    clear_fraction: float | None = None,
                    optical_gain_km2: float | None = None,
                    reference_source: str = "persistent_water_before_scene") -> dict:
    gain = optical_masks["gain"]
    clear = optical_masks["clear"]
    cloud = optical_masks["cloud_either"]
    persistent = optical_masks["persistent"]
    shape = gain.shape
    total_px = gain.size

    def km2(mask: np.ndarray) -> float:
        return round(float(mask.sum()) * pixel_area_m2 / 1e6, 3)

    perm = (reference_water if reference_water is not None else persistent) & np.ones(shape, bool)
    terr = (high_slope if high_slope is not None else np.zeros(shape, bool)) & ~perm
    relief_hi = relief_high if relief_high is not None else np.zeros(shape, bool)

    remaining = np.ones(shape, bool)
    classes: dict[str, np.ndarray] = {}

    def take(name: str, mask: np.ndarray) -> None:
        nonlocal remaining
        m = mask & remaining
        classes[name] = m
        remaining = remaining & ~m

    take("permanent_water", perm)
    take("terrain_excluded", terr)
    take("confirmed_optical", gain & clear)
    if sar_classes is not None:
        cand_cloud = sar_classes["sar_candidate_under_cloud"]
        take("likely_sar", cand_cloud & ~relief_hi)
        take("possible_sar", (cand_cloud & relief_hi) | sar_classes["sar_only_clear_gain"])
    else:
        classes["likely_sar"] = np.zeros(shape, bool)
        classes["possible_sar"] = np.zeros(shape, bool)
    take("cloud_no_evidence", cloud)
    # Everything left is clear and dry (optical saw no water, SAR no candidate).
    classes["dry_clear"] = remaining

    advisories: list[dict] = []
    v = sar_validation or {}
    if sar_classes is not None and clear_fraction is not None and clear_fraction < 0.10:
        advisories.append({"code": "weak_sar_calibration",
                           "detail": f"Optical-clear fraction {clear_fraction:.1%} is too small to "
                                     "validate the SAR detector locally on this scene."})
    if sar_classes is not None and optical_gain_km2 is not None and optical_gain_km2 < 0.05:
        # Degenerate validation: precision/recall are 0/undefined when there
        # is essentially no optical new water to validate against (both US
        # manual tests hit this). That is inconclusive, not disagreement.
        advisories.append({"code": "validation_inconclusive",
                           "detail": f"Optical new water is only {optical_gain_km2} km2, too little "
                                     "to validate the SAR detector locally on this scene; "
                                     "SAR classes are uncalibrated estimates here."})
    elif sar_classes is not None and v.get("precision") is not None and v["precision"] < 0.35:
        advisories.append({"code": "detector_disagreement",
                           "detail": f"SAR detector precision on clear pixels is {v['precision']} "
                                     "(detectors disagree often here); treat SAR classes as estimates."})
    if sar_classes is None:
        advisories.append({"code": "sar_unavailable",
                           "detail": "No SAR pair in this run; cloudy areas are unmeasured."})
    if clear_fraction is not None and clear_fraction < 0.25:
        advisories.append({"code": "optical_thin_clear",
                           "detail": f"Only {clear_fraction:.1%} of the AOI was clear on both dates; "
                                     "the optical headline rests on that fraction."})

    class_km2 = {name: km2(m) for name, m in classes.items()}
    return {
        "classes_km2": class_km2,
        "total_km2_partitioned": round(sum(class_km2.values()), 3),
        "aoi_km2": round(total_px * pixel_area_m2 / 1e6, 3),
        "reference_water_source": reference_source,
        "reference_water_threshold_note": (
            "JRC-GSW occurrence >= 80%" if reference_source == "jrc-gsw-occurrence>=80"
            else "persistent water in the before scene (reference-water service unavailable)"),
        "calibration": {
            "sar_precision_on_clear": v.get("precision"),
            "sar_recall_on_clear": v.get("recall"),
            "sar_f1_on_clear": v.get("f1"),
            "clear_fraction_both_dates": clear_fraction,
        },
        "advisories": advisories,
        "method": "Per-pixel evidence classes by precedence: permanent water > "
                  "terrain excluded > optical-confirmed > SAR-likely > SAR-possible "
                  "> cloud-no-evidence / dry-clear. Legacy headline numbers unchanged.",
    }
