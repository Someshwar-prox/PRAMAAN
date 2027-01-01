"""Brick 3: honest optical+SAR evidence fusion (candidate layer).

Design (decided after the Tier-1 spike, see project notes):
- Optical (Brick 2 NDWI) decides where the sky is clear on both dates.
- SAR decides NOTHING silently: under optical cloud it contributes a
  labelled *candidate* new-water class, never merged into an optical
  number. Areas are always split by evidence source.
- SAR candidate rule (best method found in the spike on this pair):
  smoothed VV relative-dB after < 41 AND VV drop (after-before) < -2 dB.
  Thresholds are in uncalibrated relative dB for THIS data pipeline
  (10*log10 of smoothed DN^2); they do not transfer to other scenes
  or calibrations without recalibration. The spike measured this
  rule against optical water-gain on clear pixels at
  precision ~0.45 / recall ~0.52 / F1 ~0.48 -- moderate agreement,
  printed beside the map, not hidden.
- Disagreement is a first-class output: where optical (clear) and SAR
  candidate disagree, both classes are shown distinctly.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from scipy.ndimage import uniform_filter

from app.masks import PRIMARY_THRESHOLD, compute_masks

SAR_AFTER_DB_MAX = 41.0
SAR_DROP_DB = -2.0


def _sar_db(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (VV, VH) smoothed relative dB arrays from a 2-band SAR file."""
    with rasterio.open(path) as src:
        if src.count < 2:
            raise ValueError(
                f"{path.name}: needs SAR files with 2 bands "
                f"(VV, VH); this file has {src.count}.")
        vv = src.read(1).astype(np.float32)
        vh = src.read(2).astype(np.float32)
    out = []
    for dn in (vv, vh):
        inten = uniform_filter(np.nan_to_num(dn) ** 2, size=5, mode="nearest")
        db = np.full(inten.shape, np.nan, dtype=np.float64)
        np.log10(inten, out=db, where=inten > 0)
        out.append(10 * db)
    return out[0], out[1]


def _f1_of(pred: np.ndarray, truth: np.ndarray) -> float:
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def calibrate_sar_rule(vv_b: np.ndarray, vv_a: np.ndarray, clear: np.ndarray,
                       opt_gain: np.ndarray, valid: np.ndarray) -> dict:
    """Per-scene rescue calibration (research: Otsu/local per-scene thresholds).

    Fit (after_max, drop) on a sample of optical-clear pixels maximising F1
    vs optical gain. The fixed Valencia rule is adopted *only* when it
    demonstrably fails locally (sample F1 < 0.2) and the fitted rule is
    both good (>= 0.4) and clearly better (>= fixed + 0.15); otherwise the
    fixed rule stands — Valencia baseline numbers are bit-identical.
    With <100 optical-positive sample pixels, calibration is inconclusive.
    """
    drop = vv_a - vv_b
    fixed_pred_full = valid & (vv_a < SAR_AFTER_DB_MAX) & (drop < SAR_DROP_DB)
    idx = np.flatnonzero((clear & valid).ravel())
    if idx.size > 200_000:  # systematic subsample for speed
        idx = idx[:: int(np.ceil(idx.size / 200_000))]
    if idx.size == 0:
        return {"source": "fixed_valencia_rule", "after_vv_db_below": SAR_AFTER_DB_MAX,
                "vv_drop_below_db": SAR_DROP_DB, "fixed_f1_sample": 0.0,
                "calibrated_f1_sample": None, "sample_positives": 0}
    va = vv_a.ravel()[idx]
    dr = drop.ravel()[idx]
    truth = opt_gain.ravel()[idx]
    positives = int(truth.sum())
    fixed_f1 = _f1_of((va < SAR_AFTER_DB_MAX) & (dr < SAR_DROP_DB), truth)
    best = (fixed_f1, SAR_AFTER_DB_MAX, SAR_DROP_DB)
    if positives >= 100:
        for after_max in (35.0, 37.0, 39.0, 41.0, 43.0, 45.0, 47.0, 50.0):
            for drop_thr in (-1.0, -2.0, -3.0, -4.0, -5.0, -6.0):
                f1 = _f1_of((va < after_max) & (dr < drop_thr), truth)
                if f1 > best[0]:
                    best = (f1, after_max, drop_thr)
    adopt = (positives >= 100 and fixed_f1 < 0.2 and best[0] >= 0.4
             and best[0] >= fixed_f1 + 0.15)
    if adopt:
        return {"source": "per_scene_calibrated_on_clear_pixels",
                "after_vv_db_below": best[1], "vv_drop_below_db": best[2],
                "fixed_f1_sample": round(fixed_f1, 3),
                "calibrated_f1_sample": round(best[0], 3),
                "sample_positives": positives,
                "fixed_pred_full": fixed_pred_full}
    return {"source": "fixed_valencia_rule", "after_vv_db_below": SAR_AFTER_DB_MAX,
            "vv_drop_below_db": SAR_DROP_DB,
            "fixed_f1_sample": round(fixed_f1, 3),
            "calibrated_f1_sample": round(best[0], 3) if positives >= 100 else None,
            "sample_positives": positives,
            "fixed_pred_full": fixed_pred_full}


def compute_fusion(s2_before: Path, s2_after: Path,
                   sar_before: Path, sar_after: Path) -> dict:
    optical = compute_masks(s2_before, s2_after)
    om = optical.pop("_masks")
    px_m2 = optical["pixel_area_m2"]

    vv_b, _vh_b = _sar_db(sar_before)
    vv_a, _vh_a = _sar_db(sar_after)
    if vv_b.shape != vv_a.shape or vv_b.shape != om["clear"].shape:
        raise ValueError(
            f"Grid mismatch (optical {om['clear'].shape}, SAR before "
            f"{vv_b.shape}, SAR after {vv_a.shape}); all inputs must "
            f"share the Sentinel-2 grid for fusion.")
    valid_sar = np.isfinite(vv_b) & np.isfinite(vv_a)

    clear = om["clear"]
    cloud = om["cloud_either"]
    opt_gain = om["gain"]
    opt_persistent = om["persistent"]

    # Per-scene rescue calibration: fixed rule unless it demonstrably fails.
    calib = calibrate_sar_rule(vv_b, vv_a, clear, opt_gain, valid_sar)
    sar_gain = (valid_sar & (vv_a < calib["after_vv_db_below"])
                & ((vv_a - vv_b) < calib["vv_drop_below_db"]))

    def km2(mask: np.ndarray) -> float:
        return round(float(mask.sum()) * px_m2 / 1e6, 3)

    # Validation of the SAR rule where optical can check it (clear pixels).
    tp = int((sar_gain & opt_gain & clear).sum())
    fp = int((sar_gain & ~opt_gain & clear).sum())
    fn = int((~sar_gain & opt_gain & clear).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    classes = {
        "sar_candidate_under_cloud": sar_gain & cloud,
        "both_agree_gain": sar_gain & opt_gain & clear,
        "optical_only_gain": ~sar_gain & opt_gain & clear,
        "sar_only_clear_gain": sar_gain & ~opt_gain & clear,
        "persistent_water": opt_persistent & clear,
        "cloud_no_candidate": cloud & ~sar_gain,
    }
    stats = {
        "optical": {k: optical[k] for k in
                    ("primary_threshold", "clear_fraction",
                     "cloud_excluded_before_pct", "cloud_excluded_after_pct",
                     "primary")},
        "sar_rule": {
            "after_vv_db_below": calib["after_vv_db_below"],
            "vv_drop_below_db": calib["vv_drop_below_db"],
            "source": calib["source"],
            "fixed_rule_f1_sample": calib.get("fixed_f1_sample"),
            "calibrated_f1_sample": calib.get("calibrated_f1_sample"),
            "calibration_sample_positives": calib.get("sample_positives"),
            "note": "Relative (uncalibrated) dB for this data pipeline. "
                    "Fixed Valencia rule kept unless it demonstrably fails on "
                    "this scene's clear pixels and a per-scene fitted rule "
                    "is clearly better (rescue calibration).",
        },
        "sar_validation_on_clear": {
            "basis": "SAR candidate vs optical NDWI gain, pixels clear on both optical dates",
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        },
        "areas_km2": {name: km2(m) for name, m in classes.items()},
        "limitation": (
            "SAR figures are CANDIDATE new water, not measured flood "
            "extent. On clear pixels this SAR rule agreed with optical "
            "gain only moderately (see sar_validation_on_clear). "
            "Optical figures remain clear-sky estimates only."),
        "_classes": classes,
        "_valid_sar": valid_sar,
    }
    return stats


def render_fusion_overlay(s2_before: Path, s2_after: Path,
                          sar_before: Path, sar_after: Path,
                          max_side: int = 768) -> bytes:
    stats = compute_fusion(s2_before, s2_after, sar_before, sar_after)
    classes = stats.pop("_classes")
    stats.pop("_valid_sar", None)
    with rasterio.open(s2_after) as src:
        scale = min(1.0, max_side / max(src.width, src.height))
        out_w = max(1, int(src.width * scale))
        out_h = max(1, int(src.height * scale))
        chans = []
        for i in (1, 2, 3):
            band = src.read(i, out_shape=(out_h, out_w),
                            resampling=Resampling.average)
            chans.append(np.clip(band.astype(np.float32) / 3500.0, 0, 1) * 255)
    img = np.dstack(chans).astype(np.float32) * 0.55

    def decimate(m: np.ndarray) -> np.ndarray:
        im = Image.fromarray(m.astype(np.uint8) * 255)
        return np.asarray(im.resize((out_w, out_h), Image.NEAREST)) > 0

    cloud = decimate(classes["cloud_no_candidate"])
    img[cloud] = img[cloud] * 0.35 + np.array([205.0, 205.0, 200.0]) * 0.65
    persistent = decimate(classes["persistent_water"])
    img[persistent] = [0, 150, 200]
    sar_clear = decimate(classes["sar_only_clear_gain"])
    img[sar_clear] = [255, 145, 0]  # Amber: SAR candidate
    optical_only = decimate(classes["optical_only_gain"])
    img[optical_only] = [120, 230, 255]  # pale cyan: optical only
    agree = decimate(classes["both_agree_gain"])
    img[agree] = [0, 229, 255]  # Electric Cyan: optical confirmed
    under_cloud = decimate(classes["sar_candidate_under_cloud"])
    img[under_cloud] = [255, 145, 0]  # Amber: SAR candidate under cloud

    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()
