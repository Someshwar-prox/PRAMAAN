"""Fix 4 (remaining flaws): per-scene SAR rescue calibration."""

import numpy as np

from app.sar_fusion import calibrate_sar_rule


def test_calibration_rescues_when_fixed_rule_fails():
    # Water: vv 52 -> 48 (drop -4, after=48 fails fixed <41). Land: 50 -> 49.
    vv_b = np.full((40, 40), 50.0)
    vv_a = np.full((40, 40), 49.0)
    vv_b[:20, :] = 52.0
    vv_a[:20, :] = 48.0
    gain = np.zeros((40, 40), bool)
    gain[:20, :] = True
    out = calibrate_sar_rule(vv_b, vv_a, np.ones_like(gain), gain,
                             np.ones_like(gain))
    assert out["source"] == "per_scene_calibrated_on_clear_pixels"
    assert out["after_vv_db_below"] >= 50.0 or out["after_vv_db_below"] > 41.0
    assert out["calibrated_f1_sample"] >= 0.4
    assert out["fixed_f1_sample"] < 0.2


def test_calibration_keeps_fixed_when_it_works():
    # Water: 45 -> 30 (passes fixed rule). Land: 45 -> 44.
    vv_b = np.full((40, 40), 45.0)
    vv_a = np.full((40, 40), 44.0)
    vv_a[:20, :] = 30.0
    gain = np.zeros((40, 40), bool)
    gain[:20, :] = True
    out = calibrate_sar_rule(vv_b, vv_a, np.ones_like(gain), gain,
                             np.ones_like(gain))
    assert out["source"] == "fixed_valencia_rule"
    assert out["after_vv_db_below"] == 41.0


def test_calibration_inconclusive_without_positives():
    vv = np.full((20, 20), 40.0)
    gain = np.zeros((20, 20), bool)
    out = calibrate_sar_rule(vv, vv, np.ones_like(gain), gain, np.ones_like(gain))
    assert out["source"] == "fixed_valencia_rule"
    assert out["sample_positives"] == 0
