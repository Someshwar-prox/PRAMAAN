"""Bundled Valencia baseline regression invariants (must never drift silently)."""

from pathlib import Path

import pytest

from app.masks import compute_masks
from app.sar_fusion import compute_fusion

DATA = Path(__file__).resolve().parent.parent / "data" / "valencia"
BEFORE = DATA / "before_20241026.tif"
AFTER = DATA / "after_20241031.tif"
SAR_BEFORE = DATA / "sar_before_20241020.tif"
SAR_AFTER = DATA / "sar_after_20241101.tif"


@pytest.fixture(scope="module")
def masks():
    if not BEFORE.exists():
        pytest.skip("bundled Valencia data missing")
    return compute_masks(BEFORE, AFTER)


def test_valencia_optical_baseline(masks):
    assert masks["clear_fraction"] == pytest.approx(0.256, abs=0.005)
    assert masks["primary"]["gain_km2"] == pytest.approx(3.597, abs=0.01)


def test_valencia_sar_baseline():
    if not SAR_BEFORE.exists():
        pytest.skip("bundled Valencia SAR data missing")
    fusion = compute_fusion(BEFORE, AFTER, SAR_BEFORE, SAR_AFTER)
    assert fusion["areas_km2"]["sar_candidate_under_cloud"] == pytest.approx(14.537, abs=0.05)
    assert fusion["sar_validation_on_clear"]["f1"] == pytest.approx(0.483, abs=0.01)
