"""V3.3: per-pixel likelihood classes + advisories."""

from pathlib import Path

import numpy as np

from app.likelihood import compute_classes

DATA = Path(__file__).resolve().parent.parent / "data" / "valencia"
B, A = DATA / "before_20241026.tif", DATA / "after_20241031.tif"
SB, SA = DATA / "sar_before_20241020.tif", DATA / "sar_after_20241101.tif"


def _synthetic():
    shape = (4, 4)
    gain = np.zeros(shape, bool); gain[0, 0] = True
    clear = np.ones(shape, bool); clear[2:, :] = False
    cloud = ~clear
    persistent = np.zeros(shape, bool); persistent[0, 1] = True
    masks = {"gain": gain, "clear": clear, "cloud_either": cloud, "persistent": persistent}
    sar = {k: np.zeros(shape, bool) for k in
           ("sar_candidate_under_cloud", "sar_only_clear_gain", "both_agree_gain",
            "optical_only_gain", "persistent_water", "cloud_no_candidate")}
    sar["sar_candidate_under_cloud"][2, 1] = True   # cloudy -> likely
    sar["sar_candidate_under_cloud"][2, 2] = True   # cloudy + relief-high -> possible
    sar["sar_only_clear_gain"][1, 1] = True         # clear, optical contradicts -> possible
    relief_high = np.zeros(shape, bool); relief_high[2, 2] = True
    high_slope = np.zeros(shape, bool); high_slope[3, 3] = True
    return masks, sar, relief_high, high_slope


def test_partition_precedence_and_sum():
    masks, sar, relief_high, high_slope = _synthetic()
    out = compute_classes(masks, sar, 100.0, high_slope=high_slope,
                          relief_high=relief_high,
                          sar_validation={"precision": 0.45, "recall": 0.5, "f1": 0.47},
                          clear_fraction=0.5)
    c = out["classes_km2"]
    px = lambda n: round(n * 100 / 1e6, 3)  # noqa: E731
    assert c["permanent_water"] == px(1)
    assert c["terrain_excluded"] == px(1)
    assert c["confirmed_optical"] == px(1)
    assert c["likely_sar"] == px(1)
    assert c["possible_sar"] == px(2)  # relief-high candidate + clear SAR-only
    assert abs(out["total_km2_partitioned"] - out["aoi_km2"]) < 1e-9


def test_advisories():
    masks, sar, relief_high, high_slope = _synthetic()
    out = compute_classes(masks, sar, 100.0, relief_high=relief_high,
                          sar_validation={"precision": 0.2, "recall": 0.5, "f1": 0.28},
                          optical_gain_km2=3.597,
                          clear_fraction=0.05)
    codes = [a["code"] for a in out["advisories"]]
    assert "weak_sar_calibration" in codes
    assert "detector_disagreement" in codes
    assert "optical_thin_clear" in codes
    out2 = compute_classes(masks, None, 100.0, clear_fraction=0.9)
    assert "sar_unavailable" in [a["code"] for a in out2["advisories"]]
    assert out2["classes_km2"]["likely_sar"] == 0.0
    # Degenerate validation (optical gain ~0, both US manual tests):
    # inconclusive, NOT detector disagreement.
    out3 = compute_classes(masks, sar, 100.0,
                           sar_validation={"precision": 0.0, "recall": 0.0, "f1": 0.0},
                           optical_gain_km2=0.001, clear_fraction=0.5)
    codes3 = [a["code"] for a in out3["advisories"]]
    assert "validation_inconclusive" in codes3
    assert "detector_disagreement" not in codes3


def test_concurrent_jobs_stress(monkeypatch, tmp_path):
    """Pressure: 4 jobs through a 2-worker pool all complete correctly."""
    import time

    from app import jobs

    monkeypatch.setattr(jobs, "FETCH_ROOT", tmp_path)

    def slow_fetch(payload, job_dir):
        time.sleep(0.3)
        job_dir.mkdir(parents=True, exist_ok=True)
        for name in ("optical_before.tif", "optical_after.tif"):
            (job_dir / name).write_bytes(b"fake")
        return {}

    monkeypatch.setattr(jobs, "autofetch_job", slow_fetch)
    monkeypatch.setattr(jobs, "analyse_pair",
                        lambda *a, **k: {"pair_checks": [{"name": "x", "status": "pass", "detail": "ok"}]})
    monkeypatch.setattr(jobs, "build_facts", lambda *a, **k: ({"intent": "flood_water"}, []))
    monkeypatch.setattr(jobs, "engine_ask",
                        lambda *a, **k: {"answer": "ok", "verifier": {"passed": True, "checked": 0},
                                         "answer_source": "model", "provider": "t", "model": "m"})
    payload = {"bbox": [0, 0, 0.1, 0.1], "before_start": "2024-01-01", "before_end": "2024-01-02",
               "after_start": "2024-01-03", "after_end": "2024-01-04"}
    ids = [jobs.submit_job(dict(payload)) for _ in range(4)]
    deadline = time.time() + 20
    while time.time() < deadline:
        if all(jobs.get_job(i).status in ("done", "error", "cancelled") for i in ids):
            break
        time.sleep(0.05)
    assert [jobs.get_job(i).status for i in ids] == ["done"] * 4


def test_build_facts_likelihood_valencia(monkeypatch):
    if not B.exists():
        return
    monkeypatch.setenv("PRAMAAN_DEM", "off")
    monkeypatch.setenv("PRAMAAN_VECTOR", "off")
    from app.engine import build_facts

    facts, _trace = build_facts("Where did the floodwater spread?", B, A, SB, SA)
    lk = facts["likelihood"]
    assert abs(lk["total_km2_partitioned"] - lk["aoi_km2"]) < 0.5
    # DEM off -> terrain_excluded 0, reference = persistent proxy;
    # confirmed == legacy optical gain, likely == legacy SAR candidate.
    assert lk["classes_km2"]["confirmed_optical"] == 3.597
    assert lk["classes_km2"]["likely_sar"] == 14.537
    assert lk["reference_water_source"] == "persistent_water_before_scene"
    codes = [a["code"] for a in lk["advisories"]]
    assert "optical_thin_clear" not in codes  # Valencia clear fraction 0.2564 > 0.25 threshold
