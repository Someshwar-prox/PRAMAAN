"""Fix 5: event-proximate after-scene preference."""

from app.autofetch import select_optical_pair

BBOX = [0, 0, 1, 1]


def _item(iid, dt):
    return {"id": iid, "bbox": BBOX,
            "properties": {"datetime": dt, "eo:cloud_cover": 10.0}, "assets": {}}


def test_event_proximity_beats_min_gap():
    # Latest before-scene (21st) is AFTER the peak after-scene (20th), so
    # min-gap pairs it with the late scene (28th, gap 8). With an event
    # hint (19th), the peak scene wins: 11 + 2*1 = 13 < 8 + 2*9 = 26.
    b_recent = _item("S2_X_T30SYJ_B1", "2024-09-21T10:00:00Z")
    b_old = _item("S2_X_T30SYJ_B0", "2024-09-09T10:00:00Z")
    a_peak = _item("S2_X_T30SYJ_A1", "2024-09-20T10:00:00Z")
    a_late = _item("S2_X_T30SYJ_A2", "2024-09-28T10:00:00Z")
    before = [b_recent, b_old]
    after = [a_peak, a_late]
    _b, a_oldway = select_optical_pair(before, after, 60.0, BBOX)
    assert a_oldway["id"] == a_late["id"]  # min-gap behaviour without event hint
    _b2, a_peakway = select_optical_pair(before, after, 60.0, BBOX, event_date="2024-09-19")
    assert a_peakway["id"] == a_peak["id"]
