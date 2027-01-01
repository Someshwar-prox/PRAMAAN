"""User-input engine (core, no UI): text -> draft plan -> STAC preflight.

One canonical PlanDraft feeds every later step (fetch and prepare).
Resolution order is deterministic and never invents coordinates:
1. explicit lon/lat pair in the text (Google-Maps order lat,lon
   unless the first value cannot be a latitude),
2. 6-digit Indian PIN -> postal office/district lookup (unofficial
   postalpincode.in mirror of India Post data) -> geocode district,
3. place-name phrase -> Photon (fallback Nominatim), cached.

Dates: ISO dates if present, else simple relative phrases
(last week / last month / last monsoon / last year), else a recent
default pair of windows. All defaults are visible in the draft for
the user to adjust -- nothing is silently assumed downstream.

Preflight checks STAC *metadata only* (no pixels): whether a usable
same-tile optical pair and same-orbit SAR pair exist in the windows.
"""

from __future__ import annotations

import json
import math
import re
import urllib.parse
import urllib.request
from datetime import date, timedelta

from app.autofetch import _stac_search, select_optical_pair, select_sar_pair

BOX_KM = 12.0
MAX_AREA_KM2 = 1600.0  # matches fetch_job's 16M-pixel canonical cap at 10 m
_GEOCODE_CACHE: dict[str, list[dict]] = {}

_PIN_RE = re.compile(r"\b\d{6}\b")
_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_COORD_RE = re.compile(r"(-?\d{1,3}\.\d+)\s*,\s*(-?\d{1,3}\.\d+)")
_STOPWORDS = {
    "flood", "flooding", "flooded", "water", "spread", "inundation",
    "near", "around", "at", "in", "on", "the", "a", "an", "during", "last",
    "month", "week", "year", "monsoon", "show", "find", "check", "tell",
    "me", "what", "happened", "where", "did", "does", "is", "are",
    "cut", "off", "villages", "village", "roads", "road", "please",
    "heavy", "rains", "rain", "heavy rains",
    "floodwater", "between", "and", "from", "to", "of", "before", "after",
    # Common Hinglish question words (manual-test flaw: garbled geocode queries)
    "mein", "ki", "ka", "ke", "hai", "kya", "taaza", "khabar", "batao", "hua",
    # Crisis/urgency vocabulary (persona test: Meena's urgent message must
    # still extract her place instead of failing geocode on every noun)
    "urgent", "emergency", "entered", "trapped", "people", "affected", "now",
    "immediately", "rooftops", "rooftop", "roof", "rescue", "hospital",
    "hospitals", "stranded", "drowning", "help", "please", "tell", "river",
    "yeah", "want", "research", "regarding", "that", "this", "increase", "i",
    # Conversational filler ( Hijj transcript: "yeah i want do research
    # regarding that place regarding increase" must extract cleanly)
    "yeah", "yes", "ok", "okay", "want", "wants", "research", "regarding",
    "that", "this", "there", "place", "increase", "increases", "increasing",
    "do", "about", "know", "looking", "study", "analyse", "analyze",
}


def _geocode_photon(query: str) -> list[dict]:
    url = "https://photon.komoot.io/api/?" + urllib.parse.urlencode(
        {"q": query, "limit": 5, "lang": "en"})
    req = urllib.request.Request(url, headers={"User-Agent": "Pramaan/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        features = json.load(r)["features"]
    out = []
    for f in features:
        lon, lat = f["geometry"]["coordinates"][:2]
        p = f["properties"]
        parts = [p.get("name"), p.get("city"), p.get("district"),
                 p.get("state"), p.get("country")]
        label = ", ".join(str(x) for x in dict.fromkeys(p_ for p_ in parts if p_))
        out.append({"label": label or query, "lon": float(lon), "lat": float(lat),
                    "source": "photon", "name": p.get("name") or ""})
    return out


def _geocode_nominatim(query: str) -> list[dict]:
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": query, "format": "jsonv2", "limit": 5, "addressdetails": 1})
    req = urllib.request.Request(
        url, headers={"User-Agent": "Pramaan/0.1 (hackathon geospatial demo)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        rows = json.load(r)
    return [{"label": row.get("display_name", query),
             "lon": float(row["lon"]), "lat": float(row["lat"]),
             "source": "nominatim"} for row in rows]


def _rank_candidates(query: str, results: list[dict]) -> list[dict]:
    """Exact-name matches first (manual-test flaw: 'Houston Texas Temple'
    outranked Houston itself because all query tokens appear in its name)."""
    q_tokens = re.findall(r"[a-z]+", query.lower())
    if not q_tokens:
        return results
    q_set = set(q_tokens)
    first = q_tokens[0]

    def score(c: dict) -> tuple:
        name = (c.get("name") or "").lower()
        n_tokens = set(re.findall(r"[a-z]+", name))
        if name == first:
            tier = 0
        elif n_tokens and n_tokens <= q_set:
            tier = 1
        elif n_tokens & q_set:
            tier = 2
        else:
            tier = 3
        return (tier, len(n_tokens))

    return sorted(results, key=score)


def geocode(query: str) -> list[dict]:
    key = query.strip().lower()
    if key in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[key]
    try:
        results = _geocode_photon(query)
    except Exception:
        results = []
    if not results:
        results = _geocode_nominatim(query)
    results = _rank_candidates(query, results)
    _GEOCODE_CACHE[key] = results
    return results


_SUGGEST_CACHE: dict[str, list[dict]] = {}


def suggest(query: str) -> list[dict]:
    """Lightweight autocomplete for keystroke-driven UI (Task 2).

    Photon only -- never Nominatim (rate limits) on keystrokes.
    6-digit Indian PINs resolve via the postal lookup to districts.
    Results cached in-process; empty list on upstream failure.
    """
    q = (query or "").strip()
    if len(q) < 3:
        return []
    key = q.lower()
    if key in _SUGGEST_CACHE:
        return _SUGGEST_CACHE[key]
    out: list[dict] = []
    try:
        pin_m = _PIN_RE.search(q)
        if pin_m and re.fullmatch(r"\d{6}", q.replace(" ", "")):
            try:
                out = _pin_candidates(pin_m.group(0))[:6]
            except Exception:
                out = []
        else:
            out = _geocode_photon(q)[:6]
    except Exception:
        out = []
    out = [{"label": c["label"], "lon": c["lon"], "lat": c["lat"],
            "source": c.get("source", "photon")} for c in out]
    _SUGGEST_CACHE[key] = out
    return out


def _phrase_variants(phrase: str) -> list[str]:
    """Progressive trims for geocoding noisy sentences (manual-test fix).

    Full phrase first; then suffixes (drop leading words — the place is
    often at the end: '…the place is Hijj Al Wusta Oman'); then prefixes.
    Capped to bound Photon calls (results are cached per query anyway)."""
    toks = phrase.split()
    if len(toks) <= 1:
        return [phrase] if phrase else []
    seen: list[str] = []
    candidates = [" ".join(toks)]
    candidates += [" ".join(toks[i:]) for i in range(1, len(toks))]
    candidates += [" ".join(toks[:i]) for i in range(len(toks) - 1, 0, -1)]
    for c in candidates:
        if c and c not in seen:
            seen.append(c)
    return seen[:9]


def geocode_phrase(phrase: str) -> list[dict]:
    """Try phrase variants until a geocoder returns candidates."""
    for variant in _phrase_variants(phrase):
        results = geocode(variant)
        if results:
            return results
    return []


def _pin_candidates(pin: str) -> list[dict]:
    url = f"https://api.postalpincode.in/pincode/{pin}"
    req = urllib.request.Request(url, headers={"User-Agent": "Pramaan/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        rows = json.load(r)
    offices = []
    if rows and isinstance(rows, list):
        offices = rows[0].get("PostOffice") or []
    if not offices:
        return []
    first = offices[0]
    district = first.get("District", "")
    state = first.get("State", "")
    cands = geocode(f"{district} {state} India".strip())
    for c in cands:
        c["label"] = f"PIN {pin} — {district}, {state} ({c['label']})"
        c["source"] = "india-post(pin)->" + c["source"]
    return cands


def bbox_around_point(lon: float, lat: float, box_km: float = BOX_KM) -> list[float]:
    lat_c = max(-85.0, min(85.0, lat))
    half_lat = (box_km / 2) / 111.32
    half_lon = (box_km / 2) / (111.32 * max(math.cos(math.radians(lat_c)), 0.05))
    return [lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat]


def area_km2(bbox: list[float]) -> float:
    mean_lat = math.radians((bbox[1] + bbox[3]) / 2)
    w = (bbox[2] - bbox[0]) * 111.32 * math.cos(mean_lat)
    h = (bbox[3] - bbox[1]) * 111.32
    return round(abs(w * h), 2)


_MONTHS = {name: i for i, name in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}
_MONTH_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+(\d{4})\b|\b(\d{4})\s+(january|february|march|april|may|june|july|august|september|october|november|december)\b",
    re.I)


def _parse_windows(text: str, today: date) -> tuple[list[str], list[str]]:
    # Month-year mentions ("2026 march", "March 2026") -> that month as the
    # after window, the preceding month as before (manual-test flaw).
    mm = _MONTH_RE.search(text)
    if mm:
        month_name = (mm.group(1) or mm.group(4)).lower()
        year = int(mm.group(2) or mm.group(3))
        month = _MONTHS[month_name]
        start = date(year, month, 1)
        nxt = date(year + (month == 12), month % 12 + 1, 1)
        end = nxt - timedelta(days=1)
        return ([str(start - timedelta(days=30)), str(start - timedelta(days=1))],
                [str(start), str(end)])
    iso = []
    for y, m, d in _ISO_RE.findall(text):
        try:
            iso.append(date(int(y), int(m), int(d)))
        except ValueError:
            continue
    if len(iso) >= 2:
        return ([str(iso[0] - timedelta(days=7)), str(iso[0])],
                [str(iso[1]), str(iso[1] + timedelta(days=7))])
    if len(iso) == 1:
        d0 = iso[0]
        return ([str(d0 - timedelta(days=30)), str(d0 - timedelta(days=1))],
                [str(d0), str(d0 + timedelta(days=7))])
    low = text.lower()
    if "monsoon" in low:
        year = today.year if (today.month, today.day) >= (6, 1) else today.year - 1
        return ([f"{year}-04-01", f"{year}-05-31"], [f"{year}-06-01", f"{year}-09-30"])
    if "last week" in low:
        return ([str(today - timedelta(days=28)), str(today - timedelta(days=8))],
                [str(today - timedelta(days=7)), str(today)])
    if "last year" in low:
        return ([str(today - timedelta(days=410)), str(today - timedelta(days=365))],
                [str(today - timedelta(days=364)), str(today - timedelta(days=335))])
    if "last month" in low:
        return ([str(today - timedelta(days=75)), str(today - timedelta(days=31))],
                [str(today - timedelta(days=30)), str(today)])
    return ([str(today - timedelta(days=45)), str(today - timedelta(days=15))],
            [str(today - timedelta(days=14)), str(today)])


def _place_phrase(text: str, pin: str | None) -> str:
    t = _ISO_RE.sub(" ", text)
    t = _COORD_RE.sub(" ", t)
    if pin:
        t = t.replace(pin, " ")
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-']*", t)
             if w.lower() not in _STOPWORDS]
    return " ".join(words).strip()


def preflight(bbox: list[float], before: list[str], after: list[str],
              max_cloud_pct: float = 60.0) -> dict:
    """STAC metadata-only check: do usable optical/SAR pairs exist?"""
    area = area_km2(bbox)
    out: dict = {"area_km2": area, "within_limits": area <= MAX_AREA_KM2,
                 "optical_ready": False, "sar_ready": False}
    if area > MAX_AREA_KM2:
        out["reason"] = (f"Box is ~{area} km², above the {MAX_AREA_KM2:.0f} km² fetch cap. "
                         "Shrink the box.")
        from app.availability import availability_block

        out["availability"] = availability_block(False, False, within_limits=False)
        out["mode"] = "insufficient"
        out["fully_ready"] = False
        return out
    before_dt = f"{before[0]}T00:00:00Z/{before[1]}T23:59:59Z"
    after_dt = f"{after[0]}T00:00:00Z/{after[1]}T23:59:59Z"
    try:
        b_items = _stac_search("sentinel-2-l2a", bbox, before_dt)
        a_items = _stac_search("sentinel-2-l2a", bbox, after_dt)
        ob, oa = select_optical_pair(b_items, a_items, max_cloud_pct, bbox,
                                     event_date=after[0] if after else None)
        out["optical_ready"] = True
        out["optical_before"] = {"id": ob["id"], "datetime": ob["properties"].get("datetime"),
                                 "cloud_cover_pct": ob["properties"].get("eo:cloud_cover")}
        out["optical_after"] = {"id": oa["id"], "datetime": oa["properties"].get("datetime"),
                                "cloud_cover_pct": oa["properties"].get("eo:cloud_cover")}
    except Exception as exc:  # selection refusal is data, not a crash
        out["optical_reason"] = str(exc)
    try:
        sb = _stac_search("sentinel-1-grd", bbox, before_dt)
        sa = _stac_search("sentinel-1-grd", bbox, after_dt)
        orbit, sb_items, sa_items = select_sar_pair(sb, sa)
        out["sar_ready"] = True
        out["sar_relative_orbit"] = orbit
        out["sar_before_items"] = [i["id"] for i in sb_items]
        out["sar_after_items"] = [i["id"] for i in sa_items]
    except Exception as exc:
        out["sar_reason"] = str(exc)
    from app.availability import availability_block

    out["availability"] = availability_block(
        out["optical_ready"], out["sar_ready"], within_limits=out["within_limits"])
    out["mode"] = out["availability"]["mode"]
    # Fetch can proceed optical-only (Fix 1); "fully_ready" means both sensors.
    out["ready"] = bool(out["optical_ready"])
    out["fully_ready"] = bool(out["optical_ready"] and out["sar_ready"])
    return out


def resolve_plan(text: str, today: date | None = None) -> dict:
    """Text -> PlanDraft (+ candidates when ambiguous) + preflight."""
    today = today or date.today()
    before, after = _parse_windows(text, today)

    candidates: list[dict] = []
    place_label = ""
    source = ""
    m = _COORD_RE.search(text)
    pin_m = _PIN_RE.search(text)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        if abs(a) > 90:  # cannot be latitude -> lon,lat order
            lon, lat = a, b
        else:  # Google-Maps convention lat,lon
            lat, lon = a, b
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"Coordinates out of range: {a}, {b}")
        candidates = [{"label": f"{lat:.4f}, {lon:.4f}", "lon": lon, "lat": lat,
                       "source": "coordinates"}]
    elif pin_m:
        candidates = _pin_candidates(pin_m.group(0))
        if not candidates:
            raise ValueError(
                f"PIN {pin_m.group(0)} could not be resolved to a location. "
                "Add a locality name or map coordinates.")
    else:
        phrase = _place_phrase(text, None)
        if not phrase:
            raise ValueError("No place, PIN, or coordinates found in: " + text[:120])
        candidates = geocode_phrase(phrase)
        if not candidates:
            raise ValueError(f"Place not found: {phrase!r}. Try a nearby city/district name or coordinates.")

    top = candidates[0]
    place_label = top["label"]
    source = top["source"]
    bbox = bbox_around_point(top["lon"], top["lat"])
    draft = {
        "place_label": place_label,
        "bbox": bbox,
        "area_km2": area_km2(bbox),
        "before_window": before,
        "after_window": after,
        "question": text,
        "source": source,
    }
    pf = preflight(bbox, before, after)
    return {
        "status": "ready" if len(candidates) == 1 else "disambiguate",
        "draft": draft,
        "candidates": [{"label": c["label"], "lon": c["lon"], "lat": c["lat"],
                        "source": c["source"]} for c in candidates],
        "preflight": pf,
    }
