"""'Can manganese be present here?' for ANY point on Earth - one honest, combined answer.

Evidence, strongest first (each part is only used if it exists / passed its validation test):
  1. Recorded manganese (USGS MRDS location-checked deposits, OpenStreetMap manganese workings)
       at the spot (<= 0.5 km)  -> PRESENT (recorded)
       in the district (<= 10 km) or region (<= 50 km)
  2. Geology screen (rock type + age, Macrostrat) - only if it passed its pre-set test
  3. Satellite detector probability for an analysed area - only if it passed its pre-set test

Answers: "present" | "possible" | "unlikely" | "unknown". Never "absent": absence of records and
unfavourable rocks make manganese unlikely, they cannot rule it out without field sampling.
"""
from __future__ import annotations

import json
import math

from ..shared.config import REFERENCE


def _km(a_lat, a_lon, b_lat, b_lon):
    p = math.pi / 180
    h = (math.sin((b_lat - a_lat) * p / 2) ** 2 +
         math.cos(a_lat * p) * math.cos(b_lat * p) * math.sin((b_lon - a_lon) * p / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(min(1.0, h)))


def _recorded(lat: float, lon: float) -> dict:
    from ..d1_data.known_deposits import _public, catalogue
    try:
        recs = catalogue()["records"]
    except FileNotFoundError:
        return {"available": False}
    near = []
    for r in recs:
        if not r["selectable"] or abs(r["lat"] - lat) > 0.6 or abs(r["lon"] - lon) > 0.6 / max(math.cos(math.radians(lat)), 0.1):
            continue
        d = _km(lat, lon, r["lat"], r["lon"])
        if d <= 50:
            near.append((d, r))
    near.sort(key=lambda t: t[0])
    pub = [_public(r, d) for d, r in near[:10]]
    return {"available": True, "at_spot": [p for p in pub if p["distance_km"] <= 0.5],
            "within_10km": [p for p in pub if p["distance_km"] <= 10], "within_50km": len(near),
            "nearest": pub[0] if pub else None}


def presence(lat: float, lon: float, detector_probability: float | None = None) -> dict:
    rec = _recorded(lat, lon)
    try:
        from .geology import screen
        geo = screen(lat, lon)
    except Exception as e:                        # geology service unreachable: answer without it
        geo = {"available": False, "error": str(e)[:120]}
    geo_used = bool(geo.get("available") and geo.get("passes"))
    det_used = detector_probability is not None
    reasons = []
    if rec.get("at_spot"):
        d = rec["at_spot"][0]
        answer = "present"
        reasons.append(f"Recorded manganese at this spot: {d['name']} ({d['development_status'].lower()}, USGS MRDS)")
    else:
        score = 0
        if rec.get("within_10km"):
            d = rec["within_10km"][0]
            score += 2
            reasons.append(f"Recorded manganese {d['distance_km']:.1f} km away ({d['name']}, "
                           f"{d['development_status'].lower()}) - a known manganese district")
        elif rec.get("within_50km"):
            score += 1
            reasons.append(f"{rec['within_50km']} recorded manganese deposit(s) within 50 km - manganese region")
        else:
            reasons.append("No recorded manganese within 50 km. Mine records are incomplete in many countries, "
                           "so this alone does not mean manganese is absent")
        if geo_used:
            v = geo["verdict"]
            score += {"favourable": 1, "neutral": 0, "unfavourable": -1}[v]
            reasons.append(f"Rocks: {geo['unit'].get('name') if geo.get('unit') else 'unknown'} -> {v} for "
                           f"manganese (deposits are {geo['likelihood_ratio']}x as common on this rock class)")
        elif geo.get("available"):
            reasons.append(f"Rocks: {geo['unit'].get('name') if geo.get('unit') else 'unknown'} (geology screen "
                           "did not pass its test, so it is shown but not used)")
        if det_used:
            score += 1 if detector_probability >= 0.5 else -1 if detector_probability < 0.2 else 0
            reasons.append(f"Satellite detector: {detector_probability:.0%} manganese probability")
        # "unlikely" needs positive evidence against manganese from a VALIDATED screen (rocks or detector);
        # missing records alone only give "unknown"
        answer = "possible" if score >= 1 else "unlikely" if score <= -1 else "unknown"
        if not geo_used and not det_used and answer != "possible":
            reasons.append("No validated satellite or geology test is available to judge places without records "
                           "(both were tested and did not pass)")
    text = {"present": "Manganese is present here (recorded).",
            "possible": "Manganese can be present here - the evidence points to a manganese setting, but it is not confirmed.",
            "unlikely": "Manganese is unlikely here - nothing recorded nearby and the evidence does not favour it. "
                        "Unlikely is not impossible: only field sampling can rule it out.",
            "unknown": "Cannot say - the evidence here is mixed or missing."}[answer]
    return {"answer": answer, "text": text, "reasons": reasons, "recorded": rec,
            "geology": geo, "geology_used": geo_used, "detector_used": det_used}
