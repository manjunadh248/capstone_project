"""Known manganese locations by place name, worldwide (trusted source: USGS MRDS, location-checked).

Catalogues (merged at load time)
  data/reference/mn_occurrences_india.json  India: district-level check (Nominatim) + documented manual checks
                                            -> python scripts/build_mn_catalogue.py
  data/reference/mn_occurrences_world.json  rest of the world: offline country / state check (Natural Earth)
                                            -> python scripts/build_mn_catalogue_world.py

  suggest(q)  -> autocomplete (countries, states, districts/counties, deposits) from the LOCAL catalogue only,
                 so typing never hits an external service.
  search(q)   -> top 10 known Mn deposits for a place. "q" may be "Balaghat", "Arkansas", "South Africa",
                 "Polk, Arkansas" (comma = every part must match) or any place name:
                   1. the text matches a deposit / district / state / country in the catalogue, or
                   2. otherwise the place is geocoded once (OpenStreetMap Nominatim, cached) and the
                      nearest deposits within 150 km are returned.
                 Ranked: producing mine > past producer > prospect > occurrence, then Mn as the main
                 commodity, then deposit size, then distance. Records whose coordinates contradict their own
                 country/state ("conflict") and region-summary records are never offered as a pick.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
import unicodedata
from functools import lru_cache

from ..shared.config import REFERENCE

CATALOGUES = [REFERENCE / "mn_occurrences_india.json", REFERENCE / "mn_occurrences_world.json"]
GEOCODE_CACHE = REFERENCE / "mn_sources" / "geocode_cache.json"
UA = {"User-Agent": "mn-exploration-platform/1.0 (academic capstone; manganese prospectivity)"}
STATUS_RANK = {"Producer": 0, "Past Producer": 1, "Prospect": 2, "Occurrence": 3, "Unknown": 4, "Plant": 5}
NEARBY_KM = 150.0
SUPPLEMENT_KM = 50.0
# old / alternative / short names (catalogue uses current OSM or Natural Earth spelling)
ALIASES = [("keonjhar", "kendujhar"), ("bellary", "ballari"), ("sandur", "ballari"), ("orissa", "odisha"),
           ("gondia", "gondiya"), ("baroda", "vadodara"), ("panch mahals", "panchmahal"),
           ("panchmahals", "panchmahal"), ("shimoga", "shivamogga"), ("mysore", "karnataka"),
           ("singhbhum", "west singhbhum"), ("north kanara", "uttara kannada"), ("karwar", "uttara kannada"),
           ("sundergarh", "sundargarh"), ("vizag", "visakhapatnam"), ("vizianagram", "vizianagaram"),
           ("chindwara", "chhindwara"), ("usa", "united states"), ("us", "united states"),
           ("america", "united states"), ("united states of america", "united states"),
           ("uk", "united kingdom"), ("britain", "united kingdom"), ("russian federation", "russia"),
           ("ivory coast", "cote d ivoire"), ("drc", "congo kinshasa"), ("burma", "myanmar"),
           ("bharat", "india")]
_geo_lock = threading.Lock()
_last_geocode = [0.0]


def _n(s) -> str:
    """Normalise for matching: no accents, lower case, letters/digits only, single spaces."""
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def _base(name: str) -> str:
    """'Laugur Mine' -> 'laugur' (for duplicate detection)."""
    return re.sub(r"\b(mines?|deposits?|group|area|extension|prospect|occurrence|claims?)\b", "", _n(name)).strip()


def _expand(p: str) -> set[str]:
    return {p} | {b for a, b in ALIASES if a == p} | {a for a, b in ALIASES if b == p}


@lru_cache(maxsize=2)
def _load(stamp: tuple) -> dict:
    recs, sources, notes = [], {}, []
    for path in CATALOGUES:
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf8"))
        sources[path.stem] = doc["sources"]
        notes += doc.get("notes", [])
        for r in doc["records"]:
            r.setdefault("country", "India")
            r.setdefault("mn_primary", True)
            r.setdefault("size_rank", 4)
            r["district"] = r.get("district_at_point") or r.get("district_recorded")
            r["state"] = r.get("state_at_point") or r.get("state_recorded")
            r["selectable"] = r["location_status"] != "conflict" and not r["is_region_summary"]
            r["_name"], r["_district"] = _n(r["name"]), _n(r["district"])
            r["_states"] = {_n(r.get("state_at_point")), _n(r.get("state_recorded"))} - {""}
            r["_country"] = _n(r["country"])
            recs.append(r)
    if not recs:
        raise FileNotFoundError("known-deposit catalogue not built - run scripts/build_mn_catalogue.py "
                                "and scripts/build_mn_catalogue_world.py")
    return {"records": recs, "sources": sources, "notes": list(dict.fromkeys(notes))}


def catalogue() -> dict:
    return _load(tuple(p.stat().st_mtime if p.exists() else 0 for p in CATALOGUES))


def _km(a_lat, a_lon, b_lat, b_lon) -> float:
    p = math.pi / 180
    h = (math.sin((b_lat - a_lat) * p / 2) ** 2 +
         math.cos(a_lat * p) * math.cos(b_lat * p) * math.sin((b_lon - a_lon) * p / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(h))


@lru_cache(maxsize=2)
def _suggest_index(stamp: tuple) -> list[dict]:
    entries: dict[tuple, dict] = {}
    for r in catalogue()["records"]:
        if not r["selectable"]:
            continue
        place = ", ".join(x for x in (r["district"], r["state"], r["country"]) if x)
        for kind, label, query, detail in (
                ("country", r["country"], r["country"], None),
                ("state", r["state"], f"{r['state']}, {r['country']}" if r["state"] else None, r["country"]),
                ("district", r["district"], ", ".join(x for x in (r["district"], r["state"]) if x), r["state"]),
                ("deposit", r["name"], r["name"], place)):
            if not label or not query:
                continue
            e = entries.setdefault((kind, label, detail), {"label": label, "kind": kind, "detail": detail,
                                                           "query": query, "count": 0, "_n": _n(label)})
            e["count"] += 1
    return list(entries.values())


def suggest(q: str, limit: int = 8) -> list[dict]:
    q = _n(q)
    if len(q) < 2:
        return []
    idx = _suggest_index(tuple(p.stat().st_mtime if p.exists() else 0 for p in CATALOGUES))
    out = []
    for e in idx:
        lab = e["_n"]
        if lab.startswith(q) or any(w.startswith(q) for w in lab.split()):
            out.append((0 if lab.startswith(q) else 1, e))
        elif q in lab:
            out.append((2, e))
    kind_rank = {"country": 0, "state": 1, "district": 2, "deposit": 3}
    out.sort(key=lambda t: (t[0], kind_rank[t[1]["kind"]], -t[1]["count"], t[1]["label"]))
    return [{k: v for k, v in e.items() if k != "_n"} for _, e in out[:limit]]


def _geocode(q: str) -> dict | None:
    """One Nominatim search per new query (cached on disk, >= 1 s apart per its usage policy)."""
    import requests
    key = "world:" + _n(q)
    with _geo_lock:
        cache = json.loads(GEOCODE_CACHE.read_text(encoding="utf8")) if GEOCODE_CACHE.exists() else {}
        if key in cache:
            return cache[key]
        wait = 1.1 - (time.time() - _last_geocode[0])
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get("https://nominatim.openstreetmap.org/search",
                             params={"q": q, "format": "jsonv2", "limit": 1, "accept-language": "en"},
                             headers=UA, timeout=20)
            _last_geocode[0] = time.time()
            r.raise_for_status()
            hits = r.json()
        except Exception:
            return None
        res = None
        if hits:
            h = hits[0]
            res = {"name": h.get("display_name"), "lat": float(h["lat"]), "lon": float(h["lon"]),
                   "type": h.get("addresstype") or h.get("type"), "source": "OpenStreetMap Nominatim"}
        cache[key] = res
        GEOCODE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        GEOCODE_CACHE.write_text(json.dumps(cache, indent=1), encoding="utf8")
        return res


def _kinds(r, alts: set[str]) -> set[str]:
    k = set()
    if any(a in r["_name"] for a in alts if len(a) >= 3):
        k.add("deposit name")
    if r["_district"] in alts:
        k.add("district")
    if r["_states"] & alts:
        k.add("state")
    if r["_country"] in alts:
        k.add("country")
    return k


def _public(r: dict, dist=None) -> dict:
    keys = ("id", "name", "development_status", "lat", "lon", "district", "state", "country",
            "coordinate_accuracy", "location_status", "location_note", "ore_minerals", "commodities",
            "reference", "source", "url")
    return {k: r.get(k) for k in keys} | ({"distance_km": round(dist, 1)} if dist is not None else {})


def search(q: str, limit: int = 10) -> dict:
    doc = catalogue()
    parts = [p for p in (_n(x) for x in str(q).split(",")) if p]
    if not parts or len(" ".join(parts)) < 2:
        raise ValueError("type at least 2 letters")
    alts = [_expand(p) for p in parts]
    recs = doc["records"]
    direct = []
    for r in recs:
        ks = [_kinds(r, a) for a in alts]
        if all(ks):
            direct.append((r, ks[0]))
    place = None
    if direct:
        first_kinds = [k for _, ks in direct for k in ks]
        matched_by = next(k for k in ("district", "state", "country", "deposit name") if k in first_kinds)
        # a name hit only jumps the queue when the query was really a deposit name (not "Arkansas Traveler"
        # for "Arkansas"); in a district/state/country search, name-only hits from elsewhere are dropped.
        if matched_by == "deposit name":
            named = {r["id"] for r, ks in direct if "deposit name" in ks}
        else:
            named = set()
            direct = [(r, ks) for r, ks in direct if ks - {"deposit name"}]
        cand = {r["id"]: (r, None) for r, _ in direct}
        base = [r for r, _ in direct]
        place = {"name": q, "lat": sum(r["lat"] for r in base) / len(base),
                 "lon": sum(r["lon"] for r in base) / len(base), "source": "catalogue"}
        if matched_by in ("district", "deposit name") and len(cand) < limit:   # few hits: add neighbours
            for r in recs:
                if r["id"] not in cand:
                    d = min(_km(b["lat"], b["lon"], r["lat"], r["lon"]) for b in base[:50])
                    if d <= SUPPLEMENT_KM:
                        cand[r["id"]] = (r, d)
    else:
        place = _geocode(q)
        if not place:
            return {"query": q, "matched_by": None, "place": None, "results": [], "excluded": {},
                    "message": f"'{q}' was not found. Try a mine, district, state or country name."}
        matched_by, named = "nearby", set()
        cand = {}
        for r in recs:
            if abs(r["lat"] - place["lat"]) > 1.5 or abs(r["lon"] - place["lon"]) > 1.5 / max(
                    math.cos(math.radians(place["lat"])), 0.1):
                continue
            d = _km(place["lat"], place["lon"], r["lat"], r["lon"])
            if d <= NEARBY_KM:
                cand[r["id"]] = (r, d)
    excluded = {"location_conflict": [], "region_summary": 0}
    picks = []
    for r, d in cand.values():
        if r["location_status"] == "conflict":
            excluded["location_conflict"].append({"name": r["name"], "state_recorded": r.get("state_recorded"),
                                                  "state_at_point": r.get("state_at_point"), "url": r["url"],
                                                  "note": r.get("location_note")})
        elif r["is_region_summary"]:
            excluded["region_summary"] += 1
        else:
            picks.append((r, d))

    # direct matches first (named deposit, then district/state/country hits by status, Mn-primary, size);
    # deposits found by distance: closeness first (25 km bands), then the same quality order.
    def key(t):
        r, d = t
        is_direct = d is None
        return (0 if r["id"] in named else 1 if is_direct else 2, 0 if is_direct else int(d // 25),
                STATUS_RANK.get(r["development_status"], 4), 0 if r.get("mn_primary") else 1,
                r.get("size_rank", 4), d or 0, r["name"])
    picks.sort(key=key)
    seen, results = [], []
    for r, d in picks:                       # drop duplicates: the same place listed twice in MRDS
        if any(_km(r["lat"], r["lon"], s["lat"], s["lon"]) < (15.0 if _base(r["name"]) == _base(s["name"]) else 1.0)
               for s in seen):
            continue
        seen.append(r)
        results.append(_public(r, d))
        if len(results) >= limit:
            break
    excluded["n_location_conflict"] = len(excluded["location_conflict"])
    excluded["location_conflict"] = excluded["location_conflict"][:20]
    return {"query": q, "matched_by": matched_by, "place": place, "n_candidates": len(picks),
            "results": results, "excluded": excluded, "source": doc["sources"], "notes": doc["notes"]}
