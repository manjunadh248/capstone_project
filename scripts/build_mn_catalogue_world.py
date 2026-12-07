"""Build the WORLD catalogue of known manganese deposits (everything outside India) with an offline location check.

Source of deposits
  USGS Mineral Resources Data System bulk download (https://mrdata.usgs.gov/mrds/mrds-csv.zip):
  every record with Manganese among commod1..commod3 (~10 000 records, ~90 countries).
  India is built separately with a finer, district-level check: scripts/build_mn_catalogue.py.

Location check (offline, Natural Earth 1:10m boundaries, public domain)
  * country: the point must lie in (or within 5 km of) the country the record names -> otherwise "conflict"
  * state/province: where the recorded state matches a Natural Earth admin-1 name of that country, the point
    must lie within 5 km of it -> "verified_state"; if it is elsewhere -> "conflict"
  * country right but state not recognisable -> "verified_country"; country name not recognisable -> "unchecked"

Output: data/reference/mn_occurrences_world.json
Run:    python scripts/build_mn_catalogue_world.py
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import STRtree
from shapely.geometry import Point, shape

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "reference" / "mn_sources"
OUT = ROOT / "data" / "reference" / "mn_occurrences_world.json"
TOL_KM = 5.0
# MRDS country spellings that differ from every Natural Earth name field
COUNTRY_ALIASES = {"cote d ivoire": "ivory coast", "congo kinshasa": "democratic republic of the congo",
                   "zaire": "democratic republic of the congo", "congo brazzaville": "republic of the congo",
                   "burma": "myanmar", "korea north": "north korea", "korea south": "south korea",
                   "czech republic": "czechia", "macedonia": "north macedonia", "swaziland": "eswatini",
                   "east timor": "timor leste", "ussr": "russia", "yugoslavia": "serbia",
                   "bosnia and herzegovina": "bosnia and herzegovina", "western sahara": "western sahara"}


# states split after old records were written: the record's old name also covers the new state
STATE_SPLITS = {"mato grosso": ("mato grosso do sul",), "goias": ("tocantins",)}


def n(s) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def km_from(geom, pt) -> float:
    """Approximate distance (km) from a point to a polygon given in lon/lat degrees."""
    return geom.distance(pt) * 111.32 * max(math.cos(math.radians(pt.y)), 0.2)


def main():
    z = zipfile.ZipFile(SRC / "mrds-csv.zip")
    df = pd.read_csv(z.open("mrds.csv"), low_memory=False, encoding="latin-1")
    com = df[["commod1", "commod2", "commod3"]].fillna("").agg(";".join, axis=1)
    df = df[com.str.contains("Manganese", case=False) & (df["country"] != "India")].copy()
    df = df.dropna(subset=["latitude", "longitude"])
    print(f"MRDS manganese records outside India with coordinates: {len(df)}")

    countries = json.loads((SRC / "ne_10m_admin_0_countries.geojson").read_text(encoding="utf8"))["features"]
    cgeo = [shape(f["geometry"]) for f in countries]
    cname = {}
    for i, f in enumerate(countries):
        p = f["properties"]
        for k in ("NAME", "NAME_LONG", "ADMIN", "FORMAL_EN", "NAME_SORT", "NAME_ALT", "BRK_NAME", "NAME_CIAWF",
                  "GEOUNIT", "SUBUNIT", "NAME_EN", "SOVEREIGNT"):   # SOVEREIGNT: territories (Puerto Rico -> US)
            if p.get(k):
                cname.setdefault(n(p[k]), set()).add(i)
    for i, f in enumerate(countries):               # de-facto entities recorded under the parent country
        if f["properties"]["ADMIN"] in ("Somaliland",):
            cname.setdefault("somalia", set()).add(i)
    ctree = STRtree(cgeo)
    states = json.loads((SRC / "ne_10m_admin_1_states_provinces.geojson").read_text(encoding="utf8"))["features"]
    sgeo = [shape(f["geometry"]) for f in states]
    stree = STRtree(sgeo)
    by_country_state: dict[tuple, list[int]] = {}
    for i, f in enumerate(states):
        p = f["properties"]
        for k in ("name", "name_alt", "name_en", "gn_name", "woe_name"):
            for v in str(p.get(k) or "").split("|"):
                if v:
                    by_country_state.setdefault((p.get("adm0_a3"), n(v)), []).append(i)

    def containing(tree, geoms, pt):
        hits = [int(i) for i in tree.query(pt, predicate="intersects")]
        if hits:
            return hits[0], 0.0
        i = int(tree.nearest(pt))
        return i, km_from(geoms[i], pt)

    out, unmatched = [], Counter()
    size_rank = {"L": 0, "M": 1, "S": 2, "Y": 3, "U": 4, "N": 5}
    for r in df.itertuples(index=False):
        pt = Point(float(r.longitude), float(r.latitude))
        ci, cd = containing(ctree, cgeo, pt)
        point_country = countries[ci]["properties"]["ADMIN"] if cd <= TOL_KM else None
        rec_c = n(r.country)
        rec_c = COUNTRY_ALIASES.get(rec_c, rec_c)
        cands = cname.get(rec_c, set())
        si, sd = containing(stree, sgeo, pt)
        point_state = states[si]["properties"].get("name") if sd <= TOL_KM else None
        note = None
        if not cands:
            status = "unchecked"
            unmatched[r.country] += 1
        elif not any(km_from(cgeo[i], pt) <= TOL_KM for i in cands):
            status = "conflict"
            note = f"point lies in {point_country or 'the sea / no country'}, record says {r.country}"
        else:
            status = "verified_country"
            a3s = {countries[i]["properties"]["ADM0_A3"] for i in cands}
            st = n(r.state) if isinstance(r.state, str) else ""
            idx = [j for a3 in a3s for s2 in {st, *STATE_SPLITS.get(st, ())}
                   for j in by_country_state.get((a3, s2), [])] if st else []
            if idx:
                if any(km_from(sgeo[j], pt) <= TOL_KM for j in idx):
                    status = "verified_state"
                else:
                    status = "conflict"
                    note = f"point lies in {point_state or '?'}, record says {r.state}"
        name = str(r.site_name) if isinstance(r.site_name, str) else f"MRDS {r.dep_id}"
        commods = sorted({c.strip() for c in ";".join(str(x) for x in (r.commod1, r.commod2, r.commod3)
                                                        if isinstance(x, str)).replace(",", ";").split(";") if c.strip()})
        out.append({
            "id": str(r.dep_id), "name": name, "development_status": r.dev_stat if isinstance(r.dev_stat, str) else "Unknown",
            "record_type": "Site",
            "is_region_summary": bool(re.search(r"\b(state|province|district|region|area)\s*$", name, re.I)),
            "lat": round(float(r.latitude), 5), "lon": round(float(r.longitude), 5),
            "coordinate_accuracy": "Unknown",
            "country": r.country, "state_recorded": r.state if isinstance(r.state, str) else None,
            "district_recorded": r.county if isinstance(r.county, str) else None,
            "state_at_point": point_state, "district_at_point": None, "country_at_point": point_country,
            "location_status": status, "location_note": note,
            "commodities": commods, "mn_primary": isinstance(r.commod1, str) and "manganese" in r.commod1.lower(),
            "size_rank": size_rank.get(str(r.prod_size).strip()[:1], 4),
            "ore_minerals": sorted({m.strip() for m in str(r.ore).split(",") if m.strip()}) if isinstance(r.ore, str) else [],
            "reference": (str(r.ref)[:300] if isinstance(r.ref, str) else None),
            "source": "USGS MRDS", "url": r.url,
        })
    doc = {"created_at": datetime.now(timezone.utc).isoformat(),
           "sources": {"deposits": "USGS Mineral Resources Data System (MRDS) bulk CSV, https://mrdata.usgs.gov/mrds/",
                       "location_check": "Natural Earth 1:10m admin-0 / admin-1 boundaries (public domain), 5 km tolerance"},
           "notes": ["Outside India the location check is country / state level (offline), not district level.",
                     "location_status='conflict' means the point is not in the country/state the record names."],
           "n_records": len(out), "records": out}
    OUT.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf8")
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB |", Counter(x["location_status"] for x in out))
    print("countries not recognised:", dict(unmatched))
    print("top countries:", Counter(x["country"] for x in out).most_common(12))


if __name__ == "__main__":
    main()
