"""Build the catalogue of KNOWN manganese deposits in India from a trusted source, with a location check.

Source of deposits
  USGS Mineral Resources Data System (MRDS) - https://mrdata.usgs.gov/mrds/
  Every Indian record whose commodity list contains Mn is downloaded as its official JSON record
  (name, development status, state, coordinates + their accuracy flag, ore minerals, reference).

Location check (why: MRDS coordinates are sometimes wrong - e.g. its "Garbham" point lies ~400 km from
Garbham village in Vizianagaram)
  Each point is reverse-geocoded with OpenStreetMap Nominatim (1 request / s, per its usage policy) to get
  the state and district it actually falls in. If that state differs from the state MRDS records, the
  record is flagged location_status="conflict" and is never auto-selected in the dashboard.

Output: data/reference/mn_occurrences_india.json   (raw responses cached in data/reference/mn_sources/)
Run:    python scripts/build_mn_catalogue.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "reference" / "mn_sources"
OUT = ROOT / "data" / "reference" / "mn_occurrences_india.json"
UA = {"User-Agent": "mn-exploration-platform/1.0 (academic capstone; manganese prospectivity)"}
WFS = ("https://mrdata.usgs.gov/services/wfs/mrds?service=WFS&version=1.1.0&request=GetFeature&typeName=mrds"
       "&srsName=EPSG:4326&bbox=6,68,36,98,EPSG:4326")
STATE_ALIASES = {"orissa": "odisha", "mysore": "karnataka", "madya pradesh": "madhya pradesh",
                 "bihar": "bihar", "jharkhand": "jharkhand", "chhattisgarh": "chhattisgarh"}
SPLIT_STATES = {("bihar", "jharkhand"), ("madhya pradesh", "chhattisgarh"), ("andhra pradesh", "telangana")}


def get(url, cache: Path, as_json=True, pause=0.0):
    if cache.exists():
        t = cache.read_text(encoding="utf8")
        return json.loads(t) if as_json else t
    for attempt in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=90)
            r.raise_for_status()
            cache.write_text(r.text, encoding="utf8")
            time.sleep(pause)
            return r.json() if as_json else r.text
        except Exception as e:
            print(f"  retry {attempt + 1}: {e}")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def norm_state(s: str | None) -> str:
    s = (s or "").lower().replace(" state", "").strip()
    return STATE_ALIASES.get(s, s)


def first(v):
    return v[0] if isinstance(v, list) and v else (v if isinstance(v, dict) else {})


def main():
    SRC.mkdir(parents=True, exist_ok=True)
    (SRC / "mrds").mkdir(exist_ok=True)
    (SRC / "nominatim").mkdir(exist_ok=True)
    xml = get(WFS, SRC / "mrds_india_bbox.xml", as_json=False)
    recs = re.findall(r"<ms:mrds .*?</ms:mrds>", xml, re.S)
    tag = lambda r, k: (re.search(f"<ms:{k}>(.*?)</ms:{k}>", r, re.S) or [None, ""])[1].strip()  # noqa: E731
    ids = [tag(r, "dep_id") for r in recs if tag(r, "fips_code") == "fIN" and "MN" in tag(r, "code_list").split()]
    print(f"MRDS: {len(ids)} Indian records with manganese")
    corr_file = ROOT / "data" / "reference" / "mn_location_corrections.json"
    corrections = ({c["id"]: c for c in json.loads(corr_file.read_text(encoding="utf8"))["corrections"]}
                   if corr_file.exists() else {})
    out = []
    for i, dep in enumerate(ids, 1):
        d = get(f"https://mrdata.usgs.gov/mrds/json/{dep}", SRC / "mrds" / f"{dep}.json", pause=0.3)
        p = d["properties"]
        lon, lat = d["geometry"]["coordinates"]
        dep_info, geo, loc = first(p.get("deposits")), first(p.get("geo_coordinates")), first(p.get("location"))
        names = p.get("name")
        name = (first(names).get("name") if names else None) or f"MRDS {dep}"
        mats = p.get("material") or []
        mats = mats if isinstance(mats, list) else [mats]
        refs = p.get("reference") or p.get("references") or []
        refs = refs if isinstance(refs, list) else [refs]
        commods = p.get("commodity") or []
        commods = commods if isinstance(commods, list) else [commods]
        # where does the point really fall? (Nominatim reverse geocoding, zoom 10 = district level)
        rv = get(f"https://nominatim.openstreetmap.org/reverse?lat={lat}&lon={lon}&format=jsonv2&zoom=10"
                 f"&accept-language=en", SRC / "nominatim" / f"{dep}.json", pause=1.1)
        a = rv.get("address", {})
        district = (a.get("state_district") or a.get("county") or a.get("city") or "").replace(" District", "").strip()
        real_state, mrds_state = norm_state(a.get("state")), norm_state(loc.get("state_prov"))
        if not mrds_state:
            status = "unchecked"
        elif real_state == mrds_state or (mrds_state, real_state) in SPLIT_STATES:
            status = "verified_state"          # point lies in the state the record names (incl. post-2000 splits)
        else:
            status = "conflict"
        note = None
        if dep in corrections:            # documented manual check overrides the automatic one
            status, note = corrections[dep]["location_status"], corrections[dep]["reason"]
        rec_type = dep_info.get("rec_tp") or ""
        is_region = bool(re.search(r"\b(state|area|belt|deposits|district|valley|group)\b", name, re.I)) and rec_type != "Site"
        out.append({
            "id": dep, "name": name, "development_status": dep_info.get("dev_st") or "Unknown",
            "record_type": rec_type or "Unknown", "is_region_summary": is_region or name.lower().endswith(" state"),
            "lat": round(float(lat), 5), "lon": round(float(lon), 5),
            "coordinate_accuracy": geo.get("pnt_ref") or "Unknown", "relative_position": geo.get("rel_pos"),
            "state_recorded": loc.get("state_prov"), "district_recorded": loc.get("county"),
            "state_at_point": a.get("state"), "district_at_point": district or None,
            "location_status": status, "location_note": note,
            "commodities": sorted({c.get("commod") for c in commods if c.get("commod")}),
            "ore_minerals": sorted({m.get("material") for m in mats if m.get("ore_gangue") == "Ore" and m.get("material")}),
            "reference": next((r.get("ref") or r.get("reference") for r in refs if isinstance(r, dict)), None),
            "source": "USGS MRDS", "url": f"https://mrdata.usgs.gov/mrds/show-mrds.php?dep_id={dep}",
        })
        print(f"[{i:3d}/{len(ids)}] {name[:40]:40s} {out[-1]['development_status']:14s} "
              f"{loc.get('state_prov') or '?':18s} -> {a.get('state') or '?':18s} {district[:20]:20s} {status}")
    doc = {"created_at": datetime.now(timezone.utc).isoformat(),
           "sources": {"deposits": "USGS Mineral Resources Data System (MRDS), https://mrdata.usgs.gov/mrds/",
                       "location_check": "OpenStreetMap Nominatim reverse geocoding (ODbL), district level",
                       "manual_checks": "data/reference/mn_location_corrections.json (each with reason + source)"},
           "notes": ["MRDS coordinates are marked 'Approximate' for most Indian records: treat as within a few km.",
                     "location_status='conflict' means the point is not in the state MRDS names - coordinates are wrong.",
                     "Region summary records (e.g. 'Goa State') are not mine locations."],
           "n_records": len(out), "records": out}
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf8")
    from collections import Counter
    print("\nwrote", OUT, "|", Counter(r["location_status"] for r in out), "| regions:",
          sum(r["is_region_summary"] for r in out))


if __name__ == "__main__":
    sys.exit(main())
