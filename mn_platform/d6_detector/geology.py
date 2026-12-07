"""Can manganese be present here? - a geology screen that works for ANY point on Earth.

Mineral surveys decide where a commodity CAN occur from the rocks ("permissive tracts"). This module does
that from data instead of hand-made rules:

  1. Rock type + age at a point from Macrostrat (University of Wisconsin, free global geological map API;
     the "tiny" world-scale map is used because it is the only one that covers every country the same way).
  2. Measured from ~700 real manganese deposits (USGS MRDS, mined, location-checked, outside India) and
     ~700 random places near them: how much more often manganese sits on each rock class
     (likelihood ratio, smoothed).
  3. Tested on regions held out of the measurement (grouped CV) and on the fixed India checks
     (India is never used to measure the ratios).

Answer classes for a point:  favourable (LR >= 2)  |  neutral (0.5-2)  |  unfavourable (LR < 0.5)
Limits (shown to users): world-scale map = regional belts, not individual outcrops; young cover can hide
deposits (e.g. Kalahari field under sand), so "unfavourable" means unlikely, never impossible.

Run:  python -m mn_platform.d6_detector.geology
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from ..shared.config import MODELS
from .dataset import DET, INDIA_CHECKS, select_sites

CACHE = DET / "geology_cache.json"
SAMPLE_CSV = DET / "geology_sites.csv"
CARD = MODELS / "mn_geology_card.json"
# Pass rule, fixed before the worldwide (regional) result was seen: the screen is only used in answers if
# it separates manganese deposits from random places on held-out regions AND orders the India checks.
CRITERIA = {"auc_regional_min": 0.70, "auc_india_min": 0.70}
API = "https://macrostrat.org/api/v2/geologic_units/map"
UA = {"User-Agent": "mn-exploration-platform/1.0 (academic capstone; manganese prospectivity)"}
_lock = threading.Lock()
_cache: dict | None = None


# ------------------------------------------------------------------ rock type at a point
def _load_cache():
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    return _cache


def _save_cache():
    DET.mkdir(parents=True, exist_ok=True)
    with _lock:
        CACHE.write_text(json.dumps(_cache))


def lookup(lat: float, lon: float) -> dict | None:
    """Macrostrat world-scale ('tiny') map unit at a point, cached on a ~5 km grid (the map's units are
    tens of km wide, so this loses nothing and keeps hover requests to the free service rare)."""
    key = f"{round(lat * 20) / 20:.2f},{round(lon * 20) / 20:.2f}"
    c = _load_cache()
    for k in (key, f"{lat:.2f},{lon:.2f}"):       # second form: entries cached by the first build
        if k in c:
            return c[k]
    unit = None
    for attempt in range(3):
        try:
            r = requests.get(API, params={"lat": round(lat, 4), "lng": round(lon, 4), "scale": "tiny"},
                             headers=UA, timeout=30)
            r.raise_for_status()
            data = r.json().get("success", {}).get("data", [])
            if data:
                u = data[0]
                unit = {k: u.get(k) for k in ("name", "lith", "b_age", "t_age", "b_int_name", "t_int_name")}
            break
        except Exception:
            time.sleep(2 * (attempt + 1))
    else:
        return None                     # network trouble: not cached, will retry next time
    with _lock:
        c[key] = unit
    return unit


def classify(unit: dict | None) -> dict:
    """Rock class from Macrostrat's description: lithology group + age era."""
    if not unit:
        return {"lith": "unknown", "era": "unknown", "key": "unknown|unknown"}
    t = f"{unit.get('name') or ''} {unit.get('lith') or ''}".lower()
    if any(w in t for w in ("water", "ice")) and "rock" not in t:
        lith = "water/ice"
    elif any(w in t for w in ("unconsolidated", "alluvi", "superficial", "dune", "sand ", "gravel", "loess", "glacial")):
        lith = "unconsolidated"
    elif "sedimentary and volcanic" in t or "volcanic and sedimentary" in t or "volcano-sed" in t:
        lith = "sedimentary+volcanic"
    elif any(w in t for w in ("basalt", "mafic volcanic", "flood")):
        lith = "mafic volcanic"
    elif "volcanic" in t:
        lith = "volcanic"
    elif any(w in t for w in ("plutonic", "intrusive", "granit")):
        lith = "plutonic"
    elif any(w in t for w in ("metamorphic", "gneiss", "schist", "meta")):
        lith = "metamorphic"
    elif "sediment" in t:
        lith = "sedimentary"
    else:
        lith = "other"
    b = unit.get("b_age")
    era = ("unknown" if b is None else "Archean" if b > 2500 else "Proterozoic" if b > 541 else
           "Paleozoic" if b > 252 else "Mesozoic" if b > 66 else "Cenozoic")
    return {"lith": lith, "era": era, "key": f"{lith}|{era}"}


# ------------------------------------------------------------------ measure + validate
def _sample() -> pd.DataFrame:
    if SAMPLE_CSV.exists():
        return pd.read_csv(SAMPLE_CSV)
    s = select_sites(n_pos=800, seed=1, out_csv=SAMPLE_CSV, caps=(250, 60), with_other=False)
    return s


WORLD_CSV = DET / "geology_world_random.csv"


def _world_random(n: int = 1000, seed: int = 7) -> pd.DataFrame:
    """Random land points over all continents (area-uniform, lat -56..72): 'an arbitrary place on Earth'."""
    if WORLD_CSV.exists():
        return pd.read_csv(WORLD_CSV)
    from shapely import STRtree
    from shapely.geometry import Point, shape
    from ..shared.config import REFERENCE
    feats = json.loads((REFERENCE / "mn_sources" / "ne_10m_admin_0_countries.geojson").read_text(encoding="utf8"))["features"]
    geoms = [shape(f["geometry"]) for f in feats]
    names = [f["properties"]["ADMIN"] for f in feats]
    tree = STRtree(geoms)
    rng = np.random.default_rng(seed)
    rows, smin, smax = [], np.sin(np.radians(-56)), np.sin(np.radians(72))
    while len(rows) < n:
        lat = float(np.degrees(np.arcsin(rng.uniform(smin, smax))))
        lon = float(rng.uniform(-180, 180))
        hit = [int(i) for i in tree.query(Point(lon, lat), predicate="intersects")]
        if hit and names[hit[0]] not in ("Antarctica", "Greenland"):
            c = names[hit[0]]
            rows.append(dict(site_id=f"WR_{len(rows):04d}", lat=round(lat, 4), lon=round(lon, 4), label=0, kind="world",
                             country=c, group=f"{c}|{round(lat / 5)}_{round(lon / 5)}", name="random place on Earth"))
    out = pd.DataFrame(rows)
    out.to_csv(WORLD_CSV, index=False)
    return out


def _ratios(df: pd.DataFrame, key: str, alpha: float = 1.0) -> dict:
    pos, neg = df[df.label == 1][key].value_counts(), df[df.label == 0][key].value_counts()
    keys = set(pos.index) | set(neg.index)
    n_pos, n_neg, k = len(df[df.label == 1]), len(df[df.label == 0]), len(keys) + 1
    lr = {c: ((pos.get(c, 0) + alpha) / (n_pos + alpha * k)) / ((neg.get(c, 0) + alpha) / (n_neg + alpha * k))
          for c in keys}
    lr["__unseen__"] = 1.0
    return lr


def _score(row, lr_key, lr_lith):
    """Use the rock class (lith|era) when it was seen often enough, else lithology alone."""
    return lr_key.get(row["key"], lr_lith.get(row["lith"], 1.0))


def build(workers: int = 4, progress=print) -> dict:
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    s = _sample()
    s = pd.concat([s[s.kind.isin(["mn", "ground", "india_check"])], _world_random()], ignore_index=True)
    pts = s[["lat", "lon"]].to_numpy()
    progress(f"looking up rock type at {len(pts)} points (Macrostrat, cached)")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        units = list(ex.map(lambda p: lookup(*p), pts))
    _save_cache()
    progress(f"  done in {time.time() - t0:.0f} s; {sum(u is None for u in units)} without a map unit")
    cl = pd.DataFrame([classify(u) for u in units])
    s = pd.concat([s, cl], axis=1)
    india = s[s.kind == "india_check"].reset_index(drop=True)

    def heldout_auc(df):
        """Ratios measured without the scored region (grouped 5-fold), then AUC."""
        oof = np.zeros(len(df))
        for a, b in GroupKFold(n_splits=5).split(df, df.label, df.group):
            lk_, ll_ = _ratios(df.iloc[a], "key"), _ratios(df.iloc[a], "lith")
            oof[b] = [_score(r, lk_, ll_) for r in df.iloc[b].to_dict("records")]
        return float(roc_auc_score(df.label, oof))
    # REGIONAL question (used): manganese deposits vs random places anywhere on Earth
    tr = s[s.kind.isin(["mn", "world"])].reset_index(drop=True)
    auc = heldout_auc(tr)
    # LOCAL question (reported only): manganese deposits vs random places 15-80 km away
    auc_local = heldout_auc(s[s.kind.isin(["mn", "ground"])].reset_index(drop=True))
    lk, ll = _ratios(tr, "key"), _ratios(tr, "lith")
    india_lr = [_score(r, lk, ll) for r in india.to_dict("records")]
    auc_india = float(roc_auc_score(india.label, india_lr)) if india.label.nunique() == 2 else float("nan")
    counts = tr.groupby(["key", "label"]).size().unstack(fill_value=0)
    table = sorted(({"rock_class": k, "manganese_deposits": int(counts.loc[k].get(1, 0)),
                     "random_places": int(counts.loc[k].get(0, 0)), "likelihood_ratio": round(lk[k], 2)}
                    for k in counts.index), key=lambda x: -x["likelihood_ratio"])
    card = {"created_at": datetime.now(timezone.utc).isoformat(), "source": "Macrostrat world-scale geological map",
            "n_manganese": int((tr.label == 1).sum()), "n_random": int((tr.label == 0).sum()),
            "countries": int(tr.country.nunique()),
            "auc_heldout_regions": auc, "auc_local_neighbourhood": auc_local, "auc_india": auc_india,
            "question": "regional: is this the kind of region where manganese deposits occur? "
                        "(not: is there manganese at this exact spot?)",
            "ratios_by_class": lk, "ratios_by_lithology": ll, "table": table,
            "india_checks": [{"name": r["name"], "manganese_recorded": bool(r["label"]), "rock_class": r["key"],
                              "likelihood_ratio": round(v, 2)} for r, v in zip(india.to_dict("records"), india_lr)],
            "thresholds": {"favourable": 2.0, "unfavourable": 0.5}, "criteria": CRITERIA,
            "passes": bool(auc >= CRITERIA["auc_regional_min"] and auc_india >= CRITERIA["auc_india_min"])}
    CARD.write_text(json.dumps(card, indent=2))
    progress(f"geology screen: regional AUC on held-out regions {auc:.2f}; local (vs 15-80 km neighbours) "
             f"{auc_local:.2f}; India checks AUC {auc_india:.2f}")
    return card


def screen(lat: float, lon: float) -> dict:
    """'Can manganese be present here?' from the rocks, for any point. Needs the card from build()."""
    card = json.loads(CARD.read_text()) if CARD.exists() else None
    unit = lookup(lat, lon)
    _save_cache()
    c = classify(unit)
    if card is None:
        return {"available": False, "unit": unit, **c}
    lr = card["ratios_by_class"].get(c["key"], card["ratios_by_lithology"].get(c["lith"], 1.0))
    th = card["thresholds"]
    verdict = "favourable" if lr >= th["favourable"] else "unfavourable" if lr < th["unfavourable"] else "neutral"
    return {"available": True, "passes": card.get("passes", False), "unit": unit, **c,
            "likelihood_ratio": round(lr, 2), "verdict": verdict,
            "auc_heldout_regions": card["auc_heldout_regions"], "auc_india": card["auc_india"]}


if __name__ == "__main__":
    c = build()
    print(json.dumps({k: c[k] for k in ("n_manganese", "n_random", "countries", "auc_heldout_regions", "auc_india")}, indent=1))
    for r in c["table"][:14]:
        print(f"  LR {r['likelihood_ratio']:5.2f}  Mn {r['manganese_deposits']:4d}  random {r['random_places']:4d}  {r['rock_class']}")
    for r in c["india_checks"]:
        print(f"  {'Mn ' if r['manganese_recorded'] else 'no '} LR {r['likelihood_ratio']:5.2f}  {r['rock_class']:28s} {r['name']}")
