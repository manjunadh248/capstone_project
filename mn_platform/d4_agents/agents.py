"""Developer 4 - agentic adaptive exploration recommendations (human-in-the-loop).

Design principle: numerical models make the predictions; agents gather evidence, check it, and
propose the *next cheapest informative action*. Every decision rule is deterministic and logged,
so a geologist can audit why an action was proposed. An LLM (Claude) is optional and only writes
a plain-language briefing from the already-decided, logged evidence - it never changes a decision.

Agents (run in sequence, each appends to the audit trail):
  1. DataQualityAgent         - can we trust the inputs? (D1 QC, coverage, known gaps)
  2. GeologicalEvidenceAgent  - what independent evidence supports / weakens the target?
  3. ProspectivityAgent       - D2 score, uncertainty, model agreement, validation verdict, SHAP drivers
  4. ResourceAgent            - D3 subsurface status; value of information of drilling
  5. PlanningAgent            - evidence ladder -> next action + constraints
  6. CriticAgent              - blocks recommendations that exceed the evidence
Final status is always PENDING_HUMAN_REVIEW.

Locations: agents run for the Bharweli pilot ("pilot", unchanged behaviour) or for any analysed area
(location_id = "AREA_..."). For an area the evidence comes from that area's own QC, its nearest known
working / USGS deposit, its novelty (how unlike Bharweli the ground is) and - only inside the Sausar belt -
the regional ore-band strike. Nothing Bharweli-specific (IBM figures, MOIL lease) is claimed elsewhere.
"""
from __future__ import annotations

import json
import math
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache

from ..shared.config import DATA, MANIFESTS, MODELS, QA, REFERENCE, STUDY_AREA_ID, VECTORS, osm_mine_polygons

RUNS = DATA / "agent_runs"
RUNS.mkdir(parents=True, exist_ok=True)
AGENT_VERSION = "d4-evidence-ladder-v1"
REGIONAL_STRIKE_DEG = (45.0, 75.0)   # ENE-WSW Sausar belt strike window (published geology)

ACTIONS = {
    "desk_review": "Desk review: obtain GSI Bhukosh 1:50k lithology/structure and NGCM geochemistry for the target",
    "field_verification": "Field geological traverse to ground-truth the remote-sensing anomaly",
    "geological_mapping": "Detailed geological mapping (1:5,000) and rock-chip sampling along strike",
    "geochemical_sampling": "Systematic soil / rock-chip geochemical grid (Mn, Fe, P, SiO2) at ~50 x 25 m",
    "ground_geophysics": "Ground magnetics / IP-resistivity traverse across strike to trace the ore band at depth",
    "scout_drilling": "Scout drilling (2-3 inclined holes) to test the anomaly at depth",
    "infill_drilling": "Infill drilling to reduce tonnage uncertainty",
}
EVIDENCE_LADDER = ["desk_review", "field_verification", "geological_mapping", "geochemical_sampling",
                   "ground_geophysics", "scout_drilling", "infill_drilling"]


@dataclass
class Evidence:
    evidence_id: str
    source_type: str
    claim: str
    source_uri: str
    supports: str            # "supports" | "weakens" | "neutral" | "gap"
    confidence: str          # "high" | "medium" | "low"
    verification_status: str = "verified_source"


@dataclass
class Run:
    run_id: str
    target_id: str
    created_at: str
    steps: list = field(default_factory=list)
    evidence: list = field(default_factory=list)

    def log(self, agent, finding, data=None):
        self.steps.append({"agent": agent, "at": datetime.now(timezone.utc).isoformat(),
                           "finding": finding, "data": data or {}})


# ------------------------------------------------------------------ cached module outputs
@lru_cache
def _targets():
    gj = json.loads((VECTORS / "prospectivity_targets.geojson").read_text())
    return {f["properties"]["target_id"]: f for f in gj["features"]}


@lru_cache
def _model_card():
    return json.loads((MODELS / "prospectivity_model_card.json").read_text())


@lru_cache
def _qc():
    return json.loads((QA / "d1_qc_report.json").read_text())


@lru_cache
def _manifest():
    return json.loads((MANIFESTS / "dataset_manifest.json").read_text())


@lru_cache
def _resource_ref():
    return json.loads((REFERENCE / "resource_reference.json").read_text())


@lru_cache
def _voi():
    p = MODELS / "drilling_voi.json"
    if p.exists():
        return json.loads(p.read_text())
    from ..d3_resources.estimate import drilling_value_of_information
    v = drilling_value_of_information()
    p.write_text(json.dumps(v, indent=2))
    return v


def _context(location_id: str) -> dict:
    """Everything location-specific the agents need, for the pilot or an analysed area."""
    from .. import locations as L
    if location_id == L.PILOT:
        return {"kind": "pilot", "location_id": L.PILOT, "name": "Bharweli, Balaghat", "qc": _qc(),
                "qc_uri": "data/qa_reports/d1_qc_report.json", "known_gaps": _manifest()["known_gaps"],
                "in_sausar": True, "in_india": True, "targets": _targets(), "deposits": []}
    m = L.meta(location_id)
    ov = L.overview(location_id)
    c = m["centre"]
    lat0, lon0, lat1, lon1 = L.SAUSAR_BOX
    return {"kind": "area", "location_id": location_id, "name": m["name"], "qc": ov["qc"],
            "qc_uri": f"data/areas/{location_id}/qc.json", "known_gaps": ov["known_gaps"],
            "in_sausar": lat0 <= c["lat"] <= lat1 and lon0 <= c["lon"] <= lon1, "in_india": m["in_india"],
            "targets": {f["properties"]["target_id"]: f for f in L.targets(location_id)["features"]},
            "deposits": ov["known_deposits"], "reliability": m["reliability"]}


def _bearing_deg(lon1, lat1, lon2, lat2):
    dx = (lon2 - lon1) * math.cos(math.radians((lat1 + lat2) / 2))
    dy = lat2 - lat1
    return (math.degrees(math.atan2(dx, dy)) + 360) % 180   # axial bearing 0-180


# ------------------------------------------------------------------ agents
def data_quality_agent(run: Run, t: dict, ctx: dict) -> dict:
    qc = ctx["qc"]
    fails = [k for k, c in qc["checks"].items() if c["status"] == "FAIL"]
    conf = "high" if not fails else "medium" if fails == ["geology_vectors_present"] else "low"
    run.log("DataQualityAgent", f"QC {qc['overall']}; failing checks: {fails or 'none'}; data confidence={conf}",
            {"failing_checks": fails, "known_gaps": ctx["known_gaps"]})
    run.evidence.append(Evidence("EVID_D1_QC", "qa_report", f"Data QC overall {qc['overall']} ({len(fails)} failing)",
                                 ctx["qc_uri"], "neutral", "high").__dict__)
    return {"data_confidence": conf, "failing_checks": fails}


def geological_evidence_agent(run: Run, t: dict, ctx: dict) -> dict:
    if ctx["kind"] == "area":
        return _geological_evidence_area(run, t, ctx)
    p = t["properties"]
    lon, lat = p["centroid"]
    mines = osm_mine_polygons()
    nearest = min(((wid, poly.centroid, tags) for wid, (poly, tags) in mines.items()),
                  key=lambda m: (m[1].x - lon) ** 2 + (m[1].y - lat) ** 2)
    wid, c, tags = nearest
    bearing = _bearing_deg(c.x, c.y, lon, lat)
    on_strike = REGIONAL_STRIKE_DEG[0] <= bearing <= REGIONAL_STRIKE_DEG[1]
    dist = p["dist_to_known_working_m"]
    ev = []
    ev.append(Evidence(f"EVID_OSM_{wid}", "mine_record",
                       f"Nearest mapped Mn working '{tags.get('name', 'unnamed quarry')}' is {dist:.0f} m away "
                       f"(axial bearing {bearing:.0f} deg)", f"https://www.openstreetmap.org/way/{wid}",
                       "supports" if dist < 1500 else "neutral", "high" if tags.get("resource") == "manganese" else "medium"))
    ev.append(Evidence("EVID_STRIKE", "geological_interpretation",
                       f"Target {'lies' if on_strike else 'does not lie'} along the regional ENE-WSW (N45-75E) "
                       f"Sausar ore-band strike from the nearest working",
                       "Published Balaghat/Sausar belt geology (ore band strike ~N60E, dip ~75 NW)",
                       "supports" if on_strike and dist < 3000 else "neutral", "medium"))
    ene = p["feature_means"].get("ene_lineament_density", 0)
    ev.append(Evidence("EVID_ENE_LINEAMENT", "remote_sensing",
                       f"Mean ENE-trending DEM lineament density {ene:.3f} (structural proxy, not mapped faults)",
                       "data/processed/rasters/ene_lineament_density.tif", "supports" if ene > 0.05 else "neutral", "low",
                       "derived_proxy"))
    ev.append(Evidence("EVID_GAP_GSI", "data_gap", "No 1:50k GSI lithology / fault map, geochemistry or geophysics "
                       "available for the target", "https://bhukosh.gsi.gov.in (login required)", "gap", "high"))
    ev.append(Evidence("EVID_IBM_BALAGHAT", "mine_record",
                       "IBM MCDR (Nov-2024): MOIL Balaghat mine (182.3 ha) reports 13.58 Mt reserves + 11.29 Mt "
                       "resources (1-Apr-2024) - confirms an active Mn ore belt in this AOI",
                       _resource_ref()["MOIL_Balaghat_Mine"]["source"].split(", ")[-1], "supports", "high"))
    run.evidence += [e.__dict__ for e in ev]
    run.log("GeologicalEvidenceAgent", f"{sum(e.supports == 'supports' for e in ev)} supporting, "
            f"{sum(e.supports == 'gap' for e in ev)} gap item(s); on_strike={on_strike}",
            {"bearing_deg": bearing, "on_strike": on_strike, "dist_m": dist})
    # along-strike continuity is only meaningful near known mineralisation
    return {"on_strike": on_strike and dist < 3000, "dist_m": dist, "has_geochem": False, "has_geophysics": False,
            "has_drilling": False, "near_existing_lease": dist < 500}


def _geological_evidence_area(run: Run, t: dict, ctx: dict) -> dict:
    """Evidence for a target in an analysed area: only what is actually known about that place."""
    p = t["properties"]
    lon, lat = p["centroid"]
    near, dist = p.get("nearest_known_working"), p.get("dist_to_known_working_m")
    ev = []
    if near and dist is not None:
        ev.append(Evidence("EVID_NEAREST_WORKING", "mine_record",
                           f"Nearest known manganese working/deposit '{near['name']}' ({near['source']}"
                           f"{', ' + near['status'] if near.get('status') else ''}) is {dist:.0f} m away",
                           near.get("url") or "", "supports" if dist < 1500 else "neutral",
                           "high" if near["source"] == "USGS MRDS" else "medium"))
    else:
        ev.append(Evidence("EVID_NO_KNOWN_WORKING", "data_gap",
                           "No known manganese working or deposit within 15 km (OpenStreetMap, USGS MRDS)",
                           "https://mrdata.usgs.gov/mrds/", "gap", "medium"))
    on_strike = False
    if ctx["in_sausar"] and near and near.get("lon") is not None:
        bearing = _bearing_deg(near["lon"], near["lat"], lon, lat)
        on_strike = REGIONAL_STRIKE_DEG[0] <= bearing <= REGIONAL_STRIKE_DEG[1] and dist is not None and dist < 3000
        ev.append(Evidence("EVID_STRIKE", "geological_interpretation",
                           f"Target {'lies' if on_strike else 'does not lie'} along the Sausar ENE-WSW (N45-75E) "
                           f"ore-band strike from the nearest working (axial bearing {bearing:.0f} deg)",
                           "Published Balaghat/Sausar belt geology (ore band strike ~N60E)",
                           "supports" if on_strike else "neutral", "medium"))
    else:
        ev.append(Evidence("EVID_STRIKE_UNKNOWN", "data_gap",
                           "Regional ore-band strike is not encoded for this belt - structural continuity not assessed",
                           "", "gap", "medium"))
    lin = p.get("feature_means", {}).get("lineament_density")
    if lin is not None:
        ev.append(Evidence("EVID_LINEAMENT", "remote_sensing",
                           f"Mean DEM lineament density {lin:.3f} (structural proxy, not mapped faults)",
                           f"data/areas/{ctx['location_id']}/rasters/lineament_density.tif",
                           "supports" if lin > 0.15 else "neutral", "low", "derived_proxy"))
    ev.append(Evidence("EVID_GAP_GEOLOGY", "data_gap",
                       "No 1:50k lithology / fault map, geochemistry or geophysics loaded for this target",
                       "https://bhukosh.gsi.gov.in (login required)" if ctx["in_india"] else
                       "national geological survey of the country", "gap", "high"))
    prod = [d for d in ctx["deposits"] if d["development_status"] in ("Producer", "Past Producer")
            and d["distance_km"] <= 10]
    if prod:
        d0 = prod[0]
        ev.append(Evidence(f"EVID_MRDS_{d0['id']}", "mine_record",
                           f"USGS MRDS lists '{d0['name']}' ({d0['development_status'].lower()}) "
                           f"{d0['distance_km']:.1f} km from the area centre - a recorded manganese district",
                           d0["url"], "supports", "high"))
    run.evidence += [e.__dict__ for e in ev]
    run.log("GeologicalEvidenceAgent", f"{sum(e.supports == 'supports' for e in ev)} supporting, "
            f"{sum(e.supports == 'gap' for e in ev)} gap item(s); on_strike={on_strike}",
            {"on_strike": on_strike, "dist_m": dist, "nearest_known_working": near})
    big = dist if dist is not None else 1e9
    return {"on_strike": on_strike, "dist_m": big, "has_geochem": False, "has_geophysics": False,
            "has_drilling": False, "near_existing_lease": big < 500,
            "nearest_name": near["name"] if near else None}


def prospectivity_agent(run: Run, t: dict, ctx: dict) -> dict:
    p = t["properties"]
    card = _model_card()
    agree = abs(p["surface_analogue_score"] - p["geologic_setting_score"])
    verdict = card["validation_verdict"] if ctx["kind"] == "pilot" else "WEAK - transfer of the Bharweli model, unvalidated here"
    out = {"score": p["score"], "uncertainty": p["uncertainty"], "model_agreement_gap": agree,
           "validation_verdict": verdict, "drivers": p["top_positive_drivers"]}
    if True:                                   # the same model is used everywhere, so the test applies everywhere
        from ..locations import control_test
        ct = control_test()
        if ct["controls"] and not ct["passes"]:
            run.evidence.append(Evidence("EVID_CONTROL_TEST", "model_diagnostic", ct["text"][:300],
                                         "data/areas/* (CONTROL no-Mn areas)", "weakens", "high",
                                         "model_validation").__dict__)
    nov = p.get("novelty_mean_features_out_of_range")
    if nov is not None:
        run.evidence.append(Evidence(f"EVID_NOVELTY_{p['target_id']}", "model_diagnostic",
                                     f"On average {nov:.1f} of 24 features lie outside the Bharweli training range here"
                                     f" ({'unfamiliar ground - score is an extrapolation' if nov >= 3 else 'familiar ground'})",
                                     f"data/areas/{ctx['location_id']}/rasters/novelty.tif",
                                     "weakens" if nov >= 3 else "neutral", "high", "model_prediction").__dict__)
    run.evidence.append(Evidence(f"EVID_D2_{p['target_id']}", "model_output",
                                 f"Prospectivity percentile {p['score']:.3f} (+/-{p['uncertainty']:.3f}); surface model "
                                 f"{p['surface_analogue_score']:.2f} vs geologic-setting model {p['geologic_setting_score']:.2f}",
                                 f"model {p['model_version']}", "supports" if p["score"] > 0.9 else "neutral",
                                 "low" if verdict.startswith("WEAK") else "medium",
                                 "model_prediction").__dict__)
    run.log("ProspectivityAgent", f"score {p['score']:.3f}, model gap {agree:.2f}, validation: "
            f"{verdict.split(' - ')[0]}; top drivers "
            f"{[d['feature'] for d in p['top_positive_drivers'][:3]]}", out)
    return out


def resource_agent(run: Run, t: dict, geo: dict) -> dict:
    voi = _voi()
    run.log("ResourceAgent", "No subsurface data (drilling/assays) for this target -> no resource estimate possible. "
            f"D3 value-of-information study (synthetic): P10-P90 tonnage spread "
            f"{voi[0]['p90_p10_spread_pct']:.0f}% at {voi[0]['spacing_m'][0]} m spacing vs "
            f"{voi[-1]['p90_p10_spread_pct']:.0f}% at {voi[-1]['spacing_m'][0]} m", {"voi": voi})
    return {"resource_estimate": None, "voi": voi}


def planning_agent(run: Run, dq, geo, pr, res, ctx=None) -> dict:
    """Evidence ladder: recommend the cheapest action that resolves the largest uncertainty."""
    constraints, rationale = [], []
    weak_model = pr["validation_verdict"].startswith("WEAK")
    if dq["data_confidence"] == "low":
        action = "desk_review"
        rationale.append("Input data quality is low; fix data before field spend")
    elif not geo["has_geochem"]:
        if pr["score"] >= 0.93 and geo["on_strike"] and pr["model_agreement_gap"] < 0.15:
            action = "geochemical_sampling"
            rationale.append("High score, on regional ore-band strike and both models agree - test the surface with geochemistry")
        elif pr["score"] >= 0.9 and (geo["on_strike"] or geo["dist_m"] < 1500):
            action = "geological_mapping"
            rationale.append("Promising but only partly supported - map lithology/structure and take rock chips first")
        else:
            action = "field_verification"
            rationale.append("Anomaly is isolated from known mineralisation - ground-truth before any sampling program")
    elif not geo["has_geophysics"]:
        action = "ground_geophysics"
    elif not geo["has_drilling"]:
        action = "scout_drilling"
    else:
        action = "infill_drilling"
    if weak_model:
        rationale.append("Prospectivity model failed spatial validation between known workings - score is a weak prior only")
    if geo["near_existing_lease"]:
        constraints.append("Adjacent to MOIL Balaghat lease - coordinate with lessee; may be inside lease boundary"
                           if not ctx or ctx["kind"] == "pilot" else
                           f"Adjacent to the known working '{geo.get('nearest_name')}' - check mining-lease ownership "
                           "first; the target may be inside an existing lease")
    if ctx and ctx["kind"] == "area" and not ctx["in_india"]:
        rationale.append("Outside India - the model was trained on one Indian deposit, so the score is a very weak prior")
    if ctx and ctx["kind"] == "area" and not ctx["deposits"] and action != "desk_review":
        # no recorded manganese within 10 km: model similarity is the ONLY evidence, and it failed the
        # no-manganese control test -> do not spend on field work, start from geology records
        action = "desk_review"
        rationale.insert(0, "No manganese is recorded within 10 km, and the satellite model also flags look-alike "
                            "ground in places with no manganese (control test) - check geological maps and records "
                            "before any field work")
    constraints += ["Forest / land-use clearance and landowner consent required before ground work",
                    "Any drilling requires an approved exploration plan / prospecting licence"]
    run.log("PlanningAgent", f"proposed action: {action}", {"rationale": rationale, "constraints": constraints})
    return {"action": action, "rationale": rationale, "constraints": constraints}


def critic_agent(run: Run, plan: dict, geo: dict) -> dict:
    issues = []
    idx = EVIDENCE_LADDER.index(plan["action"])
    if plan["action"] in ("scout_drilling", "infill_drilling") and not geo["has_geochem"]:
        issues.append("Drilling proposed without surface geochemical confirmation - downgraded")
        plan["action"] = "geochemical_sampling"
    if idx > EVIDENCE_LADDER.index("geochemical_sampling") and not geo["has_geophysics"] and plan["action"] != "ground_geophysics":
        issues.append("Skipped geophysics step - downgraded")
        plan["action"] = "ground_geophysics"
    run.log("CriticAgent", "approved for human review" if not issues else f"{len(issues)} issue(s) corrected", {"issues": issues})
    return {"issues": issues}


def _llm_briefing(rec: dict) -> dict:
    """Optional plain-language briefing written by Claude from the logged evidence. Never changes decisions."""
    if os.environ.get("MN_ENABLE_LLM", "0") != "1":
        return {"status": "disabled", "text": None, "note": "set MN_ENABLE_LLM=1 and Anthropic credentials to enable"}
    try:
        import anthropic
    except ImportError:
        return {"status": "unavailable", "text": None, "note": "pip install anthropic"}
    client = anthropic.Anthropic()
    payload = {k: rec[k] for k in ("target_id", "action_type", "action_description", "rationale", "constraints",
                                   "uncertainty", "evidence")}
    try:
        resp = client.beta.messages.create(
            model="claude-opus-5-5",
            max_tokens=2000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low"},
            system=("You are writing a short briefing for an exploration geologist. Use ONLY the JSON evidence given. "
                    "Do not add facts, numbers or claims that are not in it. State the recommended action, why, what "
                    "evidence is missing, and the main uncertainty, in at most 150 words. Never imply manganese is "
                    "confirmed underground."),
            messages=[{"role": "user", "content": json.dumps(payload, default=str)}],
        )
    except anthropic.APIConnectionError as e:
        return {"status": "error", "text": None, "note": f"connection error: {e}"}
    except anthropic.RateLimitError:
        return {"status": "error", "text": None, "note": "rate limited"}
    except anthropic.APIStatusError as e:
        return {"status": "error", "text": None, "note": f"API error {e.status_code}"}
    if resp.stop_reason == "refusal":
        return {"status": "refused", "text": None, "note": "model declined"}
    text = "".join(b.text for b in resp.content if b.type == "text")
    return {"status": "ok", "text": text, "model": resp.model}


def run_recommendation(target_id: str, location_id: str = "pilot") -> dict:
    ctx = _context(location_id)
    t = ctx["targets"].get(target_id)
    if t is None:
        raise KeyError(target_id)
    run = Run(run_id=f"RUN_{uuid.uuid4().hex[:10]}", target_id=target_id,
              created_at=datetime.now(timezone.utc).isoformat())
    run.log("Orchestrator", f"location: {ctx['name']} ({location_id}); target {target_id}")
    dq = data_quality_agent(run, t, ctx)
    geo = geological_evidence_agent(run, t, ctx)
    pr = prospectivity_agent(run, t, ctx)
    res = resource_agent(run, t, geo)
    plan = planning_agent(run, dq, geo, pr, res, ctx)
    crit = critic_agent(run, plan, geo)
    conf = "low" if pr["validation_verdict"].startswith("WEAK") or dq["data_confidence"] == "low" else "medium"
    rec = {
        "recommendation_id": f"REC_{uuid.uuid4().hex[:10]}", "run_id": run.run_id, "target_id": target_id,
        "location_id": location_id, "location_name": ctx["name"],
        "study_area_id": STUDY_AREA_ID if location_id == "pilot" else location_id,
        "action_type": plan["action"], "action_description": ACTIONS[plan["action"]],
        "rationale": plan["rationale"], "constraints": plan["constraints"],
        "evidence_ids": [e["evidence_id"] for e in run.evidence], "evidence": run.evidence,
        "uncertainty": {"prospectivity_score": pr["score"], "score_uncertainty": pr["uncertainty"],
                        "overall_confidence": conf, "critic_issues": crit["issues"]},
        "assumptions": ["Spectral indices are proxies, not mineral identification",
                        "Background pixels are unlabelled, not verified barren"],
        "status": "PENDING_HUMAN_REVIEW", "reviewer": None, "review_comment": None,
        "agent_version": AGENT_VERSION, "model_version": t["properties"]["model_version"],
        "dataset_version": t["properties"]["dataset_version"], "created_at": run.created_at,
        "audit_trail": run.steps,
    }
    rec["briefing"] = _llm_briefing(rec)
    (RUNS / f"{rec['recommendation_id']}.json").write_text(json.dumps(rec, indent=2, default=str))
    return rec


def review(recommendation_id: str, decision: str, reviewer: str, comment: str = "") -> dict:
    if decision not in ("APPROVED", "REJECTED", "NEEDS_MORE_EVIDENCE"):
        raise ValueError("decision must be APPROVED, REJECTED or NEEDS_MORE_EVIDENCE")
    p = RUNS / f"{recommendation_id}.json"
    rec = json.loads(p.read_text())
    rec.update({"status": decision, "reviewer": reviewer, "review_comment": comment,
                "reviewed_at": datetime.now(timezone.utc).isoformat()})
    rec["audit_trail"].append({"agent": "HumanReviewer", "at": rec["reviewed_at"],
                               "finding": f"{decision} by {reviewer}", "data": {"comment": comment}})
    p.write_text(json.dumps(rec, indent=2, default=str))
    return rec


def get_recommendation(recommendation_id: str) -> dict:
    return json.loads((RUNS / f"{recommendation_id}.json").read_text())


def list_recommendations(location_id: str | None = None) -> list[dict]:
    out = []
    for p in sorted(RUNS.glob("REC_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        r = json.loads(p.read_text())
        lid = r.get("location_id", "pilot")          # runs made before locations existed belong to the pilot
        if location_id and lid != location_id:
            continue
        out.append({k: r[k] for k in ("recommendation_id", "target_id", "action_type", "status", "created_at")}
                   | {"location_id": lid})
    return out


if __name__ == "__main__":
    for tid in list(_targets())[:5]:
        r = run_recommendation(tid)
        print(f"{tid}: {r['action_type']:22s} conf={r['uncertainty']['overall_confidence']:6s} "
              f"rationale={r['rationale'][0]}")
