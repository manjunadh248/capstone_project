"""Contract + sanity tests. Run after `python run_pipeline.py`:  pytest -q"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mn_platform.api import app

c = TestClient(app)


def test_health():
    assert c.get("/health").json()["status"] == "ok"


def test_dataset_manifest_contract():
    m = c.get("/v1/exploration/datasets/latest").json()
    for k in ("dataset_version", "study_area_id", "created_at", "sources", "layers", "crs",
              "spatial_extent", "feature_schema", "qc_summary"):
        assert k in m
    assert all(l["crs"] == "EPSG:32644" and len(l["sha256"]) == 64 for l in m["layers"])


def test_layers_are_georeferenced_real_data():
    import rasterio
    from mn_platform.shared.config import RASTERS
    with rasterio.open(RASTERS / "B04.tif") as r:
        assert r.crs.to_epsg() == 32644 and r.transform.a == 20.0
        a = r.read(1)
    v = a[np.isfinite(a)]
    assert 0.0 < np.percentile(v, 50) < 0.4          # plausible surface reflectance


def test_qc_can_fail():
    qc = c.get("/v1/exploration/qc").json()
    assert qc["checks"]["geology_vectors_present"]["status"] == "FAIL"   # honest gap is reported


def test_target_contract():
    g = c.get("/v1/prospectivity/targets").json()
    p = g["features"][0]["properties"]
    for k in ("target_id", "study_area_id", "score", "score_semantics", "uncertainty", "evidence_ids",
              "model_version", "dataset_version"):
        assert k in p
    assert 0 <= p["score"] <= 1


def test_resource_estimate_close_to_synthetic_truth():
    r = c.post("/v1/resources/estimate", json={"n_real": 20}).json()
    assert r["data_status"] == "SYNTHETIC_TEST_DATA"
    assert abs(r["validation_vs_synthetic_truth"]["ore_tonnes_error_pct"]) < 10
    assert r["qa_report"]["duplicates_removed"] == 2 and r["qa_report"]["out_of_range_flagged"]


def test_agents_never_recommend_drilling_without_geochem_and_require_review():
    tid = c.get("/v1/prospectivity/targets").json()["features"][0]["properties"]["target_id"]
    r = c.post("/v1/agents/recommendations/run", json={"target_id": tid}).json()
    assert r["status"] == "PENDING_HUMAN_REVIEW"
    assert r["action_type"] not in ("scout_drilling", "infill_drilling")
    rv = c.post(f"/v1/agents/recommendations/{r['recommendation_id']}/review",
                json={"decision": "NEEDS_MORE_EVIDENCE", "reviewer": "test", "comment": "x"}).json()
    assert rv["status"] == "NEEDS_MORE_EVIDENCE" and rv["audit_trail"][-1]["agent"] == "HumanReviewer"


def test_forecast_contract_and_separation_of_observed_vs_forecast():
    f = c.post("/v1/production/forecast", json={}).json()
    row = f["forecasts"][0]
    for k in ("forecast_id", "geography", "commodity_basis", "horizon", "period", "supply_value", "demand_value",
              "shortfall_value", "unit", "interval_lower", "interval_upper", "scenario_id", "assumptions",
              "model_version"):
        assert k in row
    assert all(h["value_type"] == "observed" for h in f["history"])
    assert all(x["value_type"] == "forecast" for x in f["forecasts"])
    pess = [x for x in f["forecasts"] if x["scenario_id"] == "pessimistic"]
    base = [x for x in f["forecasts"] if x["scenario_id"] == "baseline"]
    assert pess[-1]["supply_value"] < base[-1]["supply_value"]


def test_layer_png_renders():
    r = c.get("/v1/exploration/layers/prospectivity_combined.png?cmap=magma")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"


# ---------------------------------------------------------------- added: real drillholes, area scan, IMYB 2023
def test_drillhole_upload_round_trip_recovers_plane_and_tonnage():
    """Example tables (synthetic deposit placed in real UTM coords, holes at -60) -> fitted plane + estimate."""
    t = {k: c.get(f"/v1/resources/template/{k}.csv").text for k in ("collar", "survey", "assay")}
    r = c.post("/v1/resources/estimate-drillholes",
               json={"collar_csv": t["collar"], "assay_csv": t["assay"], "survey_csv": t["survey"], "n_real": 20})
    assert r.status_code == 200, r.text
    j = r.json()
    g = j["deposit_geometry"]
    assert j["data_status"] == "USER_SUPPLIED_DRILLHOLES" and j["validation_vs_synthetic_truth"] is None
    assert abs(g["dip_deg"] - 75) < 2 and abs((g["dip_direction_deg"] - 330 + 180) % 360 - 180) < 3
    from mn_platform.d3_resources.estimate import synthetic_truth, truth_totals
    truth = truth_totals(synthetic_truth())["ore_tonnes"]
    assert abs(j["estimate"]["ore_tonnes"] - truth) / truth < 0.10
    assert j["qa_report"]["duplicates_removed"] == 2 and len(j["qa_report"]["out_of_range_flagged"]) == 1


def test_drillhole_upload_rejects_bad_tables():
    r = c.post("/v1/resources/estimate-drillholes", json={"collar_csv": "a,b\n1,2", "assay_csv": "hole_id,from_m\nX,0"})
    assert r.status_code == 422


def test_transfer_scoring_reproduces_bharweli_and_flags_novelty():
    """Scoring Bharweli's own features with the transfer path must give Bharweli-like percentiles."""
    from mn_platform.d1_data.features import compute_features
    from mn_platform.d2_prospectivity.area_scan import reference, score_features
    feats = compute_features()
    ref = reference()
    sc = score_features(feats, ref=ref)
    C = sc["combined"]
    frac = np.nanmean(C >= ref["target_threshold"])
    assert 0.01 < frac < 0.08                          # ~3 % by construction (edges differ slightly)
    assert np.nanmedian(sc["novelty"]) < 1             # home ground is familiar
    shifted = {k: (v + 400 if k == "elevation_m" else v * 3 if k == "B02" else v) for k, v in feats.items()}
    assert np.nanmean(score_features(shifted, ref=ref)["novelty"]) > np.nanmean(sc["novelty"])


def test_area_ids_are_safe():
    from mn_platform.d2_prospectivity.area_scan import safe_area_id
    with pytest.raises(ValueError):
        safe_area_id("../../etc")
    assert c.get("/v1/areas/AREA_does_not_exist").status_code == 404
    assert c.post("/v1/areas/scan", json={"lat": 85.0, "lon": 0.1}).status_code == 422   # beyond Sentinel-2 land grid


def test_production_panel_uses_imyb_2023():
    import pandas as pd
    from mn_platform.shared.config import REFERENCE
    df = pd.read_csv(REFERENCE / "production_panel.csv")
    row = df[(df.fiscal_year == "2022-23") & (df.entity == "All_India") & (df.metric == "production_ore")].iloc[0]
    assert row.value_tonnes == 2826964 and "2023" in row.source
    h = {x["period"]: x for x in c.post("/v1/production/forecast", json={}).json()["history"]}
    assert abs(h["2022-23"]["demand"] - 7.46e6) < 0.02e6     # IBM: apparent consumption ~7.46 Mt


# ---------------------------------------------------------------- find Mn from the user's own images
def test_upload_requirements_ask_for_three_products():
    r = c.get("/v1/uploads/requirements").json()
    assert [g["group"] for g in r["requirements"]["groups"]] == ["sentinel2", "sentinel1", "dem"]
    assert sum(s["required"] for s in r["slots"].values()) == 10          # 7 S2 bands + VV + VH + DEM


def test_upload_band_detection_from_file_names():
    from mn_platform.d2_prospectivity.image_upload import detect_slot
    assert detect_slot("S2A_MSIL2A_x.SAFE/GRANULE/L2A_T44QMJ/IMG_DATA/R20m/T44QMJ_20251105T050941_B8A_20m.jp2") is None
    assert detect_slot("T44QMJ_20251105T050941_B08_10m.jp2") == "s2_B08"
    assert detect_slot("2025-11-05_Sentinel-2_L2A_B04_(Raw).tiff") == "s2_B04"
    assert detect_slot("T44QMJ_20251105T050941_SCL_20m.jp2") == "s2_SCL"
    assert detect_slot("S1A_IW_20251108_RTC20_G_gpuned_VH.tif") == "s1_VH"
    assert detect_slot("copernicus_glo30_dem.tif") == "dem"
    assert detect_slot("S1_VH_VV_ratio.tif") is None                     # ambiguous -> user picks slot


def test_upload_rejects_photos_and_blocks_analysis_until_complete(tmp_path):
    import shutil
    from mn_platform.shared.config import AREAS
    s = c.post("/v1/uploads", json={"lat": 21.848, "lon": 80.226, "half_size_km": 1}).json()
    sid = s["session_id"]
    try:
        assert s["ready"] is False and len(s["missing"]) == 10
        r = c.post(f"/v1/uploads/{sid}/files", files=[("files", ("site_photo.jpg", b"\xff\xd8\xff", "image/jpeg"))]).json()
        assert r["results"][0]["ok"] is False and "photo" in r["results"][0]["error"]
        assert c.post(f"/v1/uploads/{sid}/analyse", json={}).status_code == 422
        assert c.get("/v1/uploads/AREA_UP_..%2F..").status_code in (404, 422)
    finally:
        shutil.rmtree(AREAS / sid, ignore_errors=True)


# ---------------------------------------------------------------- known Mn locations by place name
def test_place_suggest_is_local_and_matches_prefixes():
    s = c.get("/v1/places/suggest", params={"q": "bal"}).json()
    assert any(e["label"].lower().startswith("bal") for e in s) and all(e["count"] >= 1 for e in s)
    assert c.get("/v1/places/suggest", params={"q": "b"}).json() == []


def test_place_search_returns_ranked_checked_deposits():
    r = c.get("/v1/places/search", params={"q": "Balaghat"}).json()
    res = r["results"]
    assert 1 <= len(res) <= 10 and r["matched_by"] in ("district", "state", "deposit name", "nearby")
    assert all(x["location_status"] != "conflict" and x["source"] == "USGS MRDS" for x in res)
    rank = {"Producer": 0, "Past Producer": 1, "Prospect": 2, "Occurrence": 3}
    ranks = [rank.get(x["development_status"], 4) for x in res]
    assert ranks == sorted(ranks)
    assert all(15 < x["lat"] < 25 and 76 < x["lon"] < 84 for x in res)   # Balaghat is in central India


def test_place_search_never_offers_wrong_state_coordinates():
    from mn_platform.d1_data.known_deposits import catalogue
    bad = [r for r in catalogue()["records"] if r["location_status"] == "conflict"]
    r = c.get("/v1/places/search", params={"q": "Andhra Pradesh"}).json()
    assert not {x["id"] for x in r["results"]} & {b["id"] for b in bad}


def test_place_search_works_worldwide_with_checked_locations():
    r = c.get("/v1/places/search", params={"q": "South Africa"}).json()
    assert r["matched_by"] == "country" and len(r["results"]) == 10
    assert all(x["country"] == "South Africa" and x["location_status"] != "conflict" for x in r["results"])
    assert any("Kalahari" in x["name"] for x in r["results"])
    r = c.get("/v1/places/search", params={"q": "Arkansas"}).json()        # name-only hits elsewhere are dropped
    assert all(x["state"] in ("Arkansas", None) for x in r["results"])
    s = c.get("/v1/places/suggest", params={"q": "polk"}).json()
    assert any(e["kind"] == "district" and "," in e["query"] for e in s)  # "Polk, <state>" disambiguates


def test_upload_session_outside_india_is_allowed():
    import shutil
    from mn_platform.shared.config import AREAS
    s = c.post("/v1/uploads", json={"lat": -27.2, "lon": 22.9, "half_size_km": 1}).json()   # Kalahari field
    try:
        assert s["grid"]["crs"] == "EPSG:32734"                         # southern-hemisphere UTM zone 34
    finally:
        shutil.rmtree(AREAS / s["session_id"], ignore_errors=True)


# ---------------------------------------------------------------- locations: every module follows the searched place
def test_locations_list_and_pilot_contract():
    ls = c.get("/v1/locations").json()
    assert ls[0]["location_id"] == "pilot" and ls[0]["in_india"] is True
    ov = c.get("/v1/locations/pilot/overview").json()
    for k in ("location", "qc", "sources", "known_gaps", "known_deposits", "n_layers"):
        assert k in ov
    t = c.get("/v1/locations/pilot/targets").json()
    p = t["features"][0]["properties"]
    for k in ("target_id", "score", "uncertainty", "surface_analogue_score", "geologic_setting_score", "priority",
              "top_positive_drivers", "dist_to_known_working_m"):
        assert k in p
    assert c.get("/v1/locations/AREA_does_not_exist/overview").status_code == 404
    assert c.get("/v1/locations/..%2F..%2Fetc/overview").status_code in (404, 422)


def test_agents_follow_the_location():
    t = c.get("/v1/locations/pilot/targets").json()["features"][0]["properties"]["target_id"]
    r = c.post("/v1/agents/recommendations/run", json={"target_id": t}).json()        # default = pilot, unchanged
    assert r["location_id"] == "pilot" and any("IBM" in e["claim"] for e in r["evidence"])
    areas = [x for x in c.get("/v1/locations").json() if x["kind"] == "area" and x.get("n_hotspots")]
    if not areas:
        pytest.skip("no analysed area available")
    a = areas[0]["location_id"]
    hs = c.get(f"/v1/locations/{a}/targets").json()["features"][0]["properties"]["target_id"]
    r = c.post("/v1/agents/recommendations/run", json={"target_id": hs, "location_id": a}).json()
    assert r["location_id"] == a and not any("IBM MCDR" in e["claim"] for e in r["evidence"])   # no Bharweli claims
    assert all(x["location_id"] == a for x in c.get("/v1/agents/recommendations", params={"location_id": a}).json())


# ---------------------------------------------------------------- honesty: manganese only from recorded evidence
def test_manganese_answer_comes_from_records_not_the_model():
    ov = c.get("/v1/locations/pilot/overview").json()
    assert ov["mn_status"]["status"] == "recorded"                       # Bharweli/Balaghat: real mines
    ct = ov["control_test"]
    assert set(ct) >= {"passes", "text", "controls", "manganese_areas"}
    p = c.get("/v1/locations/pilot/point", params={"lat": 21.83, "lon": 80.19}).json()
    assert {"recorded_manganese", "nearest_recorded_manganese", "similarity", "inside_area"} <= set(p)


def test_no_field_work_where_no_manganese_is_recorded():
    areas = [x for x in c.get("/v1/locations").json() if x["kind"] == "area" and x.get("n_hotspots")]
    empty = [a for a in areas if c.get(f"/v1/locations/{a['location_id']}/overview").json()["mn_status"]["status"] == "none_recorded"]
    if not empty:
        pytest.skip("no analysed area without recorded manganese")
    a = empty[0]["location_id"]
    hs = c.get(f"/v1/locations/{a}/targets").json()["features"][0]["properties"]["target_id"]
    r = c.post("/v1/agents/recommendations/run", json={"target_id": hs, "location_id": a}).json()
    assert r["action_type"] == "desk_review"


# ---------------------------------------------------------------- image packages (India): folder + zip -> analysis
def test_packages_india_only_and_listed():
    r = c.post("/v1/packages", json={"name": "outside", "lat": 51.5, "lon": -0.12})
    assert r.status_code == 422                                  # London: outside India
    assert c.post("/v1/packages", json={"name": "!!!", "lat": 21.4, "lon": 79.3}).status_code == 422   # bad name
    assert isinstance(c.get("/v1/packages").json(), list)
    assert c.get("/v1/packages/does_not_exist").status_code == 404


def test_package_from_project_folder_feeds_the_analysis():
    import shutil
    from mn_platform.shared.config import AREAS
    pk = c.get("/v1/packages").json()
    if not pk:
        pytest.skip("no image package in image_packages/")
    r = c.post("/v1/uploads/from-package", json={"name": pk[0]["name"]}).json()
    try:
        assert r["session"]["ready"] is True and sum(x["ok"] for x in r["results"]) >= 10
    finally:
        shutil.rmtree(AREAS / r["session"]["session_id"], ignore_errors=True)
