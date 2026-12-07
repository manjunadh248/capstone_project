# Manganese Exploration Intelligence Platform — Bharweli pilot

An end-to-end decision-support system for manganese exploration around the MOIL Balaghat mine at Bharweli (Balaghat district, Madhya Pradesh). It covers five objectives: multimodal data, explainable prospectivity, resource estimation, agentic exploration recommendations and production scenarios.

> Decision support only. Prospectivity scores are model rankings, not proof that manganese is present. Resource figures from this platform come from **synthetic test data** until real drillhole data is supplied. Every field or drilling action requires a geologist's approval.

## Quick start

```bash
pip install -r requirements.txt
python run_pipeline.py                 # downloads real satellite windows (~10 MB) and builds everything
uvicorn mn_platform.api:app --port 8000
# open http://127.0.0.1:8000/  (dashboard)   or  http://127.0.0.1:8000/docs  (API)
pytest -q tests                        # 14 contract and sanity tests
```

Optional: plain-language agent briefings written by Claude. Set `MN_ENABLE_LLM=1` and Anthropic credentials. Decisions stay deterministic either way; the LLM only summarises evidence that has already been logged.

## What each module does and what data it uses

| # | Module | Data | Real or synthetic |
|---|--------|------|-------------------|
| 1 | `d1_data`: acquisition and features on a shared 20 m UTM-44N grid | Sentinel-2 L2A Q4-2025 (16 scenes, SCL-masked median); Sentinel-1 RTC (16 scenes); Copernicus DEM GLO-30; OSM mapped workings | **Real**, streamed from public STAC catalogues (Earth Search and Planetary Computer) |
| 2 | `d2_prospectivity`: positive-unlabelled LogReg / RF / XGBoost ensemble with SHAP, leave-one-working-out spatial validation; `area_scan.py` applies it to any new area | D1 features (absolute elevation excluded, see finding 6). Positives = the 2 OSM-mapped Mn workings | Real inputs. **Validation verdict: WEAK** (see below) |
| 3 | `d3_resources`: assay QA, intercept compositing, variograms, 2D accumulation kriging, conditional simulation (P10/P50/P90), drilling value of information; `drillholes.py` ingests real collar/survey/assay CSVs | Synthetic tabular orebody shaped on the published Balaghat geometry (strike ~N60E, dip ~75° NW), **or your uploaded drillholes** | Synthetic by default (`SYNTHETIC_TEST_DATA`); `USER_SUPPLIED_DRILLHOLES` when real tables are uploaded. Real IBM-declared reserves are shown separately |
| 4 | `d4_agents`: DataQuality, GeologicalEvidence, Prospectivity, Resource, Planning and Critic agents, then human review | Outputs of D1–D3 plus an evidence registry with sources | Deterministic, auditable; status always `PENDING_HUMAN_REVIEW` |
| 5 | `d5_production`: log-linear trends with bootstrap intervals; 4 scenarios; import dependence and shortfall | IBM Indian Minerals Yearbook 2021/2022/2023 tables (to 2022-23); Ministry of Mines provisional FY24–FY25 (flagged); MOIL press and annual reports | **Real**, every figure cited in `data/reference/production_panel.csv` |

Shared identifiers (`study_area_id`, `dataset_version`, `model_version`, `target_id`, `recommendation_id`, `forecast_id`) follow the team-lead playbook's schemas.

## Key findings so far

1. **The earlier Drive version's rasters were simulated.** `services/developer_1/app/pipeline.py` generates every layer from a straight "fault" line through the mine, yet the manifest marks the sources as `public_downloaded` and the QC flags them PASS. A model trained on those layers just relearns the line. This version replaces all of them with real, georeferenced data.
2. **Corrections to reference data:**
   - Per IBM's inspection report (Nov 2024), the MOIL Balaghat mine lease is **182.3004 ha**, not 183.0895 ha.
   - The same report gives **reserves of 13.58 Mt and resources of 11.29 Mt** (1 April 2024), and **382,383 t ROM** mined in 2023-24.
   - The all-India and MP production figures now come from IBM tables.
   - The earlier per-mine "Bharweli" time series could not be verified and was dropped.
3. **Satellite-only prospectivity does not generalise yet.** With one known working held out, the best mean AUC is about 0.71 for the surface model and 0.56 for the terrain/structure model. Two training sites and no lithology data are not enough. Treat the targets as hypotheses to check in the field, ranked by the agent's evidence ladder.
4. **Resource workflow check:** at 100 m × 80 m spacing the kriged ore tonnage is within ~3.5% of the synthetic truth. Value of information: the P10–P90 tonnage spread falls from ~22% (18 holes) to ~6% (72 holes) to ~2% (264 holes). Simulated intervals are slightly too narrow because geometry and variogram uncertainty are ignored, which is a known limitation.
5. **Supply outlook (India, ore tonnes):** domestic production covers roughly a third of demand. Imports close the gap in the baseline, optimistic and disruption scenarios. The pessimistic scenario shows an unmet shortfall from 2026-27.

6. **Model v2 drops absolute elevation.** Elevation was the 2nd–3rd strongest driver in v1, yet it only says how high the Bharweli mine sits. Removing it barely changed validation (surface AUC 0.714 → 0.713; terrain 0.556 → 0.535) and it lets the model be applied elsewhere (at Ukwa, 100% of pixels were outside Bharweli's elevation range).
7. **Supply data now runs to 2022-23 from IBM (IMYB 2023):** production 2.83 Mt, imports 4.64 Mt, exports 1.6 kt. The computed apparent consumption (7.47 Mt) matches IBM's own figure (7.46 Mt). Import capacity is anchored on the highest official imports (6.50 Mt, 2021-22), because the 2022-23 fall reflected lower demand. The shortfall still appears only in the pessimistic scenario.

## Scanning a new area (where to look, not how much)

Dashboard → **Scan a new area**: click a point anywhere in India, choose 4–16 km, and press Scan (2–4 min). From the command line: `python -m mn_platform.d2_prospectivity.area_scan <lat> <lon> [half_km]`.

- The same real Sentinel-2 / Sentinel-1 / DEM data is downloaded and the 23 features computed.
- Every pixel is scored by the 30 Bharweli models. Each score is expressed as a **percentile of Bharweli's own score distribution**, so an area with nothing Bharweli-like does not get "hot spots" by construction (Bharweli has 3% above the target threshold by definition).
- **Novelty** counts features outside the Bharweli range at each pixel; a high value means the model is extrapolating.
- OSM quarries in the area are looked up; any tagged manganese become a sanity check.
- **It cannot give tonnage.** No satellite measures ore below the surface. Upload drillholes for that.

## Estimating tonnage from real drillholes

Dashboard → **Resources → Upload real drillholes** (or `POST /v1/resources/estimate-drillholes`). Provide:

| Table | Columns (aliases accepted, e.g. `BHID`, `East`, `Mn%`) |
|---|---|
| collar (required) | hole_id, x, y, z, azimuth, dip, depth (or lon, lat instead of x, y) |
| assay (required) | hole_id, from_m, to_m, mn_pct, density_t_m3 (density optional; default 3.6 t/m³) |
| survey (optional) | hole_id, depth_m, azimuth, dip |

The holes are desurveyed, and the ore plane is fitted through the ore intercepts (or you give strike/dip). Downhole lengths are converted to true thickness, then the same QA → compositing → kriging → simulation pipeline runs. Blocks further than one typical hole spacing from data are not counted. Example tables: `/v1/resources/template/{collar,survey,assay}.csv`. Uploading them recovers the test deposit's plane (240°/75°) and tonnage within ~2%.

**Where real borehole data can come from:** GSI's National Geoscience Data Repository (ngdr.gov.in, free registration, unpublished GSI exploration reports incl. Balaghat–Ukwa); NMET/NMEDT G2–G4 block reports; a data request to MOIL; GSI Bulletin (1973) on the Balaghat–Ukwa area. Public IBM inspection reports give only borehole counts, not assays.

## Data the team still needs (biggest improvements first)

| Need | Where | Unlocks |
|------|-------|---------|
| GSI 1:50k lithology and structure (faults, Mansar Fm contacts) | bhukosh.gsi.gov.in (free registration) → put files in `data/reference/geology/` | Real geological features; much better D2 validation |
| NGCM stream-sediment geochemistry, aeromagnetic grids | GSI / NGDR portal | Geochemical and geophysical evidence for D2 and D4 |
| More verified Mn occurrences (MRDS has none here; GSI mineral occurrence layer) | Bhukosh, district survey report | More training sites; meaningful spatial CV |
| Collar, survey, assay and density tables (any Sausar-belt Mn deposit) | MOIL (data request), published theses | Swap synthetic data out of D3; same columns as `synthetic_drillholes()` |
| IBM IMYB 2024 Manganese chapter (when published) | ibm.gov.in | Replace the provisional FY24/FY25 figures in D5 |

## Layout

```
mn_platform/shared/      config (AOI, grid, IDs), raster I/O
mn_platform/d1_data/     acquire.py (real downloads), features.py (indices, QC, manifest)
mn_platform/d2_prospectivity/model.py, area_scan.py (new-area transfer)
mn_platform/d3_resources/estimate.py, drillholes.py (real CSV ingestion)
mn_platform/d4_agents/agents.py
mn_platform/d5_production/forecast.py
mn_platform/api.py       FastAPI gateway (all /v1/... endpoints + dashboard)
dashboard/index.html     Leaflet + Plotly UI
data/reference/          cited source tables (production panel, IBM resource figures, OSM workings)
tests/                   contract tests
```

## Sources

- Sentinel-2 L2A: Element84 Earth Search STAC (AWS Open Data). Copernicus Sentinel data, 2025.
- Sentinel-1 RTC: Microsoft Planetary Computer `sentinel-1-rtc`.
- Copernicus DEM GLO-30: © DLR / Airbus, provided under the Copernicus DEM licence.
- Mine workings: © OpenStreetMap contributors (ODbL), way 101272720.
- IBM MCDR inspection report, Balaghat mine 40MPR01002 (inspected 28/11/2024).
- IBM Indian Minerals Yearbook 2021, 2022 and 2023 (62nd ed., Jan 2025), Manganese Ore chapters.
- Ministry of Mines provisional production statements for FY24–FY25 (as reported in the press, May 2025).
- MOIL production releases FY21–FY25 (AGM transcript, annual report, press).
