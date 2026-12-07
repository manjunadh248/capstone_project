# Manganese Exploration Intelligence Platform: complete explanation

**Project:** Manganese Agentic AI, pilot area Bharweli (MOIL Balaghat mine), Balaghat district, Madhya Pradesh
**Folder:** `d:\capstone_project`
**Last updated:** 16 November 2026

This document explains the whole project in plain language:
- what problem it solves;
- what each of the five objectives asks for;
- how each one was implemented, step by step;
- what data it uses and what results it gives;
- how to run it;
- what its honest limits are.

---

## Contents

1. [The project in one page](#1-the-project-in-one-page)
2. [How the five objectives fit together](#2-how-the-five-objectives-fit-together)
3. [The study area and the shared grid](#3-the-study-area-and-the-shared-grid)
4. [Objective 1: Multimodal data platform (D1)](#4-objective-1-multimodal-data-platform-d1)
5. [Objective 2: Explainable prospectivity mapping (D2)](#5-objective-2-explainable-prospectivity-mapping-d2)
6. [Extra tool: scanning a new area](#6-extra-tool-scanning-a-new-area)
7. [Objective 3: Resource estimation (D3)](#7-objective-3-resource-estimation-d3)
8. [Objective 4: Agentic exploration and drilling recommendations (D4)](#8-objective-4-agentic-exploration-and-drilling-recommendations-d4)
9. [Objective 5: Scenario-based production prediction (D5)](#9-objective-5-scenario-based-production-prediction-d5)
10. [The API (backend)](#10-the-api-backend)
11. [The dashboard (user interface)](#11-the-dashboard-user-interface)
12. [How to run the project](#12-how-to-run-the-project)
13. [Tests: how we know it works](#13-tests-how-we-know-it-works)
14. [Data sources](#14-data-sources)
15. [Important findings and corrections](#15-important-findings-and-corrections)
16. [Limitations, and what would make it better](#16-limitations-and-what-would-make-it-better)
17. [Frequently asked questions](#17-frequently-asked-questions)
18. [Glossary](#18-glossary)
19. [File-by-file map](#19-file-by-file-map)

---

## 1. The project in one page

**The problem.** Finding new manganese ore is slow and expensive. A geologist has to decide:
- where to look;
- how much ore might be there;
- what to do next (map, sample, or drill);

and the government and industry want to know whether India will produce enough manganese.

**What we built.** A decision-support platform that answers those four questions, one module per objective.

| # | Objective | The question it answers | Module |
|---|-----------|-------------------------|--------|
| 1 | Multimodal data platform | What do we know about the ground? | `mn_platform/d1_data/` |
| 2 | Explainable prospectivity mapping | Where is manganese most likely? Why? | `mn_platform/d2_prospectivity/` |
| 3 | Resource estimation | How much ore, at what grade, how certain? | `mn_platform/d3_resources/` |
| 4 | Agentic exploration and drilling recommendations | What should we do next at each target? | `mn_platform/d4_agents/` |
| 5 | Scenario-based production prediction | Will India's supply meet demand? | `mn_platform/d5_production/` |

Everything is served by one backend, `mn_platform/api.py` (FastAPI). It is shown in one web dashboard, `dashboard/index.html`, at http://127.0.0.1:8000/.

**Three rules followed everywhere:**
1. **Real data where it exists, clearly labelled test data where it doesn't.** The satellite data and the production statistics are real. The resource module runs on a synthetic test deposit until real borehole data is uploaded, and every output says so.
2. **Every result is explainable.** It shows which features drove a score, which evidence supported a recommendation, and which source each number came from.
3. **A human decides.** The system only recommends. Every action has the status `PENDING_HUMAN_REVIEW` until a geologist approves or rejects it.

---

## 2. How the five objectives fit together

```
             ┌──────────────────────────────────────────────┐
             │  D1  DATA                                    │
             │  Sentinel-2 + Sentinel-1 + DEM + OSM mines   │
             │  → 24 feature layers on one 20 m grid        │
             └───────────────┬──────────────────────────────┘
                             │ feature table (one row per pixel)
                             ▼
             ┌──────────────────────────────────────────────┐
             │  D2  PROSPECTIVITY ("where?")                │
             │  30 ML models → score map + 15 targets       │
             │  + SHAP explanation for each target          │
             └───────────────┬──────────────────────────────┘
                             │ targets with score, uncertainty, drivers
                             ▼
 ┌────────────────────┐   ┌──────────────────────────────────────────────┐
 │ D3 RESOURCES       │──►│  D4  AGENTS ("what next?")                   │
 │ ("how much?")      │   │  DataQuality → GeologicalEvidence →          │
 │ kriging + P10/P90  │   │  Prospectivity → Resource → Planning →       │
 │ + value of drilling│   │  Critic → HUMAN REVIEW                       │
 └────────────────────┘   └──────────────────────────────────────────────┘

             ┌──────────────────────────────────────────────┐
             │  D5  PRODUCTION (all-India supply vs demand) │
             │  IBM statistics → trend + 4 scenarios        │
             └──────────────────────────────────────────────┘
```

- D1 feeds D2, and D2 feeds D4.
- D3 feeds D4 with the "value of more drilling" numbers.
- D5 stands on its own, because it works at national level.

The one command `python run_pipeline.py` runs D1 → D2 → D3 (value of information) → D4 in order.

---

## 3. The study area and the shared grid

**File:** `mn_platform/shared/config.py`

- **Anchor:** the OpenStreetMap outline of the Bharweli mine (OSM way **101272720**, "Bharveli Manganese Mines Balaghat", operator MOIL).
- **Area of interest (AOI):** that outline plus a **5 km buffer** all round, about 10.6 × 11 km.
- **Coordinate system:** UTM zone 44N (EPSG:32644), which uses metres, so distances and areas are correct.
- **Grid:** **20 m pixels**, 529 columns × 548 rows. **226,327 pixels** fall inside the AOI.
- **Why one shared grid?** Every layer from every satellite is resampled onto exactly this grid. Pixel (row 100, column 200) is then the same 20 m square of ground in every layer, so the layers can be stacked and compared.
- **Shared identifiers** used by every module:
  - `study_area_id = BHARWELI_PILOT_01`
  - `dataset_version = d1-real-v1.0.0`
  - model versions, target ids (`TGT_001` …), recommendation ids (`REC_…`) and forecast ids (`FCST_…`).

For the new-area scan (section 6), the same code builds a grid around any point, in that point's own UTM zone.

---

## 4. Objective 1: Multimodal data platform (D1)

### What the objective asks
Collect different kinds of data about the ground (optical satellite, radar satellite, terrain, known mines), put them on one common grid, check their quality, and publish them with a record of where everything came from.

### How it was implemented

**Step 1: Download real satellite data.** File: `mn_platform/d1_data/acquire.py`. Only the small window around the AOI is streamed from each image, so the download is about 10 MB instead of gigabytes.

| Data | Source | What we take | What it tells a geologist |
|------|--------|--------------|---------------------------|
| **Sentinel-2 L2A** (optical) | Element84 Earth Search (AWS open data) | 16 scenes, Oct–Dec 2025, cloud < 20%; bands B02, B03, B04, B05, B08, B11, B12 | Colour and infrared reflectance: iron oxides, clays, vegetation, bare rock |
| **Sentinel-1 RTC** (radar) | Microsoft Planetary Computer | 16 scenes, same months, one orbit direction; VV and VH | Surface roughness and moisture, through cloud |
| **Copernicus DEM GLO-30** | Earth Search | Elevation at 30 m | Terrain: slopes, ridges, valleys, linear features |
| **OSM mine outlines** | OpenStreetMap (Overpass) | `landuse=quarry` polygons | The known manganese workings (the training labels for D2) |

How the Sentinel-2 composite is made:
1. Each scene comes with a "scene classification" layer (SCL). Pixels marked as cloud, cloud shadow, cirrus, snow, saturated or no-data are thrown away.
2. For every pixel, the **median** of the remaining clear observations over the 3 months is kept. This gives one clean, cloud-free image.
3. A subtle bug was caught here. Earth Search has already removed Sentinel-2's −0.1 reflectance offset but still advertises it. Applying it again made every value 0.1 too low (NDVI came out as exactly 1). The code now checks the `earthsearch:boa_offset_applied` flag. The quality checks in step 3 are what exposed it.

For Sentinel-1, the median of the radar backscatter is taken and converted to decibels (dB).

**Step 2: Compute 24 feature layers.** File: `mn_platform/d1_data/features.py`.

| Group | Features | Meaning |
|-------|----------|---------|
| Optical bands (7) | B02 blue, B03 green, B04 red, B05 red-edge, B08 NIR, B11 SWIR-1, B12 SWIR-2 | Raw reflectance |
| Optical indices (7) | NDVI, albedo, ferric iron (B04/B02), ferrous iron, clay/hydroxyl (B11/B12), dark-oxide index, bare-soil index | Vegetation, brightness, iron and clay alteration, dark Mn-oxide surfaces |
| Radar (4) | VV, VH, VH−VV ratio, radar texture (5×5 local spread) | Roughness and structure of the surface |
| Terrain (4) | Elevation, slope, topographic position index (TPI, 500 m), roughness | Shape of the land |
| Structure (2) | Lineament density, **ENE** lineament density | How many linear edges are in the DEM. The ENE (N45–75°E) version matters because the Balaghat ore band strikes about N60°E |

How the terrain and structure features are made:
- The DEM is lightly smoothed (Gaussian, sigma 1.2) before slopes are taken. Without this, the 30 m → 20 m resampling left horizontal stripes.
- Lineaments are the strongest 15% of DEM edges (Sobel filter). Each edge's direction is measured, and the edges are counted in a ~500 m Gaussian window.

Lineaments are a **proxy** for faults, not mapped faults. Real fault maps (GSI Bhukosh) need a login and could not be downloaded.

**Step 3: Quality control that can actually fail.** Instead of writing "PASS" by hand, the code tests the data:
- at least 3 clear Sentinel-2 observations per pixel;
- reflectance in the range 0–0.8;
- a plausible median NDVI;
- radar values in −30 to +5 dB;
- elevation in 150–900 m;
- at least 99% of every layer filled.

There is also a deliberate check, `geology_vectors_present`, which **fails** honestly because no geology map is available. The overall result is `PASS_WITH_GAPS`.

**Step 4: Publish with provenance.**
- `data/processed/rasters/*.tif`: every layer as a georeferenced GeoTIFF.
- `data/processed/tables/feature_table.parquet`: one row per pixel with all 24 features, coordinates, and whether it lies inside a known mine.
- `data/manifests/dataset_manifest.json`: sources, scene ids, licences, a SHA-256 fingerprint of every file, the QC summary and the known gaps.
- `data/manifests/acquisition_log.json`: exactly which scenes were downloaded, and when.
- `data/qa_reports/d1_qc_report.json`: every check, with its detail.

### Where to see it
- **Dashboard:** module 1, **Exploration data**. Choose any layer and see it on the satellite map, with the QC list, sources and known gaps.
- **API:** `/v1/exploration/datasets/latest`, `/v1/exploration/qc`, `/v1/exploration/layers`, `/v1/exploration/layers/{name}.png`, `/v1/exploration/workings`.

---

## 5. Objective 2: Explainable prospectivity mapping (D2)

### What the objective asks
Produce a map of where manganese is most likely, say why each place scored high, and say how far the map can be trusted.

### How it was implemented
**File:** `mn_platform/d2_prospectivity/model.py`

**Step 1: Labels (positive-unlabelled learning).**
- **Positives:** the pixels inside the two OSM-mapped manganese workings. These are the Bharweli mine (way 101272720) and a second mapped quarry about 1.5 km east (way 1001119225), **1,438 pixels** in total. They are the only openly verifiable manganese locations in the area.
- **Background:** random pixels more than 1 km from any working. These are *unlabelled*, not "proven barren", because nobody has checked them. This setting is called **positive-unlabelled (PU) learning**. The scores are therefore *rankings* ("looks more like the known mines"), not probabilities of ore.

**Step 2: Two feature sets, to avoid fooling ourselves.** A mine pit or waste dump looks very different from farmland in satellite images, so a model could simply learn "this looks like a mine" rather than "this looks like ore geology". Two models are therefore trained and both are reported:

| Feature set | Features | What it captures |
|-------------|----------|------------------|
| `surface_analogue` | 23 features (all except absolute elevation) | Looks like the known workings from space (may partly detect mining disturbance) |
| `geologic_setting` | 5 features: slope, TPI, roughness, lineament density, ENE lineament density | Sits in a similar landscape and structural setting |

**Absolute elevation is not used (model v2).** In v1 it was the 2nd–3rd strongest driver. Height above sea level only records where Bharweli happens to sit; it says nothing about geology. Removing it barely changed validation (see step 4) and made the model usable in other areas.

**Step 3: An ensemble of 30 models.** For each feature set, three model types are used:
- **Logistic regression:** simple and linear.
- **Random forest:** 300 trees.
- **XGBoost:** 300 boosted trees, depth 3.

Each type is trained 5 times on different random background samples (4,000 background pixels per run). That makes 5 × 3 = 15 models per set, and **30 models** in total.

- Each model's output is turned into a **percentile rank** (0 to 1) over the whole area.
- The **score** is the average over the 15 models.
- The **uncertainty** is how much the models disagree (their spread).
- The **combined map** is the average of the two sets. Its uncertainty also grows when the two sets disagree.

**Step 4: Honest spatial validation.**
- *Leave-one-working-out:* train without one of the two mines, then ask the model to find it.
- The background test pixels come from 1 km blocks held out together, so nearby pixels can't leak information.
- The result is reported as an **AUC**, where 0.5 is a coin flip and 1.0 is perfect.

| Model set | Best mean held-out AUC | Meaning |
|-----------|------------------------|---------|
| surface_analogue | **0.71** | Some skill |
| geologic_setting | **0.53** | About a coin flip |

Verdict: **WEAK**. The model does not yet generalise reliably from one mine to another, because there are only 2 training sites and no geology map. This is stated on the dashboard and inside every target.

**Step 5: Extract targets.**
1. Take the top 3% of the combined map (score ≥ **0.898**).
2. Remove anything within 250 m of an existing working.
3. Join touching pixels into blobs and drop blobs smaller than 6 pixels.
4. Keep the best **15 targets** (`TGT_001` … `TGT_015`).

Each target gets:
- score, uncertainty, area (ha), and distance to the nearest working;
- surface-model and terrain-model scores;
- priority: high (top 3), medium (4–8) or low.

**Step 6: Explain each target with SHAP.**
- SHAP (SHapley Additive exPlanations) splits a model's output into a contribution from each feature.
- For each target, the XGBoost models' SHAP values are averaged over the target's pixels. The output lists the **top 5 features that pushed the score up** and the **top 3 that pushed it down**.
- Example: "ENE lineament density +, lineament density +, radar texture +".
- A global summary shows how much each data type matters. For the surface model: optical 34%, structure 34%, radar 21%, terrain 12%.

**Outputs**
- `data/processed/rasters/prospectivity_combined.tif`, plus `_surface_analogue`, `_geologic_setting` and `_uncertainty`.
- `data/processed/vectors/prospectivity_targets.geojson`: the 15 targets with all their properties.
- `models/prospectivity_model_card.json`: validation, verdict, global SHAP, limitations.
- `models/prospectivity_ensemble.joblib`: the 30 fitted models, reused by the new-area scan.

### Where to see it
- **Dashboard:** module 2, **Prospectivity**. Shows the heat map, ranked target cards and the validation warning. Click a target to see its SHAP bar chart.
- **API:** `/v1/prospectivity/targets`, `/v1/prospectivity/explain/{target_id}`, `/v1/prospectivity/metrics/latest`.

---

## 6. Extra tool: scanning a new area

**File:** `mn_platform/d2_prospectivity/area_scan.py`

This answers the question "if I select another area, will it tell me where manganese is?"

### How it works
1. **Choose a point** anywhere in India (latitude 5–38, longitude 66–99) and a size from 4 × 4 km to 16 × 16 km.
2. **Build a grid** around it at 20 m, in that point's UTM zone.
3. **Download** the same real Sentinel-2, Sentinel-1 and DEM data, using the D1 code. If the area was scanned before, the data is reused.
4. **Compute** the same 24 features (D1 code).
5. **Score** every pixel with the **30 Bharweli models**. The trick: each score is expressed as a **percentile of Bharweli's own score distribution**, not ranked within the new area.
   - If every new area were ranked internally, its top 3% would always look "hot", even if nothing there resembles Bharweli.
   - With the Bharweli reference, 0.97 means "as high as Bharweli's top 3%". A dull area simply has no hotspots.
6. **Novelty check.** At each pixel it counts how many features fall outside the range seen at Bharweli (0.5–99.5 percentiles). A high novelty means the model is extrapolating and should not be trusted there.
7. **Hotspots:** areas scoring above the Bharweli target threshold (0.898), each with SHAP drivers.
8. **Sanity check:** OpenStreetMap is searched for quarries in the area. Any tagged as manganese have their score reported.
9. **Save** to `data/areas/<area_id>/`: rasters, hotspots, workings and `summary.json`.

### Example: Ukwa (21.97 N, 80.47 E, 6 × 6 km, in the same manganese belt)
- **6.0%** of the area reaches the Bharweli target level (Bharweli itself is 3% by definition), so it has more Bharweli-like ground than Bharweli.
- 10 hotspots.
- 11% of the ground is "unfamiliar" (≥3 features out of range), mostly because the blue and green bands are brighter there.
- Two OSM quarries were found, but neither is tagged as manganese, so there was no known working to test against.

### What it cannot do
It **cannot say how much** manganese is present. No satellite can see ore tens of metres underground or measure its grade. Tonnage always needs drilling (section 7).

### Where to see it
- **Dashboard:** sidebar, **Scan a new area**. Click the map, press **Scan this area**, and watch the progress steps.
- **Command line:** `python -m mn_platform.d2_prospectivity.area_scan 21.97 80.47 3`
- **API:** `POST /v1/areas/scan`, `GET /v1/areas/jobs/{id}`, `GET /v1/areas`, `GET /v1/areas/{id}`, `GET /v1/areas/{id}/layers/{name}.png`

---

## 7. Objective 3: Resource estimation (D3)

### What the objective asks
Estimate how much ore there is (tonnes), its grade (% Mn), and the contained manganese, with an honest uncertainty range. Also say how much more drilling would reduce that uncertainty.

### The data situation (important)
A real estimate needs **drillhole data**: where each hole starts (collar), which way it goes (survey), and the % Mn of each metre of core (assay). For Bharweli this data belongs to MOIL and is not public. A web search found only summaries: IBM inspection reports give borehole *counts* (for example, 26 boreholes / 11,140 m) and reserve totals, but no assays.

The module was therefore built in two modes.

| Mode | Data | Labelled as | Purpose |
|------|------|-------------|---------|
| **Synthetic test** (default) | A computer-generated orebody shaped like the Balaghat ore band | `SYNTHETIC_TEST_DATA` | Prove the method works, because the true answer is known |
| **Real upload** | Your collar / survey / assay CSV files | `USER_SUPPLIED_DRILLHOLES` | Real estimate as soon as data is available |

The officially declared figures for the mine are shown **separately** and are never mixed with estimates. They come from IBM's inspection report of November 2024:
- reserves **13.58 Mt** and resources **11.29 Mt** (1 April 2024);
- **382,383 t** mined in 2023-24;
- lease of **182.3004 ha**.

### How it was implemented
**Files:** `mn_platform/d3_resources/estimate.py` (method) and `mn_platform/d3_resources/drillholes.py` (real data import)

**The synthetic test deposit** (`synthetic_truth`):
- A flat, tabular ore band 1,200 m along strike × 450 m down dip, striking N60°E and dipping 75° NW. This matches the published Balaghat geology.
- Thickness averages 5 m and grade averages 34% Mn. Both vary smoothly in space and thin out at the edges.
- Density = 2.9 + 0.022 × Mn% t/m³ (manganese ore is heavier).
- Fake holes are "drilled" on a grid you choose (for example, 100 m × 80 m gives 72 holes), and 1 m assays are taken with 4% lab error.
- Typical data errors are **planted on purpose**: 3 missing assays, 2 duplicate intervals, and one impossible value of 112% Mn. This tests that the QA step catches them.

**The estimation pipeline** (the same for both modes):

1. **Assay QA/QC** (`validate_assays`)
   - Removes duplicate intervals.
   - Flags impossible grades (< 0 or > 70%).
   - Treats missing assays as "not sampled", never as zero grade.
   - Detects overlapping intervals.
2. **Compositing** (`composite_intercepts`): for each hole, the intervals at or above the cut-off grade (default 10% Mn) make up the ore intercept. This gives:
   - **thickness** T;
   - length-weighted **grade** G;
   - **accumulation** A = G × T.
   Each hole becomes one point on the ore plane (its "pierce point").
3. **Variograms** (`fit_variogram`): measure how quickly thickness, accumulation and grade change with distance between holes. A spherical model is fitted, giving the nugget, sill and range.
4. **Ordinary kriging** (`ordinary_kriging`): estimates T and A in every 20 × 20 m block on the plane, using the 24 nearest holes, weighted by the variogram. Grade = A / T.
5. **Tonnage:**
   - ore tonnes = block area × T × density (for blocks above cut-off);
   - contained Mn = tonnes × grade / 100.
6. **Uncertainty: conditional simulation** (`conditional_simulation`)
   - Generates 60–120 equally likely versions of the orebody. Each one honours the drillhole values exactly but varies realistically between holes.
   - The tonnage of each version gives the **P10 / P50 / P90** range.
   - An eigen-decomposition square root is used for numerical stability.
7. **Confidence classes:** blocks are labelled "indicated-like" or "inferred-like" from the kriging error. This is illustrative only; it is not a formal JORC/UNFC classification.
8. **Value of information** (`drilling_value_of_information`): repeats the estimate at three drill spacings to show how uncertainty falls as more holes are drilled.

**Results on the synthetic test (100 × 80 m, 72 holes):**

| Quantity | Value |
|----------|-------|
| Ore tonnage | **6.88 Mt** |
| Mean grade | **34.8% Mn** |
| Contained Mn | 2.39 Mt |
| Error against the true tonnage | **−3.5%** |

Value of information:

| Drill spacing | Holes | P90–P10 spread (% of P50) |
|---------------|-------|---------------------------|
| 200 × 160 m | 18 | ~22% |
| 100 × 80 m | 72 | ~6% |
| 50 × 40 m | 264 | ~2.4% |

So 72 holes already give a good estimate. Going to 264 holes costs almost 4 times more drilling for a small extra gain.

**Real-data import** (`drillholes.py`) converts uploaded CSV files into the same format:
1. **Read and normalise columns.** Many names are accepted: `BHID`, `HoleID`, `East`, `Easting`, `RL`, `Mn%`, `SG`, … Coordinates can be x/y in metres or longitude/latitude.
2. **Desurvey:** works out each hole's 3D path from its azimuth and dip (tangent method between survey stations). Holes without a survey are assumed straight, from the collar azimuth and dip.
3. **Pierce point:** the midpoint of each hole's ore intercept, in 3D.
4. **Fit the ore plane:** principal component analysis through the pierce points gives the strike and dip automatically. You can also type the strike and dip yourself.
5. **Project onto the plane:** gives "along strike" and "down dip" coordinates.
6. **True thickness:** an inclined hole crosses the ore band at an angle, so the core length is longer than the true thickness. Each length is multiplied by |cos(angle to the plane normal)|.
7. **Run the same pipeline.** Blocks further than one typical hole spacing from the nearest hole are not counted, so there is no wild extrapolation.

**Round-trip test.** The example files (the synthetic deposit placed at the real Bharweli location, with holes drilled at −60°) were uploaded:
- the fitted plane came back as strike 240°, dip 74.9° toward 330° (NW), exactly as built;
- the tonnage came back as **6.98 Mt**, about 2% from the truth (P10–P90 6.71–7.20 Mt).

### Where to see it
- **Dashboard:** module 3, **Resources**.
  - **Synthetic test deposit** tab: change the cut-off grade and drill spacing.
  - **Upload real drillholes** tab: download the example CSVs, then upload your own.
  - Results show tonnage, grade, contained Mn, P10–P90, a kriged grade map with drill points, the value-of-information chart, the QA/QC checklist and the variogram table.
- **API:** `POST /v1/resources/estimate`, `POST /v1/resources/estimate-drillholes`, `GET /v1/resources/template/{collar|survey|assay}.csv`, `GET /v1/resources/reference`, `GET /v1/resources/drilling-voi`.

### Where real borehole data can come from
- **GSI NGDR** (ngdr.gov.in): free registration; holds unpublished GSI exploration reports, including the Balaghat–Ukwa drilling of 1976–79.
- **NMET / NMEDT** exploration reports for manganese blocks (G2–G4 stage).
- A data request to MOIL, through the college.
- The GSI Bulletin of 1973 on the Balaghat–Ukwa area (university libraries).

---

## 8. Objective 4: Agentic exploration and drilling recommendations (D4)

### What the objective asks
Software "agents" that look at all the evidence for a target and recommend the next exploration step, with reasons, constraints and an audit trail, and with a human making the final decision.

### Design principle
The numerical models (D2, D3) make the predictions. The agents **collect evidence, check it, and propose the next cheapest step that would reduce doubt**. Every rule is fixed (deterministic) and logged, so a geologist can see exactly why an action was proposed. An AI language model is *not* allowed to make the decision.

### How it was implemented
**File:** `mn_platform/d4_agents/agents.py`

When you press **Run agents** for a target, six agents run in order. Each one writes a line to the audit trail.

1. **DataQualityAgent**
   - Reads the D1 QC report.
   - If too many checks fail, data confidence is "low".
2. **GeologicalEvidenceAgent:** builds an evidence list. Each item has a source and is marked *supports*, *weakens*, *neutral* or *gap*.
   - Distance and direction to the nearest known working.
   - Whether the target lies **along the regional ore-band strike** (bearing N45–75°E from the working, and within 3 km).
   - ENE lineament density at the target.
   - **Gap:** no GSI geology, geochemistry or geophysics.
   - IBM's declared reserves, which confirm an active ore belt.
3. **ProspectivityAgent:** brings in the D2 score, its uncertainty, how far the two models agree, the WEAK validation verdict, and the SHAP drivers.
4. **ResourceAgent:**
   - Notes that there is no subsurface data at the target, so no resource estimate is possible.
   - Adds the D3 value-of-information numbers (more drilling reduces the spread from 22% to 2%).
5. **PlanningAgent:** climbs the **evidence ladder**, the standard order of exploration from cheapest to most expensive:
   ```
   desk review → field verification → geological mapping → geochemical sampling
              → ground geophysics → scout drilling → infill drilling
   ```
   Rules:
   - Data quality low → **desk review**.
   - No geochemistry yet, and:
     - score ≥ 0.93, on strike, and both models agree → **geochemical sampling**;
     - score ≥ 0.90, and on strike or within 1.5 km of a working → **geological mapping**;
     - otherwise → **field verification** (go and look first).
   - Geochemistry done, but no geophysics → **ground geophysics**.
   - Geophysics done, but no drilling → **scout drilling**. Otherwise → **infill drilling**.

   It also adds **constraints**:
   - near the MOIL lease, coordinate with the lessee;
   - forest and land-use clearance and landowner consent are needed;
   - drilling needs an approved exploration licence.
6. **CriticAgent:** checks the plan and **downgrades** anything that jumps ahead of the evidence. For example, drilling without surface geochemistry becomes geochemical sampling.

**Result:**
- One recommendation containing the action, description, rationale, constraints, all the evidence, the full audit trail, and an overall confidence (low while the model is WEAK).
- The status is always **PENDING_HUMAN_REVIEW**.
- It is saved as `data/agent_runs/REC_*.json`.

**Human review:** a geologist enters their name and presses **Approve**, **More evidence** or **Reject**. The decision is recorded with name, time and comment.

**Optional Claude briefing.** If you set `MN_ENABLE_LLM=1` and provide an Anthropic API key, Claude (`claude-opus-5-5`) writes a short plain-English summary of the already-decided recommendation. It cannot change the decision. Refusals and errors are handled safely.

**Current results** (model v2):

| Target | Recommended action |
|--------|--------------------|
| TGT_001 | Geochemical sampling |
| TGT_002 | Geological mapping |
| TGT_003 | Geological mapping |
| TGT_004 | Field verification |
| TGT_005 | Field verification |

All five have low overall confidence, because the model validation is weak. **No target is recommended for drilling.** That is correct: no geochemistry exists yet.

### Where to see it
- **Dashboard:** module 4, **Agentic exploration**. Shows the action card with the evidence-ladder bar, rationale, constraints, evidence badges, audit timeline, and the review buttons.
- **API:** `POST /v1/agents/recommendations/run`, `GET /v1/agents/recommendations`, `GET /v1/agents/recommendations/{id}`, `POST /v1/agents/recommendations/{id}/review`.

---

## 9. Objective 5: Scenario-based production prediction (D5)

### What the objective asks
Forecast manganese ore supply and demand under different future scenarios, and show the import dependence and any shortfall, with uncertainty.

### Important choice: the level of the forecast
Per-mine history is a single published number (Balaghat mine: 382,383 t ROM in 2023-24), and you can't fit a trend to one point. The forecast is therefore made at **all-India** level, and MOIL's company figures are shown alongside.

### Data used (all cited in `data/reference/production_panel.csv`)

| Years | All-India data | Source | Status |
|-------|---------------|--------|--------|
| 2018-19 to 2022-23 | Production, imports, exports | IBM Indian Minerals Yearbook 2021, 2022, **2023** | Official (final / revised / provisional) |
| 2023-24 | Production 3.4 Mt | Ministry of Mines statement | Provisional, flagged |
| 2024-25 | Production 3.8 Mt | Ministry of Mines statement | Provisional, flagged |
| 2023-24 | Consumption 8.85 Mt | BigMint (industry) | Industry estimate, flagged |
| FY21–FY25 | MOIL Ltd production | MOIL annual reports and press releases | Company figures |

Key official figures from IMYB 2023 for 2022-23:
- production 2,826,964 t;
- imports 4,641,809 t;
- exports 1,557 t.

### How it was implemented
**File:** `mn_platform/d5_production/forecast.py`

1. **Demand** = production + imports − exports (*apparent consumption*). Our computed 2022-23 value is 7.47 Mt. **IBM's own published figure is 7.46 Mt**, so the method is confirmed.
2. **Trend model:** a log-linear trend (constant % growth per year) is fitted to supply and to demand. Fitted growth: supply **+4.4%/yr**, demand **+5.3%/yr**.
3. **Uncertainty:** a residual bootstrap. The fit is redone 2,000 times on resampled errors, giving P10/P50/P90 bands. The series are short (5–7 points), so the bands are deliberately wide, and a warning is shown.
4. **Import capacity:** starts from the **highest** official annual imports (6.50 Mt in 2021-22) and grows a few % per year. The highest year is used because the 2022-23 drop came from lower demand, not a capacity limit.
5. **Four scenarios.** Each one changes the trend with explicit, written assumptions:

| Scenario | Supply | Demand | Import capacity | Other |
|----------|--------|--------|-----------------|-------|
| Baseline | Trend | Trend | +4%/yr | — |
| Optimistic | Trend +3 pp/yr | Trend | +5%/yr | MOIL's 3.5 Mt-by-2030 plan treated as possible |
| Pessimistic | Trend −3 pp/yr | Trend +1 pp/yr | +2%/yr | Clearance delays, freight limits |
| Disruption | Trend | Trend | +4%/yr | 15% supply loss in 2027-28 (flooding), recovering over 2 years |

6. **Outputs**, per year and per scenario:
   - supply and demand (P10/P50/P90);
   - **import dependence**: the gap after domestic supply;
   - **unmet shortfall**: the gap after imports too;
   - the **probability of any shortfall**.

   Observed history (`value_type: observed`) and forecasts (`value_type: forecast`) are always kept apart.

**Results (2029-30, P50):**

| Scenario | Supply | Demand | Unmet shortfall | Chance of shortfall |
|----------|--------|--------|-----------------|--------------------|
| Baseline | 4.28 Mt | 11.69 Mt | 0 | 32% |
| Optimistic | 4.97 Mt | 11.69 Mt | 0 | 19% |
| Pessimistic | 3.68 Mt | 12.29 Mt | **1.06 Mt** | 64% |
| Disruption | 4.07 Mt | 11.69 Mt | 0 | 35% |

Meaning:
- India produces only about **a third** of the manganese ore it uses. The rest is imported, so import dependence is around 60–65%.
- An unmet shortfall appears only in the **pessimistic** case.

### Where to see it
- **Dashboard:** module 5, **Production outlook**. Shows scenario buttons, headline numbers, a supply/demand chart with shaded bands, a gap/shortfall chart, MOIL actual vs targets, and the table of observed inputs with status badges.
- **API:** `POST /v1/production/forecast`, `GET /v1/production/scenarios`.

---

## 10. The API (backend)

**File:** `mn_platform/api.py` (FastAPI). Interactive documentation is at http://127.0.0.1:8000/docs, where you can try every endpoint in the browser.

| Group | Endpoint | What it does |
|-------|----------|--------------|
| General | `GET /` | The dashboard |
| | `GET /health` | Is the server up, and is the data built? |
| D1 | `GET /v1/exploration/datasets/{version}` | Dataset manifest |
| | `GET /v1/exploration/qc` | QC report |
| | `GET /v1/exploration/layers` | List of layers |
| | `GET /v1/exploration/layers/{name}.png?cmap=` | Layer as a map image (reprojected to latitude/longitude) |
| | `GET /v1/exploration/layers/{name}/meta` | Image bounds and value range |
| | `GET /v1/exploration/workings` | Known mine outlines (GeoJSON) |
| D2 | `GET /v1/prospectivity/targets` | 15 targets (GeoJSON) |
| | `GET /v1/prospectivity/explain/{target_id}` | SHAP drivers for one target |
| | `GET /v1/prospectivity/metrics/{version}` | Model card and validation |
| Scan | `POST /v1/areas/scan` | Start a new-area scan (runs in background) |
| | `GET /v1/areas/jobs/{area_id}` | Scan progress |
| | `GET /v1/areas` | Scanned areas |
| | `GET /v1/areas/{area_id}` | Summary, hotspots, quarries |
| | `GET /v1/areas/{area_id}/layers/{name}.png` | Area layers as images |
| D3 | `POST /v1/resources/estimate` | Synthetic-test estimate |
| | `POST /v1/resources/estimate-drillholes` | Estimate from uploaded CSVs |
| | `GET /v1/resources/template/{table}.csv` | Example collar / survey / assay files |
| | `GET /v1/resources/reference` | Official IBM figures |
| | `GET /v1/resources/drilling-voi` | Value of information |
| D4 | `POST /v1/agents/recommendations/run` | Run the agents for a target |
| | `GET /v1/agents/recommendations` | List recommendations |
| | `GET /v1/agents/recommendations/{id}` | One recommendation |
| | `POST /v1/agents/recommendations/{id}/review` | Approve / reject / more evidence |
| D5 | `POST /v1/production/forecast` | Run the forecast |
| | `GET /v1/production/scenarios` | Scenario definitions |

Notes:
- Numbers that are not valid JSON (NaN, infinity) are converted to `null`.
- Map images are cached so the map stays fast.

---

## 11. The dashboard (user interface)

**File:** `dashboard/index.html`. It is a single page built with Leaflet (maps) and Plotly (charts), with no build step.

- **Top bar:** API status, study area, dataset version, link to the API docs, and a light/dark theme toggle (remembered).
- **Sidebar:** the five workflow modules, plus the **Scan a new area** tool.
- **Map pages** (modules 1, 2, 4 and the scan):
  - full-height map with satellite or street basemap;
  - floating layer panel (layer, opacity, show targets);
  - colour legend with the value range;
  - known workings outlined in yellow, targets in orange/purple;
  - a right-hand panel with that module's content.
- **Analysis pages** (modules 3 and 5): full-width cards, headline numbers and interactive charts.
- **Works on phones:** the layout stacks on narrow screens.

---

## 12. How to run the project

Open a terminal (PowerShell or the VS Code terminal).

```powershell
cd d:\capstone_project

# 1. Install libraries (first time only)
pip install -r requirements.txt

# 2. Build data and models (first time only; about 5 minutes)
python run_pipeline.py
#    or reuse already downloaded satellite data:
python run_pipeline.py --skip-download

# 3. Start the server (every time)
python -m uvicorn mn_platform.api:app --port 8000

# 4. Open in the browser
#    Dashboard: http://127.0.0.1:8000/
#    API docs : http://127.0.0.1:8000/docs
```

- Keep the server terminal open. Press `Ctrl + C` to stop it.
- If you see "port already in use", the server is already running: just open the browser. Or start it on another port with `--port 8001`.

**Other commands**
```powershell
pytest -q tests                                                  # run the 14 tests
python scripts/screenshot_ui.py                                  # screenshots of every page into outputs\
python -m mn_platform.d2_prospectivity.area_scan 21.97 80.47 3   # scan an area from the terminal
python -m mn_platform.d3_resources.estimate                      # print the synthetic estimate
python -m mn_platform.d5_production.forecast                     # print the forecast table
```

**Optional AI briefing in the agents**
```powershell
$env:MN_ENABLE_LLM = "1"
$env:ANTHROPIC_API_KEY = "your key"
python -m uvicorn mn_platform.api:app --port 8000
```

**A demo walk-through**
1. **Exploration data:** switch layers (e.g. "Dark-oxide index", "ENE lineament density") and read the QC list.
2. **Prospectivity:** click `TGT_001` and read its SHAP chart. Note the "weak validation" warning.
3. Press **Run agents →**. See the recommended step on the evidence ladder, the evidence and the audit trail. Enter your name and approve or reject it.
4. **Resources:** run the synthetic estimate at 200 × 160 m, then at 50 × 40 m, and watch the P10–P90 range shrink. Then switch to **Upload real drillholes**, download the three example files, and upload them.
5. **Production outlook:** switch to **Pessimistic** to see the shortfall appear.
6. **Scan a new area:** click a point, press **Scan this area**, wait 2–4 minutes, and read the hotspots and reliability note.

---

## 13. Tests: how we know it works

**File:** `tests/test_contracts.py`. Run it with `pytest -q tests`; all **14 pass**.

| Test | What it proves |
|------|----------------|
| `test_health` | Server is up |
| `test_dataset_manifest_contract` | Manifest has every required field; every layer has a CRS and a SHA-256 fingerprint |
| `test_layers_are_georeferenced_real_data` | Rasters are in UTM 44N at 20 m with realistic reflectance |
| `test_qc_can_fail` | The missing-geology check really reports FAIL |
| `test_target_contract` | Targets have all required fields |
| `test_resource_estimate_close_to_synthetic_truth` | Kriging recovers the known tonnage closely |
| `test_agents_never_recommend_drilling_without_geochem_and_require_review` | Safety rule: no drilling without geochemistry; status is always pending review |
| `test_forecast_contract_and_separation_of_observed_vs_forecast` | Observed and forecast values are never mixed |
| `test_layer_png_renders` | Map images render |
| `test_drillhole_upload_round_trip_recovers_plane_and_tonnage` | Uploading the example CSVs recovers dip 75°, NW direction, tonnage within 10%, and catches the planted errors |
| `test_drillhole_upload_rejects_bad_tables` | Bad files give a clear error, not a crash |
| `test_transfer_scoring_reproduces_bharweli_and_flags_novelty` | Scanning Bharweli with the scan code gives ~3% hot ground; shifted data is flagged as novel |
| `test_area_ids_are_safe` | Area names can't be used to reach other folders; points outside India are refused |
| `test_production_panel_uses_imyb_2023` | 2022-23 production is IBM's 2,826,964 t, and computed demand matches IBM's 7.46 Mt |

There is also a visual check: `scripts/screenshot_ui.py` opens every page in a headless browser and reports any JavaScript errors (currently none).

---

## 14. Data sources

| Data | Provider | Licence / terms |
|------|----------|-----------------|
| Sentinel-2 L2A | Copernicus, via Element84 Earth Search (AWS Open Data) | Free and open (Copernicus) |
| Sentinel-1 RTC | Copernicus, via Microsoft Planetary Computer | Free and open |
| Copernicus DEM GLO-30 | © DLR / Airbus, via Earth Search | Copernicus DEM licence (attribution) |
| Mine outlines | © OpenStreetMap contributors | ODbL |
| Balaghat mine reserves, production, lease | IBM MCDR inspection report, mine 40MPR01002 (inspected 28/11/2024) | Public government document |
| All-India production / trade | IBM Indian Minerals Yearbook 2021, 2022, 2023 (Manganese Ore chapters) | Public government document |
| FY24–FY25 production | Ministry of Mines statements (press reports) | Flagged provisional |
| MOIL production and targets | MOIL annual report, AGM transcript, press releases | Public company information |
| Consumption FY24 | BigMint | Flagged industry estimate |

Local copies of the IBM PDFs and the text extracted from them are in `reference/pdfs/`.

---

## 15. Important findings and corrections

1. **The earlier Drive version used simulated data labelled as real.** Its rasters were generated from a straight "fault" line through the mine, yet marked as downloaded with QC PASS. A model trained on them just relearns the line. Everything was replaced with real, georeferenced data.
2. **Reference facts were corrected:**
   - The lease is **182.3004 ha** (not 183.0895 ha).
   - Reserves are 13.58 Mt and resources 11.29 Mt (1 April 2024).
   - A per-mine "Bharweli" time series that could not be verified was dropped.
3. **Satellite-only prospectivity is weak.** The held-out AUC is 0.71 / 0.53, because there are only 2 known sites and no geology map. The targets are hypotheses for fieldwork, which is why the agents recommend cheap steps first.
4. **The resource method works.** It is within ~3.5% of the truth on the test deposit, and the uploaded-data round trip is within ~2%.
5. **Absolute elevation was removed from the model.** It added nothing to validation and blocked use in other areas.
6. **Production data now uses IBM's 2023 yearbook.** The computed consumption matches IBM's own figure. India relies on imports for about two-thirds of its manganese ore.
7. **Three data-processing bugs were caught by our own checks:**
   - a doubled Sentinel-2 offset;
   - DEM striping;
   - JSON NaN values.

---

## 16. Limitations, and what would make it better

| Limitation | Effect | What would fix it |
|------------|--------|-------------------|
| Only 2 known Mn workings for training | Validation is weak | More verified occurrences (GSI mineral occurrence layer, district survey report) |
| No geology, fault, geochemistry or geophysics data | The model sees only surface and terrain proxies | GSI Bhukosh 1:50k maps, NGCM geochemistry, aeromagnetic grids (put them in `data/reference/geology/`) |
| Training positives are mined ground | The surface model partly detects mining disturbance | More unmined occurrences; the terrain-only model is reported separately |
| No public drillhole data | The resource estimate is a test, not real | Collar / survey / assay tables (NGDR, NMET reports, MOIL), then use the upload |
| One flat ore plane assumed in D3 | Folded or faulted orebodies are oversimplified | Geological domaining; 3D block model |
| Short production series | Wide forecast bands | IBM IMYB 2024 onward; more years |
| Not JORC / NI 43-101 / UNFC compliant | Cannot be used as an official resource statement | Review by a Competent Person, CRMs and duplicates in QA |

---

## 17. Frequently asked questions

**Q: If I select another area, will it tell me where manganese is?**
Partly. **Scan a new area** shows where the ground looks like Bharweli's manganese ground, with SHAP reasons and a novelty warning. These are places to *check*, not proof of ore. The model's own validation is weak, so treat hotspots as field-checking hypotheses.

**Q: Will it tell me how much manganese is in that area?**
Not from satellites; no satellite can measure ore underground. Once you have drillhole data for the area, upload it on the Resources page and you get tonnage, grade, contained Mn and a P10–P90 range.

**Q: Why does the agent never say "drill here"?**
Because the evidence ladder and the Critic block drilling until there is surface geochemistry and geophysics. That is normal, cost-effective exploration practice, and it is tested.

**Q: Is the 6.88 Mt resource figure real?**
No. It is the test deposit, used to prove the method. The real declared figures are IBM's 13.58 Mt reserves + 11.29 Mt resources, shown separately.

**Q: Where does the AI (Claude) come in?**
Only as an optional writer of a plain-English briefing in the agents module. The decisions themselves come from fixed, auditable rules and the numerical models.

**Q: How long does everything take?**

| Task | Time |
|------|------|
| `run_pipeline.py` | About 5 minutes |
| A new-area scan | 2–4 minutes (about 1 minute if re-scanned) |
| A resource estimate | 5–25 seconds |

---

## 18. Glossary

| Term | Meaning |
|------|---------|
| **AOI** | Area of interest: the region studied |
| **UTM / EPSG:32644** | A map projection in metres (zone 44 North covers Balaghat) |
| **Sentinel-2 / -1** | European Space Agency satellites: optical and radar |
| **DEM** | Digital elevation model: a height map |
| **NDVI** | Vegetation index from red and near-infrared light |
| **Lineament** | A straight feature in the landscape, often a fault or rock contact |
| **Prospectivity** | How favourable a place is for finding ore |
| **PU learning** | Training with known positives and unlabelled background |
| **AUC** | Score from 0.5 (random) to 1.0 (perfect) for ranking positives above negatives |
| **SHAP** | Method that splits a prediction into contributions from each feature |
| **Ensemble** | Many models averaged together; their disagreement = uncertainty |
| **Collar / survey / assay** | Drillhole start point / direction down the hole / lab grade of each interval |
| **Cut-off grade** | Minimum % Mn counted as ore (default 10%) |
| **Compositing** | Combining assay intervals into one ore intercept per hole |
| **Variogram** | How much a value changes with distance |
| **Kriging** | Best linear estimate between data points using the variogram |
| **Conditional simulation** | Many realistic versions of the orebody that honour the data, used for uncertainty |
| **P10 / P50 / P90** | 10%, 50% (median) and 90% values of the range |
| **Value of information** | How much uncertainty more data (drilling) removes |
| **Evidence ladder** | Order of exploration steps from cheap (desk review) to expensive (drilling) |
| **Apparent consumption** | Production + imports − exports |
| **Import dependence** | Share of demand not met by domestic production |
| **Shortfall** | Demand not met even after imports |
| **IBM / MCDR / IMYB** | Indian Bureau of Mines / mine inspection report / Indian Minerals Yearbook |
| **MOIL** | Government-owned manganese miner that operates the Balaghat (Bharweli) mine |

---

## 19. File-by-file map

```
d:\capstone_project
├── run_pipeline.py                 Runs D1 → D2 → D3 (value of information) → D4
├── requirements.txt                Python libraries
├── README.md                       Short overview and findings
├── docs/PROJECT_EXPLANATION.md     This document
├── mn_platform/
│   ├── shared/config.py            AOI, grid, CRS, paths, IDs, grid_around() for new areas
│   ├── shared/rasterio_io.py       Write / read GeoTIFFs, SHA-256
│   ├── d1_data/acquire.py          Download Sentinel-2, Sentinel-1, DEM (any grid)
│   ├── d1_data/features.py         24 features, QC checks, manifest, feature table
│   ├── d2_prospectivity/model.py   PU ensemble, spatial validation, SHAP, targets, model card
│   ├── d2_prospectivity/area_scan.py  New-area scan (transfer scoring, novelty, hotspots)
│   ├── d3_resources/estimate.py    QA, compositing, variograms, kriging, simulation, VOI
│   ├── d3_resources/drillholes.py  Read real CSVs, desurvey, fit ore plane, true thickness
│   ├── d4_agents/agents.py         Six agents, evidence ladder, critic, review, optional Claude
│   ├── d5_production/forecast.py   Trend + bootstrap, 4 scenarios, shortfall
│   └── api.py                      FastAPI: every endpoint + serves the dashboard
├── dashboard/index.html            Web interface (Leaflet maps + Plotly charts)
├── data/
│   ├── reference/                  Cited inputs: production_panel.csv, resource_reference.json, osm_quarries.json
│   ├── raw/                        Downloaded satellite windows
│   ├── processed/rasters|tables|vectors   Features, prospectivity maps, targets
│   ├── manifests/, qa_reports/     Provenance and QC
│   ├── agent_runs/                 Saved recommendations and reviews
│   └── areas/                      Results of new-area scans
├── models/                         Fitted ensemble, model card, VOI cache, Bharweli reference scores
├── tests/test_contracts.py         14 tests
├── scripts/                        screenshot_ui.py and helper scripts
├── reference/pdfs/                 IBM source PDFs and extracted text
└── outputs/                        Dashboard screenshots (created by scripts/screenshot_ui.py)
```
