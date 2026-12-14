# SkyLand: AI-Based Landing Zone Safety

Capstone project: classify drone landing tiles as **safe / unsafe** from aerial-imagery features, build **spatial safety heatmaps**, and turn the results into **autonomous landing decisions with fallbacks**.

## Quick start (Windows)
```bat
run_app.bat
```
Manual alternative:
```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\streamlit run app.py              # interactive UI
.venv\Scripts\jupyter notebook CAP_Project_v2.ipynb   # capstone deliverable
```

## Project layout
| Path | What it is |
|---|---|
| `CAP_Project_v2.ipynb` | Capstone notebook: Tasks 1-5 with outputs and written interpretation |
| `CAP_Project.ipynb` | Original v1 notebook (kept for comparison) |
| `app.py` | UI entry point: page config, grouped navigation, sidebar status |
| `ui/state.py` | Session state, caching, dataset and model helpers shared by pages |
| `ui/theme.py` | Colours and chart defaults |
| `ui/charts.py` | All Plotly figure builders |
| `ui/components.py` | Small reusable widgets (sidebar status, metric rows, glossary) |
| `ui/pages/` | One file per page: `overview`, `dataset_manager`, `explore`, `model_lab`, `tile_inspector`, `landing_map`, `flight_sim` |
| `lzsafe/config.py` | Feature schema, physical meaning, decision defaults, colours |
| `lzsafe/data.py` | Load / validate / clean / append / versioned save; re-download from Google Sheet |
| `lzsafe/model.py` | 4 models, CV comparison, safety-threshold tuning, metrics, explanations |
| `lzsafe/spatial.py` | Grid aggregation, safety buffers, strategy levels, landing plan, what-if scenarios |
| `lzsafe/synth.py` | Generator for spatially coherent simulated survey sites |
| `lzsafe/realdata.py` | Real drone photos + semantic masks -> tile dataset (TU Graz Semantic Drone Dataset) |
| `lzsafe/flight.py` | Real-time landing simulation: sensor model, belief map, re-planning, abort/fallback |
| `data/landing_zones.csv` | Capstone dataset (3000 tiles) |
| `data/landing_zones_spatial.csv` | Simulated 60x40-tile survey site with x/y, terrain and labels |
| `data/versions/` | Automatic snapshots taken on every save from the UI |
| `outputs/` | Figures exported by the notebook |
| `models/` | Models saved from the UI |

## UI pages
1. **Overview**: pipeline and decision levels.
2. **Dataset Manager**: edit rows in a table, upload CSVs (append, replace or save as new), add a single surveyed tile, generate a new survey site (forest, urban, hills, lake, time of day), restore any earlier version, re-download the capstone sheet.
3. **Explore Data**: feature meanings, distributions by label, correlations, scatter plots, safe rate by slope and by terrain.
4. **Model Lab**: train or compare Logistic Regression, Random Forest, Gradient Boosting and an MLP. Shows an interactive threshold with live confusion matrix, ROC/PR curves, calibration, permutation importance, a cost model, and "why accuracy is not enough".
5. **Landing Map**: score any site that has x/y columns. Includes the strategy map with drone position, primary and separated fallback sites, safety, confidence and terrain heatmaps, prediction-vs-ground-truth error map, and what-if scenarios (dusk, haze, crowd, sensor degradation).
6. **Flight Simulator**: live mission. The drone sees only its camera footprint (grey = unexplored), builds a belief map that sharpens as it descends, re-plans every second, hovers to rescan, and aborts to a fallback when a person walks into the landing zone. Afterwards you can replay frame by frame, view a 3-D flight path over the terrain, and see the altitude profile.
7. **Tile Inspector**: move feature sliders to see P(safe), the decision and *why* (per-feature contributions), plus a sensitivity curve and the most similar historical tiles.

## Dataset format
Required feature columns: `slope_deg, roughness, edge_density, ndvi_mean, shadow_fraction, brightness_std, object_density, confidence_score`
- add `label` (1 = safe, 0 = unsafe) to use the file for **training**
- add `x, y` (tile grid coordinates) to use it on the **Landing Map**
- optional: `terrain`, `site_id`, `tile_id`, `elevation_m`

> The spatial site data is **simulated**. The capstone CSV has no coordinates, so it cannot be mapped honestly. Replace the simulated site with real survey data in the same format and nothing else needs to change.

## Real drone data (TU Graz Semantic Drone Dataset)
1. Request the dataset at https://ivc.tugraz.at/research-project/semantic-drone-dataset/. The form includes a licence: **non-commercial, cite the dataset, no redistribution**.
2. Unzip it into `data/raw/semantic_drone/`. Photos are matched to mask PNGs with the same file name, so the exact sub-folder layout does not matter.
3. In the app, go to **Dataset Manager → Import real drone images → Build**. Each photo becomes a site, cut into tiles with the same 8 features. Labels come from the masks: a tile is safe if it is mostly paved, dirt, grass or gravel and has no obstacles.
4. Train a model on `real_drone_tiles.csv` (the import does this by default). Features measured on photos have a different meaning and scale than the capstone numbers, so a capstone-trained model does not transfer.

Limitations: slope cannot be measured from a single RGB photo (it is set to a neutral value), NDVI is approximated with a visible-band index (there is no infrared band), and `object_density` and the label both come from the same annotation mask. `data/raw/` and the derived files are git-ignored.
