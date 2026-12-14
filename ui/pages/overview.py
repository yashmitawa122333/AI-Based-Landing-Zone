"""Overview: what the app does and the current data status."""
import streamlit as st

from lzsafe.config import LABEL, ORIGINAL_DATASET
from ui import state
from ui.components import metric_row, strategy_legend

st.title("AI-Based Landing Zone Safety")
st.markdown(
    "Classify drone landing tiles as **safe / unsafe** from perception features, turn tile predictions into a "
    "**spatial risk map**, and let an autonomy layer pick a **landing site with fallbacks**.")

paths = state.dataset_paths()
orig = state.get_dataset(paths[ORIGINAL_DATASET.name]) if ORIGINAL_DATASET.name in paths else None
metric_row([
    ("Datasets available", str(len(paths))),
    ("Capstone tiles", f"{len(orig):,}" if orig is not None else "-"),
    ("Safe share", f"{orig[LABEL].mean():.0%}" if orig is not None else "-"),
    ("Spatial survey sites", str(len(state.spatial_datasets()))),
])

st.subheader("Pipeline")
st.markdown("""
| Stage | What happens | Page |
|---|---|---|
| 1. Data | Load / edit / upload / generate tile datasets, versioned on every save | Dataset Manager |
| 2. Understand | Feature meaning, distributions, correlations | Explore Data |
| 3. Learn | Compare 4 models with CV, tune a **safety threshold** that caps the false-safe rate | Model Lab |
| 4. Map | Score a surveyed site, aggregate into grid cells, apply safety buffers | Landing Map |
| 5. Decide | PROCEED / CAUTION / EVALUATE / NO-LAND per cell, primary + separated fallbacks, what-if scenarios | Landing Map |
| 6. Explain | Why is *this* tile safe? Similar past tiles, sensitivity curves | Tile Inspector |
""")

st.subheader("Decision levels")
strategy_legend()
