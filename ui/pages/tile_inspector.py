"""Tile Inspector: what-if analysis and explanation for a single tile."""
import numpy as np
import pandas as pd
import streamlit as st

from lzsafe import model as M
from lzsafe.config import DEFAULT_DECISION, FEATURE_INFO, FEATURE_RANGES, FEATURES, LABEL, STRATEGIES
from ui import charts, state
from ui.theme import LABEL_NAMES


def starting_values(ref: pd.DataFrame) -> tuple[dict, str]:
    """Feature values to start from: dataset medians or a tile picked on a site."""
    src = st.radio("Start from", ["Typical tile (medians)", "A tile on a survey site"], horizontal=True)
    base = ref[FEATURES].median().to_dict()
    sites = state.spatial_datasets()
    if src.startswith("A tile") and sites:
        c = st.columns(3)
        sdf = state.get_dataset(sites[c[0].selectbox("Site", list(sites))])
        x = c[1].number_input("x", 0, int(sdf.x.max()), 0)
        y = c[2].number_input("y", 0, int(sdf.y.max()), 0)
        row = sdf[(sdf.x == x) & (sdf.y == y)]
        if len(row):
            r = row.iloc[0]
            base = r[FEATURES].to_dict()
            truth = LABEL_NAMES.get(int(r[LABEL]), "?") if LABEL in row else "n/a"
            st.caption(f"Terrain: **{r.get('terrain', '?')}** · ground truth: **{truth}**")
    return base, src


def feature_sliders(ref: pd.DataFrame, base: dict, key: str) -> dict:
    st.markdown("#### Adjust features")
    vals = {}
    for f in FEATURES:
        lo, hi = FEATURE_RANGES[f]
        pad = 0.1 * float(ref[f].std())
        d_lo, d_hi = max(lo, float(ref[f].min()) - pad), min(hi, float(ref[f].max()) + pad)
        if d_hi > d_lo:  # constant columns (e.g. slope on real photos) keep the full physical range
            lo, hi = d_lo, d_hi
        vals[f] = st.slider(FEATURE_INFO[f]["name"], float(lo), float(hi), float(np.clip(base[f], lo, hi)),
                            help=FEATURE_INFO[f]["safety"], key=f"insp_{f}_{key}")
    return vals


def decide(p: float, confidence: float, threshold: float) -> str:
    if p < DEFAULT_DECISION["restrict_threshold"]:
        return "NO-LAND"
    if p < threshold:
        return "EVALUATE"
    return "PROCEED" if confidence >= DEFAULT_DECISION["min_confidence"] else "CAUTION"


def nearest_tiles(ref: pd.DataFrame, x: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    mu, sd = ref[FEATURES].mean(), ref[FEATURES].std()
    d = np.sqrt(((((ref[FEATURES] - mu) / sd) - ((x[FEATURES] - mu) / sd).values) ** 2).sum(axis=1))
    return ref.assign(distance=d).nsmallest(k, "distance")


# --- page ------------------------------------------------------------------------
st.title("Tile Inspector")
tm = state.current_model()
ref = state.reference_data()
base, src = starting_values(ref)

left, right = st.columns(2)
with left:
    vals = feature_sliders(ref, base, src)
x = pd.DataFrame([vals])
p = tm.predict_proba(x)[0]
strategy = decide(p, vals["confidence_score"], tm.threshold)

with right:
    verdict = "SAFE" if p >= tm.threshold else "UNSAFE"
    st.plotly_chart(charts.safety_gauge(p, tm.threshold, verdict, strategy), width="stretch")
    st.info(STRATEGIES[strategy]["action"])
    st.plotly_chart(charts.contributions(M.explain_tile(tm, vals, ref)), width="stretch")

st.divider()
left, right = st.columns(2)
with left:
    f = st.selectbox("Sensitivity: vary one feature", FEATURES)
    grid = np.linspace(float(ref[f].quantile(0.01)), float(ref[f].quantile(0.99)), 60)
    xs = pd.concat([x] * len(grid), ignore_index=True).assign(**{f: grid})
    st.plotly_chart(charts.sensitivity(grid, tm.predict_proba(xs), f, vals[f], tm.threshold), width="stretch")
with right:
    st.markdown("**5 most similar historical tiles** (standardised distance)")
    nn = nearest_tiles(ref, x)
    st.dataframe(nn[FEATURES + [LABEL, "distance"]].style.format(precision=3), hide_index=True, width="stretch")
    st.caption(f"{nn[LABEL].mean():.0%} of the nearest neighbours were labelled safe.")
