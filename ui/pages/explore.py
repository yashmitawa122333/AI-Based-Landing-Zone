"""Explore Data: feature meaning, distributions and relationships."""
import pandas as pd
import streamlit as st

from lzsafe import data as D
from lzsafe.config import FEATURES, LABEL
from ui import charts, state
from ui.components import feature_glossary
from ui.theme import LABEL_NAMES

st.title("Explore Data")
paths = state.dataset_paths()
name = st.selectbox("Dataset", list(paths), index=state.index_of(paths, st.session_state.train_ds))
df, _ = D.validate_and_clean(state.get_dataset(paths[name]), require_label=False)
has_label = LABEL in df.columns
plot_df = df.assign(Safety=df[LABEL].map(LABEL_NAMES)) if has_label else df

st.subheader("What each feature means")
feature_glossary()

left, right = st.columns(2)
with left:
    f = st.selectbox("Feature distribution", FEATURES)
    st.plotly_chart(charts.feature_histogram(plot_df, f, has_label), width="stretch")
    if has_label:
        st.dataframe(plot_df.groupby("Safety")[f].agg(["mean", "median", "std"]).round(3), width="stretch")
with right:
    corr = df[FEATURES + ([LABEL] if has_label else [])].corr()
    st.plotly_chart(charts.correlation_matrix(corr), width="stretch")

left, right = st.columns(2)
with left:
    a = st.selectbox("X axis", FEATURES, index=0)
    b = st.selectbox("Y axis", FEATURES, index=1)
    st.plotly_chart(charts.feature_scatter(plot_df, a, b, has_label), width="stretch")
with right:
    if has_label:
        st.markdown("**Safe rate by slope band** (the strongest single driver)")
        bands = pd.cut(df.slope_deg, [0, 4, 8, 12, 16, 45], include_lowest=True).astype(str)
        table = df.groupby(bands, observed=True)[LABEL].agg(["mean", "size"]).reset_index()
        st.plotly_chart(charts.safe_rate_bar(table, "slope_deg", "slope band (deg)"), width="stretch")
    if has_label and "terrain" in df:
        st.markdown("**Safe rate by terrain**")
        table = df.groupby("terrain")[LABEL].agg(["mean", "size"]).sort_values("mean").reset_index()
        st.plotly_chart(charts.safe_rate_bar(table, "terrain", "terrain", height=320), width="stretch")
