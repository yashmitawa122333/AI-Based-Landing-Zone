"""Small reusable UI blocks."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from lzsafe.config import FEATURE_INFO, FEATURES, STRATEGIES

from .theme import APP_ICON, APP_NAME, STRAT_LETTER


def sidebar_header() -> None:
    st.sidebar.title(f"{APP_ICON} {APP_NAME}")
    st.sidebar.caption("AI landing-zone safety console")


def sidebar_model_status() -> None:
    tm = st.session_state.get("model")
    if tm is None:
        st.sidebar.info("No model trained yet. A default one is trained automatically when needed.")
        return
    st.sidebar.success(f"Model: **{tm.name}**  \nthreshold {tm.threshold:.2f} · AUC {tm.metrics()['roc_auc']:.3f}"
                       f"  \ntrained on `{st.session_state.get('model_ds', '?')}`")


def metric_row(items: list[tuple[str, str]]) -> None:
    """Render a row of (label, value) metrics."""
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def feature_glossary() -> None:
    st.dataframe(pd.DataFrame([{
        "feature": f,
        "source": FEATURE_INFO[f]["source"],
        "meaning": FEATURE_INFO[f]["meaning"],
        "why it matters for landing": FEATURE_INFO[f]["safety"],
        "direction": FEATURE_INFO[f]["direction"],
    } for f in FEATURES]), hide_index=True, width="stretch")


def strategy_legend() -> None:
    st.dataframe(pd.DataFrame([{"strategy": k, "symbol": STRAT_LETTER[k], "action": v["action"]}
                               for k, v in STRATEGIES.items()]), hide_index=True, width="stretch")
