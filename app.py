"""SkyLand - AI Landing Zone Safety console.

Run:  .venv\\Scripts\\streamlit run app.py

Layout:
    app.py              entry point: page config, navigation, sidebar status
    ui/state.py         session state, caching, dataset & model helpers
    ui/theme.py         colours and chart defaults
    ui/charts.py        all Plotly figure builders
    ui/components.py    small reusable widgets
    ui/pages/*.py       one file per page
"""
import streamlit as st

from ui import state
from ui.components import sidebar_header, sidebar_model_status
from ui.theme import APP_ICON, APP_NAME

st.set_page_config(page_title=f"{APP_NAME} - Landing Zone Safety", page_icon=APP_ICON, layout="wide")
state.init()

pages = {
    "Home": [
        st.Page("ui/pages/overview.py", title="Overview", icon="🏠", default=True),
    ],
    "Data": [
        st.Page("ui/pages/dataset_manager.py", title="Dataset Manager", icon="🗂️"),
        st.Page("ui/pages/explore.py", title="Explore Data", icon="📊"),
    ],
    "Model": [
        st.Page("ui/pages/model_lab.py", title="Model Lab", icon="🤖"),
        st.Page("ui/pages/tile_inspector.py", title="Tile Inspector", icon="🎯"),
    ],
    "Mission": [
        st.Page("ui/pages/landing_map.py", title="Landing Map", icon="🗺️"),
        st.Page("ui/pages/flight_sim.py", title="Flight Simulator", icon="🚁"),
    ],
}

sidebar_header()
page = st.navigation(pages)
sidebar_model_status()
page.run()
