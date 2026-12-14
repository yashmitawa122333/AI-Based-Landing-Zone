"""Landing Map: score a survey site, assign strategies and plan the landing."""
import numpy as np
import streamlit as st
from sklearn.metrics import roc_auc_score

from lzsafe import data as D
from lzsafe import spatial as S
from lzsafe.config import DEFAULT_DECISION, LABEL, SEQUENTIAL, STRATEGIES
from ui import charts, state
from ui.theme import STRAT_LETTER


def policy_controls(default_threshold: float, width: int, height: int) -> dict:
    with st.sidebar:
        st.markdown("### Decision policy")
        safe_t = st.slider("Safe threshold", 0.3, 0.99, float(max(default_threshold, 0.5)), 0.01)
        restrict_t = st.slider("Restrict below", 0.05, float(safe_t), min(0.4, float(safe_t) - 0.01), 0.01)
        min_conf = st.slider("Min perception confidence", 0.5, 0.99, DEFAULT_DECISION["min_confidence"], 0.01)
        buffer = st.checkbox("Safety buffer around restricted cells", True)
        st.markdown("### Drone")
        max_dist = int(np.hypot(width, height)) + 1
        dx = st.slider("Drone x", 0, width - 1, width // 2)
        dy = st.slider("Drone y", 0, height - 1, height // 2)
        max_range = st.slider("Max range (tiles)", 5, max_dist, max_dist)
        separation = st.slider("Min separation of fallbacks (cells)", 1.0, 6.0, 2.5, 0.5)
    return dict(safe_t=safe_t, restrict_t=restrict_t, min_conf=min_conf, buffer=buffer,
                drone=(dx, dy), max_range=max_range, separation=separation)


def summary_cards(cells, scored) -> None:
    cols = st.columns(5)
    counts = cells.strategy.value_counts()
    for col, s in zip(cols, STRATEGIES):
        n = counts.get(s, 0)
        col.metric(f"{STRAT_LETTER[s]} {s}", f"{n} cells", f"{n / len(cells):.0%}", delta_color="off")
    if LABEL in scored:
        cols[4].metric("Model AUC on this site", f"{roc_auc_score(scored[LABEL], scored.p_safe):.3f}",
                       help="Site labels = post-survey ground truth; the model never saw this site.")


def mission_plan(plan, cells, site_name: str) -> None:
    st.markdown("#### Mission plan")
    if plan.empty:
        st.error("No landable cell in range → Return-To-Home / hold and ask operator.")
    else:
        cols = ["role", "gx", "gy", "strategy", "safety", "conf", "distance"] + (["terrain"] if "terrain" in plan else [])
        st.dataframe(plan[cols].style.format(precision=2), hide_index=True, width="stretch")
    for step in S.fallback_policy(plan):
        st.markdown(f"- {step}")
    st.download_button("⬇️ Download cell strategies CSV", cells.to_csv(index=False).encode(),
                       f"strategies_{site_name}", "text/csv")


def detail_tabs(scored, cells, policy: dict, cell: int) -> None:
    tabs = st.tabs(["Safety probability (cells)", "Tile-level probability", "Perception confidence",
                    "Terrain", "Prediction vs ground truth", "Strategy table"])
    with tabs[0]:
        st.plotly_chart(charts.cell_safety_heatmap(cells, policy["safe_t"], cell), width="stretch")
    with tabs[1]:
        st.plotly_chart(charts.tile_heatmap(scored, "p_safe", "Tile-level P(safe)",
                                            charts.diverging_scale(policy["safe_t"]), 0, 1, "P(safe)"), width="stretch")
    with tabs[2]:
        st.plotly_chart(charts.tile_heatmap(scored, "confidence_score", "Perception confidence", SEQUENTIAL,
                                            cbar="conf"), width="stretch")
    with tabs[3]:
        if "terrain" in scored:
            st.plotly_chart(charts.terrain_map(scored, hover_data=["p_safe", "slope_deg", "object_density"]),
                            width="stretch")
        else:
            st.info("This site has no terrain column.")
    with tabs[4]:
        if LABEL in scored:
            st.plotly_chart(charts.outcome_map(scored, policy["safe_t"]), width="stretch")
            if "true_safe" in cells:
                st.dataframe(cells.groupby("strategy").agg(cells=("gx", "size"), truly_safe_share=("true_safe", "mean"))
                             .round(3), width="stretch")
        else:
            st.info("No ground-truth labels for this site.")
    with tabs[5]:
        st.dataframe(cells.sort_values(["strategy_rank", "safety"], ascending=False), hide_index=True, width="stretch")


# --- page ------------------------------------------------------------------------
st.title("Landing Map & Autonomy")
tm = state.current_model()
sites = state.spatial_datasets()
if not sites:
    st.warning("No dataset with x/y coordinates. Generate one in Dataset Manager.")
    st.stop()

c = st.columns([2, 2, 2, 1, 1])
site_name = c[0].selectbox("Survey dataset", list(sites), index=state.index_of(sites, st.session_state.site_ds))
st.session_state.site_ds = site_name
tiles, _ = D.validate_and_clean(state.get_dataset(sites[site_name]), require_label=False)
tiles, site_id = state.pick_site(tiles, "map_site", c[1])
scenario = c[2].selectbox("Scenario (what-if)", list(S.SCENARIOS))
intensity = c[3].slider("Intensity", 0.0, 2.0, 1.0, 0.1, disabled=scenario.startswith("Nominal"))
cell = c[4].slider("Cell size (tiles)", 1, 8, 3)
tiles = S.apply_scenario(tiles, scenario, intensity)
policy = policy_controls(tm.threshold, int(tiles.x.max()) + 1, int(tiles.y.max()) + 1)

scored = S.score_tiles(tm, tiles)
cells = S.assign_strategies(S.aggregate(scored, cell), policy["safe_t"], policy["restrict_t"],
                            policy["min_conf"], policy["buffer"])
plan = S.plan_landing(cells, policy["drone"], cell, policy["max_range"], min_separation=policy["separation"])

summary_cards(cells, scored)
left, right = st.columns([3, 2])
with left:
    fig = charts.strategy_map(cells, plan, policy["drone"], cell)
    W, H = int(tiles.x.max()) + 1, int(tiles.y.max()) + 1
    photo = state.site_background(site_id, W, H)
    if photo is not None and st.toggle("Show drone photo under the map", True):
        fig.update_traces(opacity=0.55, selector=dict(type="heatmap"))
        charts.add_background(fig, photo, W / cell, H / cell)
    st.plotly_chart(fig, width="stretch")
with right:
    mission_plan(plan, cells, site_name)
detail_tabs(scored, cells, policy, cell)
