"""Flight Simulator: watch the drone search, plan, descend, abort and land in real time."""
import time

import pandas as pd
import streamlit as st

from lzsafe import data as D
from lzsafe import flight as F
from ui import charts, state

PHASE_HELP = {
    "SEARCH": "scanning for a landable cell", "APPROACH": "flying to the target cell",
    "DESCEND": "descending over the target", "CONFIRM": "hovering for a high-resolution rescan",
    "FINAL": "final descent", "CLIMB": "climbing after an abort", "RTH": "returning to home",
    "LANDED": "on the ground", "HOME": "back at home", "CRASHED": "battery depleted",
}
SPEEDS = {"1x (real time)": 1.0, "4x": 4.0, "16x": 16.0, "Instant": 0.0}


def controls(W: int, H: int, tm):
    with st.sidebar:
        st.markdown("### Mission")
        sx = st.slider("Start x (tiles)", 0, W - 1, 2)
        sy = st.slider("Start y (tiles)", 0, H - 1, 2)
        intruder = st.checkbox("Person walks into the landing zone", True,
                               help="Tests the abort-and-fallback logic during descent.")
        delay = st.slider("...seconds after descent starts", 1, 20, 4, disabled=not intruder)
        st.markdown("### Drone")
        cruise = st.slider("Cruise altitude (m)", 20, 120, 60, 5)
        speed = st.slider("Speed (m/s)", 2, 20, 10)
        tile_m = st.number_input("Tile size on the ground (m)", 0.5, 50.0, 10.0, 0.5,
                                 help="10 m for simulated sites; ~0.5-2 m for close-range real photos.")
        endurance = st.slider("Battery endurance (s)", 60, 1800, 600, 30)
        st.markdown("### Playback")
        sim_speed = st.select_slider("Simulation speed", list(SPEEDS), "4x")
        seed = st.number_input("Random seed", 0, 9999, 0)
    cfg = F.default_config(tm, start=(float(sx), float(sy)), intruder=intruder, intruder_delay_s=float(delay),
                           cruise_alt=float(cruise), speed=float(speed), tile_m=float(tile_m),
                           endurance_s=float(endurance), seed=int(seed))
    return cfg, SPEEDS[sim_speed]


def telemetry(slot, sim_or_frame, aborts: int) -> None:
    f = sim_or_frame
    with slot.container():
        c = st.columns(6)
        c[0].metric("Time", f"{f.t:.0f} s")
        c[1].metric("Phase", f.phase, help=PHASE_HELP.get(f.phase, ""))
        c[2].metric("Altitude", f"{f.alt:.0f} m")
        c[3].metric("Battery", f"{f.battery:.0%}")
        c[4].metric("Camera footprint", f"r = {f.footprint:.1f} tiles")
        c[5].metric("Aborts", aborts)


def render(slots, sim: F.FlightSim, frame_idx: int, background, key: str) -> None:
    frames = sim.frames[: frame_idx + 1]
    fr = frames[-1]
    telemetry(slots["telemetry"], fr, sum("ABORT" in e for f in frames for e in f.events))
    slots["map"].plotly_chart(
        charts.sim_frame(fr, [(f.x, f.y) for f in frames], sim.W, sim.H, sim.cfg.cell, sim.cfg.safe_threshold,
                         background), width="stretch", key=key)
    log = [f"t={f.t:5.0f}s  {e}" for f in frames for e in f.events]
    slots["log"].code("\n".join(log[-14:]) or "Waiting for take-off...", language=None)


# --- page ------------------------------------------------------------------------
st.title("Flight Simulator")
st.caption("The drone only knows what its camera has seen (grey = never observed). Its belief sharpens as it "
           "descends; it re-plans every second and aborts if the landing zone changes.")

tm = state.current_model()
sites = state.spatial_datasets()
if not sites:
    st.warning("No dataset with x/y coordinates. Generate one in Dataset Manager.")
    st.stop()

c = st.columns([2, 2])
ds = c[0].selectbox("Survey dataset", list(sites), index=state.index_of(sites, st.session_state.site_ds))
tiles, _ = D.validate_and_clean(state.get_dataset(sites[ds]), require_label=False)
tiles, site_id = state.pick_site(tiles, "sim_site", c[1])
W, H = int(tiles.x.max()) + 1, int(tiles.y.max()) + 1
background = state.site_background(site_id, W, H)
cfg, speedup = controls(W, H, tm)

launch = st.button("🚁 Launch mission", type="primary")
slots = {"telemetry": st.empty()}
left, right = st.columns([3, 2])
slots["map"] = left.empty()
with right:
    st.markdown("#### Mission log")
    slots["log"] = st.empty()

if launch:
    sim = F.FlightSim(tm, tiles, cfg)
    i = 0
    while not sim.done:
        t0 = time.perf_counter()
        sim.step()
        if speedup:
            render(slots, sim, i, background, key=f"live_{i}")
            time.sleep(max(0.0, cfg.dt / speedup - (time.perf_counter() - t0)))
        i += 1
    st.session_state.sim = {"sim": sim, "site": (ds, site_id), "background": background}

result = st.session_state.get("sim")
if result is None:
    st.info("Set up the mission in the sidebar and press **Launch mission**.")
    st.stop()

sim = result["sim"]
n = len(sim.frames)
summary = sim.summary()
(st.success if summary["outcome"].startswith("Safe") else st.error)(f"**{summary['outcome']}**")
step = st.slider("Replay: frame", 1, n, n, help="Scrub through the recorded flight.") - 1
render(slots, sim, step, result["background"], key=f"replay_{step}")

tab_3d, tab_alt, tab_sum = st.tabs(["3-D flight path", "Altitude profile", "Mission summary"])
with tab_3d:
    ground = tiles.pivot(index="y", columns="x", values="elevation_m").values if "elevation_m" in tiles else None
    st.plotly_chart(charts.sim_trajectory_3d(sim.frames[: step + 1], ground, sim.W, sim.H, sim.cfg.tile_m),
                    width="stretch")
with tab_alt:
    st.plotly_chart(charts.sim_altitude(sim.frames[: step + 1]), width="stretch")
with tab_sum:
    st.dataframe(pd.DataFrame([summary]).T.rename(columns={0: "value"}).astype(str), width="stretch")
    st.code("\n".join(sim.log), language=None)
