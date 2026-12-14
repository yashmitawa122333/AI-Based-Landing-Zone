"""Dataset Manager: view, edit, upload, add, generate and restore datasets."""
from pathlib import Path

import pandas as pd
import streamlit as st

from lzsafe import data as D
from lzsafe import model as M
from lzsafe import realdata as R
from lzsafe import synth
from lzsafe.config import DATA_DIR, FEATURE_INFO, FEATURE_RANGES, FEATURES, LABEL, ORIGINAL_DATASET
from ui import charts, state
from ui.components import metric_row


def _save(df: pd.DataFrame, path: Path, message: str) -> None:
    D.save_dataset(df, path)
    state.data_changed()
    st.success(message)


def tab_edit(df: pd.DataFrame, name: str, path: Path) -> None:
    st.caption("Edit cells, add rows at the bottom, or select rows and press Delete. Then save.")
    edited = st.data_editor(df, num_rows="dynamic", width="stretch", height=420, key=f"ed_{name}")
    c = st.columns([1, 1, 3])
    if c[0].button("💾 Save changes", type="primary"):
        _, rep = D.validate_and_clean(edited, require_label=LABEL in edited.columns, clip=False)
        if rep.errors:
            st.error(rep.as_text())
        else:
            _save(edited, path, f"Saved {len(edited)} rows (snapshot kept in data/versions/).")
    c[1].download_button("⬇️ Download CSV", df.to_csv(index=False).encode(), file_name=name, mime="text/csv")
    if name == ORIGINAL_DATASET.name and c[2].button("🔄 Re-download capstone data from Google Sheet"):
        try:
            _save(D.download_original(), path, "Refreshed from Google Sheet.")
        except Exception as e:
            st.error(f"Download failed: {e}")


def tab_upload(df: pd.DataFrame, path: Path) -> None:
    up = st.file_uploader("CSV with the 8 feature columns (+ label to train, + x,y to map)", type=["csv"])
    if up is None:
        return
    new, rep = D.validate_and_clean(D.load_csv(up.getvalue()), require_label=False)
    st.code(rep.as_text())
    st.dataframe(new.head(20), width="stretch")
    mode = st.radio("What to do", ["Append to selected dataset", "Replace selected dataset", "Save as new dataset"],
                    horizontal=True)
    new_name = None
    if mode == "Save as new dataset":
        new_name = st.text_input("New dataset file name", value=Path(up.name).stem + ".csv")
    if st.button("Apply upload", type="primary", disabled=bool(rep.errors)):
        if mode.startswith("Append"):
            out, target = D.append_rows(df, new), path
        elif mode.startswith("Replace"):
            out, target = new, path
        else:
            out, target = new, DATA_DIR / (new_name if new_name.endswith(".csv") else new_name + ".csv")
        _save(out, target, f"Wrote {len(out)} rows to {target.name}.")


def tab_add_tile(df: pd.DataFrame, path: Path) -> None:
    st.caption("Log a newly surveyed / inspected tile (e.g. ground truth from a field visit).")
    with st.form("add_tile"):
        cols = st.columns(4)
        vals = {}
        for i, f in enumerate(FEATURES):
            lo, hi = FEATURE_RANGES[f]
            default = float(df[f].median()) if f in df else float(lo)
            vals[f] = cols[i % 4].number_input(FEATURE_INFO[f]["name"], float(lo), float(hi), default, format="%.4f")
        label = st.radio("Ground-truth label", ["Safe (1)", "Unsafe (0)"], horizontal=True)
        coords = {}
        if D.has_coordinates(df):
            c = st.columns(2)
            coords["x"] = c[0].number_input("x", 0, 10_000, 0)
            coords["y"] = c[1].number_input("y", 0, 10_000, 0)
        if st.form_submit_button("Add tile & save", type="primary"):
            row = pd.DataFrame([{**vals, **coords, LABEL: 1 if label.startswith("Safe") else 0}])
            _save(D.append_rows(df, row), path, "Tile added.")


def tab_generate() -> None:
    st.caption("Simulate a drone survey of a new site: spatially coherent terrain with the same 8 features.")
    c = st.columns(4)
    width = c[0].slider("Width (tiles)", 20, 120, 60, 5)
    height = c[1].slider("Height (tiles)", 15, 90, 40, 5)
    seed = int(c[2].number_input("Random seed", 0, 99_999, 11))
    time_of_day = c[3].selectbox("Time of day", ["noon", "morning", "evening"])
    c = st.columns(4)
    forest = c[0].slider("Forest", 0.0, 1.0, 0.5)
    urban = c[1].slider("Urban", 0.0, 1.0, 0.5)
    hills = c[2].slider("Hilliness", 0.0, 1.0, 0.5)
    lake = c[3].checkbox("Lake", True)

    site = synth.generate_site(width, height, seed, forest, urban, hills, lake, time_of_day)
    st.plotly_chart(charts.terrain_map(site, f"Terrain preview - {len(site)} tiles, {site.label.mean():.0%} safe",
                                       ["slope_deg", "object_density", "label"], height=420), width="stretch")
    fname = st.text_input("Save as", f"site_seed{seed}.csv")
    if st.button("💾 Save site dataset", type="primary"):
        _save(site, DATA_DIR / fname, f"Saved {fname}. Use it in Landing Map, or as training data.")


def tab_real_images() -> None:
    st.markdown(f"""
Turn **real drone photos with semantic masks** into a tile dataset (one site per photo).

1. Request the *Semantic Drone Dataset* from TU Graz: [{R.DATASET_URL}]({R.DATASET_URL}).
   Their form includes a licence: **non-commercial use, cite the dataset, do not redistribute.**
2. Unzip it into `{R.RAW_DIR.relative_to(R.DATA_DIR.parent)}` (any sub-folder layout works; photos are matched to
   mask PNGs with the same file name). Other datasets work too if they follow the same pattern.
3. Build the dataset below, then **train a model on it**: features measured on photos differ from the capstone
   numbers, so a capstone-trained model does not transfer well.

The raw photos and the derived CSV are git-ignored so they are never committed or shared.
""")
    c = st.columns(4)
    root = Path(c[0].text_input("Dataset folder", str(R.RAW_DIR)))
    tile_px = c[1].select_slider("Tile size (px at working resolution)", [32, 48, 64, 96, 128], 64)
    work_px = c[2].select_slider("Working resolution (longer side, px)", [600, 900, 1200, 1800, 2400], 1200)
    max_images = c[3].number_input("Max photos (0 = all)", 0, 10_000, 40)
    c = st.columns(3)
    safe_min = c[0].slider("Tile is safe if landable surface ≥", 0.5, 1.0, 0.85, 0.05,
                           help="Landable = paved area, dirt, grass, gravel.")
    harmonize = c[1].checkbox("Map features onto capstone scale", True,
                              help="Quantile-match image texture features to the capstone distributions.")
    train_after = c[2].checkbox("Train a model on the result", True)

    if not root.exists():
        st.info(f"Folder `{root}` not found yet. Download and unzip the dataset there first.")
        return
    pairs = R.find_pairs(root)
    st.write(f"Found **{len(pairs)}** photo/mask pairs.")
    if not pairs or not st.button("📷 Build real-image dataset", type="primary"):
        return

    bar = st.progress(0.0, "Starting...")
    settings = R.ImportSettings(tile_px=int(tile_px), work_px=int(work_px), max_images=int(max_images) or None,
                                safe_surface_min=float(safe_min), harmonize=harmonize)
    ref, _ = D.validate_and_clean(state.get_dataset(ORIGINAL_DATASET))
    try:
        res = R.build_dataset(root, settings, ref,
                              progress=lambda i, n, name: bar.progress(i / n, f"{i + 1}/{n}: {name}"))
    except Exception as e:
        bar.empty()
        st.error(str(e))
        return
    bar.progress(1.0, "Done")
    R.save_result(res)
    state.data_changed()
    for w in res.warnings:
        st.warning(w)
    t = res.tiles
    st.success(f"Saved {len(t):,} tiles from {t.site_id.nunique()} photos to `{R.REAL_DATASET.name}` "
               f"({t.label.mean():.0%} safe).")
    st.dataframe(t.groupby("terrain").agg(tiles=("label", "size"), safe_share=("label", "mean")).round(2)
                 .sort_values("tiles", ascending=False), width="stretch")
    if train_after:
        tm = state.train_model(D.dataset_fingerprint(t), "Gradient Boosting", 0.3, 42, 0.10, False, t)
        state.set_model(tm, R.REAL_DATASET.name)
        m = tm.metrics()
        st.success(f"Trained Gradient Boosting on the real tiles: ROC-AUC {m['roc_auc']:.3f}, "
                   f"false-safe rate {m['false_safe_rate']:.0%} at threshold {tm.threshold:.2f}. "
                   "It is now the active model (Landing Map and Flight Simulator use it).")
        st.caption("Note: tiles from the same photo are correlated, so a random split is optimistic. "
                   "For a strict estimate hold out whole photos.")


def tab_versions(path: Path) -> None:
    versions = D.list_versions(path.stem)
    if not versions:
        st.info("No snapshots yet for this dataset.")
        return
    v = st.selectbox("Snapshot", [p.name for p in versions])
    vdf = D.load_csv(D.VERSIONS_DIR / v)
    st.write(f"{len(vdf)} rows")
    st.dataframe(vdf.head(50), width="stretch")
    if st.button("↩️ Restore this snapshot"):
        _save(vdf, path, "Restored.")


# --- page ------------------------------------------------------------------------
st.title("Dataset Manager")
st.caption("Every save writes a timestamped snapshot to `data/versions/` so you can roll back.")

paths = state.dataset_paths()
name = st.selectbox("Dataset", list(paths), index=state.index_of(paths, st.session_state.train_ds))
path = paths[name]
df = state.get_dataset(path)
_, report = D.validate_and_clean(df, require_label=LABEL in df.columns)

metric_row([
    ("Rows", f"{len(df):,}"),
    ("Columns", str(df.shape[1])),
    ("Safe share", f"{df[LABEL].mean():.0%}" if LABEL in df else "n/a"),
    ("Has x/y coordinates", "yes" if D.has_coordinates(df) else "no"),
])
with st.expander("Validation report", expanded=bool(report.errors)):
    st.code(report.as_text())

t_edit, t_up, t_add, t_gen, t_real, t_ver = st.tabs(["✏️ View & edit", "⬆️ Upload / merge", "➕ Add tile",
                                                      "🗺️ Generate survey site", "📷 Import real drone images",
                                                      "🕓 Versions"])
with t_edit:
    tab_edit(df, name, path)
with t_up:
    tab_upload(df, path)
with t_add:
    tab_add_tile(df, path)
with t_gen:
    tab_generate()
with t_real:
    tab_real_images()
with t_ver:
    tab_versions(path)
