"""Session state, caching and dataset helpers shared across pages."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from lzsafe import data as D
from lzsafe import model as M
from lzsafe import synth
from lzsafe.config import DATA_DIR, ORIGINAL_DATASET, SPATIAL_DATASET

DEFAULT_MODEL = dict(name="Logistic Regression", test_size=0.3, seed=42, max_fsr=0.10, calibrate=False)


# --- startup -----------------------------------------------------------------
def init() -> None:
    """Make sure default datasets exist and session keys are initialised."""
    _ensure_default_data()
    ss = st.session_state
    ss.setdefault("model", None)
    ss.setdefault("model_ds", None)
    ss.setdefault("train_ds", ORIGINAL_DATASET.name)
    ss.setdefault("site_ds", SPATIAL_DATASET.name)


def _ensure_default_data() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if not ORIGINAL_DATASET.exists():
        try:
            D.download_original(ORIGINAL_DATASET)
        except Exception as e:  # offline
            st.warning(f"Could not download capstone dataset: {e}")
    if not SPATIAL_DATASET.exists():
        synth.generate_site().to_csv(SPATIAL_DATASET, index=False)


# --- datasets ----------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read_dataset(path: str, mtime: float) -> pd.DataFrame:
    return D.load_csv(path)


def get_dataset(path: Path) -> pd.DataFrame:
    """Cached read that refreshes automatically when the file changes on disk."""
    return _read_dataset(str(path), path.stat().st_mtime)


def dataset_paths() -> dict[str, Path]:
    return {p.name: p for p in D.list_datasets()}


def _columns(path: Path) -> list[str]:
    try:
        return list(pd.read_csv(path, nrows=0).columns)
    except Exception:
        return []


def labeled_datasets() -> dict[str, Path]:
    return {n: p for n, p in dataset_paths().items() if "label" in _columns(p)}


def spatial_datasets() -> dict[str, Path]:
    return {n: p for n, p in dataset_paths().items() if {"x", "y"}.issubset(_columns(p))}


def index_of(options, value, default: int = 0) -> int:
    options = list(options)
    return options.index(value) if value in options else default


def data_changed() -> None:
    """Call after writing any dataset so cached reads are refreshed."""
    st.cache_data.clear()


# --- models ------------------------------------------------------------------
@st.cache_resource(show_spinner="Training model...")
def train_model(fingerprint: str, name: str, test_size: float, seed: int,
                max_fsr: float, calibrate: bool, _df: pd.DataFrame):
    return M.train(_df, name, test_size, seed, max_fsr, calibrate)


@st.cache_data(show_spinner="Cross-validating all models...")
def compare_models(fingerprint: str, _df: pd.DataFrame) -> pd.DataFrame:
    return M.compare_models(_df)


@st.cache_data(show_spinner="Computing permutation importance...")
def permutation_importance(key: str, _tm) -> pd.DataFrame:
    return M.permutation_importances(_tm)


def set_model(tm, dataset_name: str) -> None:
    st.session_state.model = tm
    st.session_state.model_ds = dataset_name
    st.session_state.train_ds = dataset_name


def current_model():
    """Return the active model, training a default one on first use."""
    ss = st.session_state
    if ss.model is None:
        path = dataset_paths().get(ss.train_ds, ORIGINAL_DATASET)
        df, _ = D.validate_and_clean(get_dataset(path))
        set_model(train_model(D.dataset_fingerprint(df), _df=df, **DEFAULT_MODEL), path.name)
    return ss.model


def reference_data() -> pd.DataFrame:
    """The (cleaned) dataset the active model was trained on."""
    name = st.session_state.get("model_ds") or ORIGINAL_DATASET.name
    df, _ = D.validate_and_clean(get_dataset(dataset_paths().get(name, ORIGINAL_DATASET)))
    return df


# --- sites -----------------------------------------------------------------------
def pick_site(tiles: pd.DataFrame, key: str, container=st) -> tuple[pd.DataFrame, str | None]:
    """If a dataset holds several sites (e.g. one per real photo), let the user choose one.

    Returns the tiles of the chosen site and its site_id (None for single-site data).
    """
    if "site_id" not in tiles or tiles["site_id"].nunique() <= 1:
        sid = str(tiles["site_id"].iloc[0]) if "site_id" in tiles and len(tiles) else None
        return tiles, sid
    ids = sorted(tiles["site_id"].astype(str).unique())
    sid = container.selectbox(f"Site / photo ({len(ids)} available)", ids, key=key)
    return tiles[tiles["site_id"].astype(str) == sid].reset_index(drop=True), sid


def site_background(site_id: str | None, width: int, height: int):
    """Original photo for real-image sites (None for simulated sites)."""
    if site_id is None:
        return None
    from lzsafe.realdata import site_image
    return site_image(site_id, width, height)
