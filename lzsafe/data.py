"""Dataset loading, validation, cleaning and versioned saving.

The dataset is meant to be *updatable*: new survey tiles can be appended,
rows edited in the UI, or the whole dataset replaced. Every save keeps a
timestamped copy in data/versions/ so you can always roll back.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, FEATURE_RANGES, FEATURES, LABEL, VERSIONS_DIR

GOOGLE_SHEET_CSV = (
    "https://docs.google.com/spreadsheets/d/"
    "1tCQf9YVzj8zET1bjTlettAV5WfyeNpo4EBEjo5H1Z9Y/export?format=csv"
)


@dataclass
class ValidationReport:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_rows_in: int = 0
    n_rows_out: int = 0

    def as_text(self) -> str:
        lines = [f"Rows in: {self.n_rows_in}, rows kept: {self.n_rows_out}"]
        lines += [f"ERROR: {e}" for e in self.errors]
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


def load_csv(path_or_buffer) -> pd.DataFrame:
    if isinstance(path_or_buffer, (bytes, bytearray)):
        path_or_buffer = io.BytesIO(path_or_buffer)
    df = pd.read_csv(path_or_buffer)
    df.columns = [c.strip() for c in df.columns]
    return df


def download_original(dest: Path | None = None) -> pd.DataFrame:
    """Re-download the capstone dataset from the Google Sheet."""
    df = pd.read_csv(GOOGLE_SHEET_CSV)
    if dest is not None:
        df.to_csv(dest, index=False)
    return df


def validate_and_clean(df: pd.DataFrame, require_label: bool = True,
                       clip: bool = True) -> tuple[pd.DataFrame, ValidationReport]:
    """Check schema, coerce types, drop bad rows, clip to physical ranges."""
    rep = ValidationReport(n_rows_in=len(df))
    df = df.copy()

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        rep.ok = False
        rep.errors.append(f"Missing required feature columns: {missing}")
        return df, rep
    if require_label and LABEL not in df.columns:
        rep.ok = False
        rep.errors.append(f"Missing '{LABEL}' column (needed for training).")
        return df, rep

    num_cols = FEATURES + ([LABEL] if LABEL in df.columns else [])
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    n_nan = int(df[FEATURES].isna().any(axis=1).sum())
    if n_nan:
        rep.warnings.append(f"Dropped {n_nan} rows with missing / non-numeric feature values.")
        df = df.dropna(subset=FEATURES)

    if LABEL in df.columns:
        bad = ~df[LABEL].isin([0, 1])
        if bad.any():
            rep.warnings.append(f"Dropped {int(bad.sum())} rows whose label is not 0/1.")
            df = df[~bad]
        df[LABEL] = df[LABEL].astype(int)

    for c, (lo, hi) in FEATURE_RANGES.items():
        out = ((df[c] < lo) | (df[c] > hi)).sum()
        if out:
            msg = f"{int(out)} values of '{c}' outside physical range [{lo}, {hi}]"
            if clip:
                df[c] = df[c].clip(lo, hi)
                msg += " -> clipped"
            rep.warnings.append(msg)

    dups = int(df.duplicated().sum())
    if dups:
        rep.warnings.append(f"{dups} exact duplicate rows found (kept).")

    rep.n_rows_out = len(df)
    return df.reset_index(drop=True), rep


def has_coordinates(df: pd.DataFrame) -> bool:
    return {"x", "y"}.issubset(df.columns)


def save_dataset(df: pd.DataFrame, path: Path, keep_version: bool = True) -> Path | None:
    """Save dataset and (optionally) a timestamped snapshot for rollback."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    if keep_version:
        VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap = VERSIONS_DIR / f"{path.stem}_{stamp}.csv"
        df.to_csv(snap, index=False)
        return snap
    return None


def list_datasets() -> list[Path]:
    DATA_DIR.mkdir(exist_ok=True)
    return sorted(p for p in DATA_DIR.glob("*.csv"))


def list_versions(stem: str | None = None) -> list[Path]:
    if not VERSIONS_DIR.exists():
        return []
    pats = f"{stem}_*.csv" if stem else "*.csv"
    return sorted(VERSIONS_DIR.glob(pats), reverse=True)


def append_rows(base: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Append new tiles, aligning columns (missing columns become NaN)."""
    cols = list(dict.fromkeys(list(base.columns) + list(new.columns)))
    return pd.concat([base.reindex(columns=cols), new.reindex(columns=cols)],
                     ignore_index=True)


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Cheap content hash, used for caching trained models."""
    return str(pd.util.hash_pandas_object(df, index=False).sum() & 0xFFFFFFFFFFFF) + f"_{len(df)}"


def summary(df: pd.DataFrame) -> dict:
    out = {"rows": len(df), "columns": df.shape[1], "has_coords": has_coordinates(df)}
    if LABEL in df.columns:
        out["safe_ratio"] = float(np.mean(df[LABEL] == 1))
    return out
