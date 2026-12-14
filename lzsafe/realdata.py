"""Turn real drone images + semantic masks into landing-tile datasets.

Built for the TU Graz *Semantic Drone Dataset* (400 nadir drone photos with
pixel-level class masks), but works with any folder of images that have a
same-named mask PNG next to them (index mask, or RGB mask + class_dict CSV).

Each image becomes one *site*; it is cut into a grid of tiles and every tile
gets the same 8 features as the capstone dataset:

| feature          | how it is measured on the real image                                  |
|------------------|------------------------------------------------------------------------|
| roughness        | texture energy: mean |Laplacian| of the grey image                     |
| edge_density     | share of pixels with a strong Sobel gradient                           |
| ndvi_mean        | visible-band vegetation index (ExG); RGB cameras have no NIR band      |
| shadow_fraction  | share of dark pixels (HSV value < 0.25)                                |
| brightness_std   | std-dev of grey level                                                  |
| object_density   | share of pixels the mask marks as obstacles (person, car, pole...),    |
|                  | used as-is (already a 0-1 fraction)                                    |
|                  | i.e. what an object detector would report                              |
| confidence_score | share of pixels the annotators could label (not unlabeled/conflicting),|
|                  | rescaled linearly to the capstone range                                |
| slope_deg        | NOT measurable from a single RGB image -> filled with a neutral value  |

Labels come from the mask: a tile is SAFE when it is almost entirely a
landable surface (paved, dirt, grass, gravel) and contains no obstacle pixels.

Because raw image statistics live on a different scale than the capstone
features, `harmonize=True` maps the image-texture features onto the capstone
distribution (quantile matching) so a model trained on the capstone data can
be applied. Raw values are kept as raw_<feature> columns.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from .config import DATA_DIR, FEATURES

RAW_DIR = DATA_DIR / "raw" / "semantic_drone"
REAL_DATASET = DATA_DIR / "real_drone_tiles.csv"
REAL_SITES = DATA_DIR / "real_drone_sites.json"
DATASET_URL = "https://ivc.tugraz.at/research-project/semantic-drone-dataset/"

# Class order of the TU Graz index masks (pixel value = position in this list).
# If the download contains a class_dict CSV, that file is used instead.
TUGRAZ_CLASSES = [
    "unlabeled", "paved-area", "dirt", "grass", "gravel", "water", "rocks", "pool", "vegetation",
    "roof", "wall", "window", "door", "fence", "fence-pole", "person", "dog", "car", "bicycle",
    "tree", "bald-tree", "ar-marker", "obstacle", "conflicting",
]

SAFE_SURFACES = {"paved-area", "dirt", "grass", "gravel", "ar-marker"}
OBSTACLES = {"person", "dog", "car", "bicycle", "fence-pole", "obstacle"}
UNCERTAIN = {"unlabeled", "conflicting"}

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass
class ImportSettings:
    tile_px: int = 64             # tile size on the working-resolution image
    work_px: int = 1200           # longer image side after downscaling
    max_images: int | None = None
    safe_surface_min: float = 0.85
    max_obstacle_frac: float = 0.0
    harmonize: bool = True
    neutral_slope: float = 8.0    # capstone median slope, used because RGB cannot measure slope


@dataclass
class ImportResult:
    tiles: pd.DataFrame
    sites: dict[str, str]                       # site_id -> image path
    warnings: list[str] = field(default_factory=list)


# --- finding files -------------------------------------------------------------------
def find_class_dict(root: Path) -> list[tuple[str, tuple[int, int, int]]] | None:
    """Look for a CSV with columns name,r,g,b (Kaggle/TU Graz class_dict)."""
    for p in root.rglob("*.csv"):
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        cols = {c.strip().lower(): c for c in d.columns}
        if {"name", "r", "g", "b"}.issubset(cols):
            return [(str(r[cols["name"]]).strip(), (int(r[cols["r"]]), int(r[cols["g"]]), int(r[cols["b"]])))
                    for _, r in d.iterrows()]
    return None


def find_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Match every photo with a mask PNG of the same file stem (searches subfolders)."""
    images, masks = {}, {}
    for p in root.rglob("*"):
        if p.suffix.lower() not in IMAGE_EXT:
            continue
        rel_dir = str(p.relative_to(root).parent).lower()  # only folders below root count
        in_mask_dir = any(k in rel_dir for k in ("label", "mask", "gt", "semantic"))
        if p.suffix.lower() == ".png" and in_mask_dir:
            masks.setdefault(p.stem, []).append(p)
        elif not in_mask_dir:
            images[p.stem] = p
    pairs = []
    for stem, img in sorted(images.items()):
        cands = masks.get(stem, [])
        if not cands:
            continue
        # Prefer single-channel index masks over RGB colour masks.
        cands.sort(key=lambda m: Image.open(m).mode not in ("L", "P", "I", "I;16"))
        pairs.append((img, cands[0]))
    return pairs


# --- mask decoding ---------------------------------------------------------------------
def decode_mask(mask_img: Image.Image, class_dict) -> tuple[np.ndarray, list[str]]:
    """Return an integer class map and the class-name list it indexes."""
    if mask_img.mode in ("L", "P", "I", "I;16"):
        names = [n for n, _ in class_dict] if class_dict else TUGRAZ_CLASSES
        return np.asarray(mask_img).astype(np.int32), names
    if not class_dict:
        raise ValueError("RGB colour mask found but no class_dict CSV (name,r,g,b) to decode it.")
    rgb = np.asarray(mask_img.convert("RGB")).astype(np.int32)
    key = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    out = np.zeros(key.shape, np.int32)
    for i, (_, (r, g, b)) in enumerate(class_dict):
        out[key == ((r << 16) | (g << 8) | b)] = i
    return out, [n for n, _ in class_dict]


# --- per-image feature extraction ---------------------------------------------------------
def _tile_mean(a: np.ndarray, t: int) -> np.ndarray:
    h, w = a.shape[0] // t, a.shape[1] // t
    return a[:h * t, :w * t].reshape(h, t, w, t).mean(axis=(1, 3))


def image_tiles(img_path: Path, mask_path: Path, class_dict, s: ImportSettings) -> pd.DataFrame:
    img = Image.open(img_path).convert("RGB")
    scale = s.work_px / max(img.size)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    img = img.resize(size, Image.BILINEAR)
    cls, names = decode_mask(Image.open(mask_path).resize(size, Image.NEAREST), class_dict)

    rgb = np.asarray(img).astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    total = r + g + b + 1e-6
    exg = 2 * g / total - r / total - b / total                       # excess-green index
    grad = np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1))
    edges = (grad > 0.35).astype(np.float32)
    lap = np.abs(ndimage.laplace(ndimage.gaussian_filter(gray, 1.0)))
    dark = (rgb.max(axis=2) < 0.25).astype(np.float32)

    def frac(group: set[str]) -> np.ndarray:
        ids = [i for i, n in enumerate(names) if n in group]
        return _tile_mean(np.isin(cls, ids).astype(np.float32), s.tile_px)

    t = s.tile_px
    mean_gray = _tile_mean(gray, t)
    feats = {
        "roughness": _tile_mean(lap, t),
        "edge_density": _tile_mean(edges, t),
        "ndvi_mean": _tile_mean(exg, t),
        "shadow_fraction": _tile_mean(dark, t),
        "brightness_std": np.sqrt(np.maximum(_tile_mean(gray ** 2, t) - mean_gray ** 2, 0)),
        "object_density": frac(OBSTACLES),
        "confidence_score": 1 - frac(UNCERTAIN),
    }
    safe_frac, obst_frac = frac(SAFE_SURFACES), feats["object_density"]
    label = ((safe_frac >= s.safe_surface_min) & (obst_frac <= s.max_obstacle_frac)).astype(int)

    # Dominant class per tile -> "terrain" column
    th, tw = mean_gray.shape
    counts = np.stack([_tile_mean((cls == i).astype(np.float32), t) for i in range(len(names))], -1)
    terrain = np.asarray(names, dtype=object)[counts.argmax(-1)]

    yy, xx = np.mgrid[0:th, 0:tw]
    df = pd.DataFrame({"site_id": img_path.stem, "x": xx.ravel(), "y": yy.ravel(), "terrain": terrain.ravel()})
    for k, v in feats.items():
        df[k] = v.ravel()
    df["safe_surface_frac"] = safe_frac.ravel()
    df["label"] = label.ravel()
    return df


# --- harmonisation --------------------------------------------------------------------------
def harmonize(tiles: pd.DataFrame, reference: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Quantile-map each column onto the reference distribution (keeps ranks, changes scale)."""
    out = tiles.copy()
    for c in cols:
        out[f"raw_{c}"] = out[c]
        # ties (e.g. many zero-shadow tiles) take the lowest rank, so "none" stays "none"
        pct = out[c].rank(pct=True, method="min").clip(0, 1)
        out[c] = np.quantile(reference[c].values, pct.values)
    return out


# --- main entry point -------------------------------------------------------------------------
def build_dataset(root: Path = RAW_DIR, settings: ImportSettings | None = None,
                  reference: pd.DataFrame | None = None,
                  progress: Callable[[int, int, str], None] | None = None) -> ImportResult:
    s = settings or ImportSettings()
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} does not exist. Download the dataset from {DATASET_URL} and unzip it there.")
    pairs = find_pairs(root)
    if not pairs:
        raise FileNotFoundError(f"No image/mask pairs found under {root}. Masks must be PNGs with the same file "
                                "name as the photo, inside a folder whose name contains 'label', 'mask', 'gt' or 'semantic'.")
    if s.max_images:
        pairs = pairs[: s.max_images]

    class_dict = find_class_dict(root)
    warnings = [] if class_dict else ["No class_dict CSV found; using the built-in TU Graz class order for index masks."]
    frames, sites = [], {}
    for i, (img, mask) in enumerate(pairs):
        if progress:
            progress(i, len(pairs), img.name)
        try:
            frames.append(image_tiles(img, mask, class_dict, s))
            sites[img.stem] = str(img)
        except Exception as e:
            warnings.append(f"{img.name}: skipped ({e})")
    if not frames:
        raise RuntimeError("No image could be processed:\n" + "\n".join(warnings))
    tiles = pd.concat(frames, ignore_index=True)

    tiles["slope_deg"] = s.neutral_slope
    warnings.append(f"slope_deg cannot be measured from a single RGB photo; set to neutral {s.neutral_slope} deg.")
    if s.harmonize and reference is not None:
        # Image-texture features have arbitrary scales -> quantile-map onto the capstone data.
        tiles = harmonize(tiles, reference, ["roughness", "edge_density", "ndvi_mean", "shadow_fraction", "brightness_std"])
        # These two are already meaningful fractions -> rescale linearly instead.
        tiles["raw_confidence_score"] = tiles["confidence_score"]
        lo, hi = reference["confidence_score"].min(), reference["confidence_score"].max()
        tiles["confidence_score"] = lo + (hi - lo) * tiles["confidence_score"]
    tiles.insert(1, "tile_id", np.arange(len(tiles)))
    ordered = ["site_id", "tile_id", "x", "y", "terrain"] + FEATURES + ["safe_surface_frac", "label"]
    tiles = tiles[ordered + [c for c in tiles.columns if c not in ordered]]
    return ImportResult(tiles, sites, warnings)


def save_result(res: ImportResult, csv_path: Path = REAL_DATASET, sites_path: Path = REAL_SITES) -> None:
    res.tiles.to_csv(csv_path, index=False)
    sites = load_sites(sites_path)
    sites.update(res.sites)
    sites_path.write_text(json.dumps(sites, indent=1))


def load_sites(sites_path: Path = REAL_SITES) -> dict[str, str]:
    if sites_path.exists():
        return json.loads(sites_path.read_text())
    return {}


def site_image(site_id: str, grid_w: int, grid_h: int) -> Image.Image | None:
    """The original photo of a real site, resized for use as a map background."""
    path = load_sites().get(str(site_id))
    if not path or not Path(path).exists():
        return None
    img = Image.open(path).convert("RGB")
    img.thumbnail((grid_w * 16, grid_h * 16))
    return img
