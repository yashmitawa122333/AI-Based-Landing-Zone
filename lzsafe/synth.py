"""Synthetic *spatially coherent* survey-site generator.

The capstone CSV has no coordinates, so tiles cannot be placed on a map
honestly (assigning random grid cells just averages everything to ~0.55).
This module simulates what a drone survey of a real site would produce:
a W x H grid of tiles with terrain types (grass field, crops, forest,
village, roads/helipad, rocky hill), each tile carrying the same 8 features
as the capstone dataset, generated from the terrain + elevation model.

Labels follow the same direction/strength of effects learned from the
capstone dataset (logistic model fitted on it) plus hard safety rules,
so a model trained on the capstone data transfers to these sites.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .config import FEATURES

TERRAINS = ["grass", "paved", "crops", "forest", "rocky", "urban", "water"]

# Per-terrain feature means (roughness, edge, ndvi, shadow, bstd, objects)
_TERRAIN_PROFILE = {
    #          rough  edge  ndvi  shadow bstd  objects
    "grass":  (0.17, 0.20, 0.50, 0.12, 0.13, 0.10),
    "paved":  (0.08, 0.22, 0.06, 0.10, 0.10, 0.14),
    "crops":  (0.30, 0.38, 0.66, 0.16, 0.15, 0.13),
    "forest": (0.50, 0.55, 0.76, 0.45, 0.19, 0.38),
    "rocky":  (0.60, 0.50, 0.12, 0.32, 0.18, 0.24),
    "urban":  (0.38, 0.72, 0.15, 0.40, 0.22, 0.58),
    "water":  (0.05, 0.08, 0.02, 0.08, 0.27, 0.05),
}

# Standardisation stats of the capstone dataset + logistic coefficients
# fitted on it (see notebook, Task 2). Used to generate realistic labels.
_REF_MEAN = dict(slope_deg=8.26, roughness=0.287, edge_density=0.335, ndvi_mean=0.397,
                 shadow_fraction=0.245, brightness_std=0.151, object_density=0.219)
_REF_STD = dict(slope_deg=4.73, roughness=0.158, edge_density=0.176, ndvi_mean=0.230,
                shadow_fraction=0.142, brightness_std=0.050, object_density=0.131)
_REF_COEF = dict(slope_deg=-0.82, roughness=-0.62, edge_density=-0.49, ndvi_mean=0.46,
                 shadow_fraction=-0.31, brightness_std=-0.03, object_density=-0.26)


def _smooth_noise(rng, h, w, sigma):
    f = gaussian_filter(rng.standard_normal((h, w)), sigma=sigma, mode="reflect")
    return (f - f.mean()) / (f.std() + 1e-9)


def generate_site(width: int = 60, height: int = 40, seed: int = 7,
                  forest_level: float = 0.5, urban_level: float = 0.5,
                  hilliness: float = 0.5, water: bool = True,
                  time_of_day: str = "noon", label_noise: float = 0.05,
                  site_id: str | None = None) -> pd.DataFrame:
    """Generate one survey site as a tile-level DataFrame.

    forest_level / urban_level / hilliness in [0, 1] control the terrain mix.
    time_of_day in {"morning", "noon", "evening"} scales shadows and confidence.
    """
    rng = np.random.default_rng(seed)
    h, w = height, width
    yy, xx = np.mgrid[0:h, 0:w]

    # --- Elevation & slope -------------------------------------------------
    elev = _smooth_noise(rng, h, w, sigma=max(h, w) / 8) * (6 + 30 * hilliness)
    n_hills = 1 + int(2 * hilliness)
    for _ in range(n_hills):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(4, 9)
        elev += (18 + 40 * hilliness) * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2)))
    tile_m = 10.0
    gy, gx = np.gradient(elev, tile_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope *= (3.5 + 7 * hilliness) / (np.median(slope) + 1e-9)  # calibrate typical slope

    # --- Terrain map ------------------------------------------------------
    terrain = np.full((h, w), "grass", dtype=object)
    moist = _smooth_noise(rng, h, w, sigma=5)
    crop_mask = (np.sin(xx / 5.0 + rng.uniform(0, 6)) * np.cos(yy / 4.0 + rng.uniform(0, 6)) > 0.1) & (moist > -0.6)
    terrain[crop_mask] = "crops"
    forest_cut = 1.3 - 1.4 * forest_level
    terrain[moist > forest_cut] = "forest"
    terrain[slope > np.percentile(slope, 88)] = "rocky"

    # Village blob
    urb = _smooth_noise(rng, h, w, sigma=3)
    ux, uy = rng.uniform(0.2 * w, 0.8 * w), rng.uniform(0.2 * h, 0.8 * h)
    if urban_level > 0:
        radius = (2 + 9 * urban_level) * max(h, w) / 60
        terrain[np.hypot(xx - ux, yy - uy) + 2.0 * urb < radius] = "urban"

    # Lake
    if water:
        lx, ly = rng.uniform(0, w), rng.uniform(0, h)
        lake = np.hypot((xx - lx) / 1.6, yy - ly) < rng.uniform(3, 5.5)
        terrain[lake & (terrain != "urban")] = "water"

    # Road (sinusoidal) + helipad / parking lot
    road_y = (h / 2 + (h / 4) * np.sin(xx / w * 2 * np.pi + rng.uniform(0, 6))).astype(int)
    road_y = np.clip(road_y[0], 0, h - 1)
    for x in range(w):  # continuous 1-tile road
        y0 = road_y[x - 1] if x else road_y[0]
        lo, hi = sorted((y0, road_y[x]))
        terrain[lo:hi + 1, x] = "paved"
    px, py = int(rng.uniform(4, w - 9)), int(rng.uniform(3, h - 7))
    terrain[py:py + 4, px:px + 5] = "paved"
    slope[py:py + 4, px:px + 5] *= 0.15  # built flat

    # --- Features ---------------------------------------------------------
    prof = np.array([[*_TERRAIN_PROFILE[t]] for t in terrain.ravel()]).reshape(h, w, 6)
    shadow_scale = {"morning": 1.45, "noon": 1.0, "evening": 1.6}.get(time_of_day, 1.0)

    def noisy(base, sd, sigma=1.0):
        return base + sd * _smooth_noise(rng, h, w, sigma) * 0.6 + sd * rng.standard_normal((h, w)) * 0.8

    slope_f = np.clip(slope + rng.normal(0, 1.2, (h, w)), 0, 45)
    rough = np.clip(noisy(prof[..., 0], 0.07) + slope_f / 120, 0.005, 1)
    edge = np.clip(noisy(prof[..., 1], 0.08), 0.001, 1)
    ndvi = np.clip(noisy(prof[..., 2], 0.08), -0.2, 0.9)
    shadow = np.clip(noisy(prof[..., 3], 0.07) * shadow_scale + slope_f / 150, 0.005, 1)
    bstd = np.clip(noisy(prof[..., 4], 0.035), 0.0, 0.5)
    objs = np.clip(noisy(prof[..., 5], 0.07), 0.003, 1)
    conf = np.clip(0.95 - 0.35 * shadow - 0.6 * np.maximum(bstd - 0.15, 0)
                   - (0.05 if time_of_day == "evening" else 0)
                   + rng.normal(0, 0.03, (h, w)), 0.5, 0.99)

    feats = dict(slope_deg=slope_f, roughness=rough, edge_density=edge, ndvi_mean=ndvi,
                 shadow_fraction=shadow, brightness_std=bstd, object_density=objs,
                 confidence_score=conf)

    # --- Labels -----------------------------------------------------------
    z = 0.6 + sum(_REF_COEF[k] * (feats[k] - _REF_MEAN[k]) / _REF_STD[k] for k in _REF_COEF) * 1.8
    p_safe = 1 / (1 + np.exp(-z))
    label = (rng.uniform(size=(h, w)) < p_safe).astype(int)
    hard_unsafe = (slope_f > 15) | (objs > 0.5) | (terrain == "water") | ((terrain == "urban") & (objs > 0.35))
    label[hard_unsafe] = 0
    flip = rng.uniform(size=(h, w)) < label_noise
    label[flip] = 1 - label[flip]

    df = pd.DataFrame({"x": xx.ravel(), "y": yy.ravel(), "terrain": terrain.ravel(),
                       "elevation_m": np.round(elev.ravel(), 2)})
    for k in FEATURES:
        df[k] = np.round(feats[k].ravel(), 6)
    df["label"] = label.ravel()
    df.insert(0, "site_id", site_id or f"site_{seed}")
    df.insert(1, "tile_id", np.arange(len(df)))
    return df


if __name__ == "__main__":  # quick CLI: python -m lzsafe.synth
    from .config import SPATIAL_DATASET
    d = generate_site()
    d.to_csv(SPATIAL_DATASET, index=False)
    print(d.terrain.value_counts(), d.label.mean(), d.slope_deg.describe(), sep="\n")
