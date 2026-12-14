"""Shared constants: feature schema, physical meaning, and default decision parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
VERSIONS_DIR = DATA_DIR / "versions"
MODELS_DIR = ROOT / "models"

ORIGINAL_DATASET = DATA_DIR / "landing_zones.csv"
SPATIAL_DATASET = DATA_DIR / "landing_zones_spatial.csv"

FEATURES = [
    "slope_deg",
    "roughness",
    "edge_density",
    "ndvi_mean",
    "shadow_fraction",
    "brightness_std",
    "object_density",
    "confidence_score",
]
LABEL = "label"
SPATIAL_COLS = ["x", "y"]

# Physical ranges used for validation / clipping and UI sliders.
FEATURE_RANGES = {
    "slope_deg": (0.0, 45.0),
    "roughness": (0.0, 1.0),
    "edge_density": (0.0, 1.0),
    "ndvi_mean": (-1.0, 1.0),
    "shadow_fraction": (0.0, 1.0),
    "brightness_std": (0.0, 0.5),
    "object_density": (0.0, 1.0),
    "confidence_score": (0.0, 1.0),
}

FEATURE_INFO = {
    "slope_deg": {
        "name": "Terrain slope (deg)",
        "source": "DEM / stereo elevation gradient",
        "meaning": "Inclination of the ground surface in the tile.",
        "safety": "Multirotors tip over or slide on slopes; most landing gear tolerates < 10-15 deg. Higher = more dangerous.",
        "direction": "lower is safer",
    },
    "roughness": {
        "name": "Surface roughness",
        "source": "Local elevation variance / texture energy",
        "meaning": "Small-scale irregularity: rocks, ruts, debris, uneven ground.",
        "safety": "Rough surfaces cause one leg to touch first and destabilise touchdown. Higher = more dangerous.",
        "direction": "lower is safer",
    },
    "edge_density": {
        "name": "Edge density",
        "source": "Fraction of edge pixels (Canny/Sobel) in the tile",
        "meaning": "How cluttered the tile looks: boundaries of objects, curbs, branches, walls.",
        "safety": "Many edges imply man-made structures or clutter. Higher = more dangerous.",
        "direction": "lower is safer",
    },
    "ndvi_mean": {
        "name": "Mean NDVI",
        "source": "(NIR - Red) / (NIR + Red) from multispectral camera",
        "meaning": "Vegetation index: ~0 bare soil/concrete, 0.2-0.5 grass, >0.6 dense vegetation.",
        "safety": "In this dataset moderate vegetation (grass) correlates with safer, softer ground. Very dense canopy can hide obstacles.",
        "direction": "moderately higher is safer",
    },
    "shadow_fraction": {
        "name": "Shadow fraction",
        "source": "Share of tile pixels classified as shadow",
        "meaning": "Proportion of the tile in shadow (from trees, buildings, terrain).",
        "safety": "Shadows hide holes and obstacles and indicate tall nearby objects. Higher = more dangerous.",
        "direction": "lower is safer",
    },
    "brightness_std": {
        "name": "Brightness std-dev",
        "source": "Std of pixel intensity in the tile",
        "meaning": "Visual heterogeneity: mixed materials, glare, water reflections.",
        "safety": "Weak signal in this dataset; useful mainly as a perception-quality cue.",
        "direction": "lower is safer (weak)",
    },
    "object_density": {
        "name": "Object density",
        "source": "Detected objects (people, vehicles, poles...) per unit area",
        "meaning": "How many discrete obstacles the detector found in the tile.",
        "safety": "Direct collision risk; people/vehicles also make landing legally restricted.",
        "direction": "lower is safer",
    },
    "confidence_score": {
        "name": "Perception confidence",
        "source": "Upstream segmentation/detection model confidence",
        "meaning": "How much the perception stack trusts its own features for this tile.",
        "safety": "Not a hazard by itself, it tells us how much to trust the other features. Used to gate autonomous decisions.",
        "direction": "higher = more trustworthy",
    },
}

STRATEGIES = {
    "PROCEED": {"rank": 4, "color": "#1757ac", "action": "Land autonomously at normal descent rate."},
    "CAUTION": {"rank": 3, "color": "#6aabf1", "action": "Land with slow descent, continuous re-scan, abort if hazard appears."},
    "EVALUATE": {"rank": 2, "color": "#f2a600", "action": "Hover at safe altitude, re-scan with lower altitude / other sensors before deciding."},
    "NO-LAND": {"rank": 1, "color": "#dc3c3d", "action": "Restricted. Never land here; route to an alternative zone."},
}

DEFAULT_DECISION = {
    "safe_threshold": 0.70,     # probability needed to call a cell landable
    "restrict_threshold": 0.40, # below this a cell is restricted
    "min_confidence": 0.75,     # perception confidence needed for fully autonomous landing
    "buffer_restricted": True,  # cells touching restricted cells are downgraded
}

# Chart colours (CVD-validated): safe = blue, unsafe = red; diverging scale with grey midpoint.
SAFE_COLOR = "#257de0"
UNSAFE_COLOR = "#ec4647"
DIVERGING = [[0.0, "#b3261e"], [0.25, "#dc3c3d"], [0.5, "#efefef"], [0.75, "#338ced"], [1.0, "#0f4a96"]]
SEQUENTIAL = [[0.0, "#cce3fd"], [0.5, "#338ced"], [1.0, "#0e3d7e"]]
TERRAIN_COLORS = {"grass": "#8cc084", "crops": "#d9c26a", "paved": "#9e9e9e", "forest": "#2e6b34",
                  "rocky": "#8d6e63", "urban": "#b0413e", "water": "#4f8fd6"}
