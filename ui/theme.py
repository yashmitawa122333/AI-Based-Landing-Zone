"""Visual constants shared by every page."""
from lzsafe.config import SAFE_COLOR, STRATEGIES, UNSAFE_COLOR

APP_NAME = "SkyLand"
APP_ICON = "🛬"

# Base layout applied to every Plotly figure.
CHART = dict(
    template="plotly_white",
    font=dict(family="system-ui, Segoe UI, sans-serif", size=13),
    margin=dict(l=10, r=10, t=40, b=10),
)

INK = "#191919"          # primary text / marker ink
MUTED = "#c2c2c2"        # reference lines (random classifier, y = x)
HIGHLIGHT = "#cce3fd"    # table highlight

LABEL_NAMES = {0: "Unsafe", 1: "Safe"}
LABEL_COLORS = {"Safe": SAFE_COLOR, "Unsafe": UNSAFE_COLOR}

# Letters drawn on strategy cells so the map never relies on colour alone.
STRAT_LETTER = {"PROCEED": "P", "CAUTION": "C", "EVALUATE": "E", "NO-LAND": "✕"}
STRAT_COLOR = {k: v["color"] for k, v in STRATEGIES.items()}

OUTCOME_COLORS = {
    "False SAFE": INK,
    "Correct safe": SAFE_COLOR,
    "Missed safe": "#84b9f3",
    "Correct unsafe": UNSAFE_COLOR,
}
