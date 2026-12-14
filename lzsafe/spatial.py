"""Spatial aggregation, landing-strategy assignment and landing-site planning."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from .config import DEFAULT_DECISION, FEATURES, STRATEGIES


def score_tiles(tm, tiles: pd.DataFrame) -> pd.DataFrame:
    """Attach model safety probability and a combined decision confidence."""
    out = tiles.copy()
    out["p_safe"] = tm.predict_proba(out)
    # Certainty of the classifier (0 at p=0.5, 1 at p in {0,1}) combined with
    # the upstream perception confidence -> how much we trust this decision.
    out["certainty"] = np.abs(2 * out["p_safe"] - 1)
    out["decision_conf"] = out["confidence_score"] * (0.5 + 0.5 * out["certainty"])
    return out


def aggregate(scored: pd.DataFrame, cell: int = 3) -> pd.DataFrame:
    """Group tiles into (cell x cell) grid cells.

    A landing cell is only as good as its worst part, so besides the mean we
    keep the 10th-percentile tile probability and use a blended risk-aware
    score: 0.6 * mean + 0.4 * p10.
    """
    d = scored.copy()
    d["gx"] = d["x"] // cell
    d["gy"] = d["y"] // cell
    agg = d.groupby(["gx", "gy"]).agg(
        p_mean=("p_safe", "mean"),
        p_p10=("p_safe", lambda s: np.percentile(s, 10)),
        p_min=("p_safe", "min"),
        conf=("confidence_score", "mean"),
        decision_conf=("decision_conf", "mean"),
        slope=("slope_deg", "mean"),
        objects=("object_density", "mean"),
        n=("p_safe", "size"),
        **({"terrain": ("terrain", lambda s: s.mode().iat[0])} if "terrain" in d else {}),
        **({"true_safe": ("label", "mean")} if "label" in d else {}),
    ).reset_index()
    agg["safety"] = 0.6 * agg["p_mean"] + 0.4 * agg["p_p10"]
    return agg


def assign_strategies(cells: pd.DataFrame, safe_threshold=None, restrict_threshold=None,
                      min_confidence=None, buffer_restricted=None) -> pd.DataFrame:
    p = DEFAULT_DECISION
    st = p["safe_threshold"] if safe_threshold is None else safe_threshold
    rt = p["restrict_threshold"] if restrict_threshold is None else restrict_threshold
    mc = p["min_confidence"] if min_confidence is None else min_confidence
    buf = p["buffer_restricted"] if buffer_restricted is None else buffer_restricted

    c = cells.copy()
    restricted = c["safety"] < rt
    # Safety buffer: cells that touch a restricted cell (8-neighbourhood)
    W, H = int(c.gx.max()) + 1, int(c.gy.max()) + 1
    grid = np.zeros((H, W), bool)
    grid[c.gy[restricted], c.gx[restricted]] = True
    near = binary_dilation(grid, structure=np.ones((3, 3))) & ~grid
    c["near_restricted"] = near[c.gy, c.gx] if buf else False

    strat = np.where(restricted, "NO-LAND",
             np.where(c["safety"] < st, "EVALUATE",
             np.where((c["conf"] >= mc) & ~c["near_restricted"], "PROCEED", "CAUTION")))
    c["strategy"] = strat
    c["strategy_rank"] = c["strategy"].map(lambda s: STRATEGIES[s]["rank"])
    c["action"] = c["strategy"].map(lambda s: STRATEGIES[s]["action"])
    c["reason"] = [_reason(r, st, rt, mc) for r in c.itertuples()]
    return c


def _reason(r, st, rt, mc) -> str:
    if r.strategy == "NO-LAND":
        why = []
        if r.slope > 12: why.append(f"steep ({r.slope:.0f} deg)")
        if r.objects > 0.35: why.append("many obstacles")
        return f"safety {r.safety:.2f} < {rt}" + (f"; {', '.join(why)}" if why else "")
    if r.strategy == "EVALUATE":
        return f"uncertain: safety {r.safety:.2f} between {rt} and {st}"
    if r.strategy == "CAUTION":
        bits = []
        if r.conf < mc: bits.append(f"low perception confidence {r.conf:.2f}")
        if r.near_restricted: bits.append("adjacent to restricted zone")
        return "; ".join(bits)
    return f"safety {r.safety:.2f}, confidence {r.conf:.2f}"


def plan_landing(cells: pd.DataFrame, drone_xy=(0, 0), cell=3, max_range=None,
                 n_options: int = 3, distance_weight: float = 0.15,
                 min_separation: float = 2.5) -> pd.DataFrame:
    """Rank candidate landing cells: primary + spatially separated fallbacks.

    Score = strategy rank + safety + 0.5 * decision confidence - distance penalty.
    Only PROCEED / CAUTION cells are preferred; EVALUATE cells can appear as
    last resort (they require a re-scan); NO-LAND never.
    Fallbacks must be at least `min_separation` cells away from every chosen
    option, so one local hazard (a person walking in, a gust) cannot
    invalidate all options at once.
    """
    c = cells.copy()
    cx = (c.gx + 0.5) * cell
    cy = (c.gy + 0.5) * cell
    c["distance"] = np.hypot(cx - drone_xy[0], cy - drone_xy[1])
    if max_range is not None:
        c = c[c["distance"] <= max_range]
    c = c[c["strategy"] != "NO-LAND"]
    if c.empty:
        return c.assign(role=[])
    dmax = max(c["distance"].max(), 1)
    c["plan_score"] = (c["strategy_rank"] + c["safety"] + 0.5 * c["decision_conf"]
                       - distance_weight * 4 * c["distance"] / dmax)
    c = c.sort_values("plan_score", ascending=False)
    chosen = []
    for idx, r in c.iterrows():
        if all(np.hypot(r.gx - c.at[j, "gx"], r.gy - c.at[j, "gy"]) >= min_separation for j in chosen):
            chosen.append(idx)
        if len(chosen) == n_options:
            break
    out = c.loc[chosen].reset_index(drop=True)
    out.insert(0, "role", ["PRIMARY"] + [f"FALLBACK {i}" for i in range(1, len(out))])
    return out


def fallback_policy(plan: pd.DataFrame) -> list[str]:
    """Human-readable decision tree for the mission."""
    steps = []
    if plan.empty:
        return ["No landable cell in range -> Return-To-Home / hold position and request operator."]
    for r in plan.itertuples():
        steps.append(f"{r.role}: cell ({r.gx},{r.gy}) - {r.strategy} - safety {r.safety:.2f}, "
                     f"conf {r.conf:.2f}, {r.distance:.0f} tiles away. {r.action}")
    steps.append("If all options fail re-scan at low altitude -> hover, re-plan with fresh data; "
                 "if battery < reserve -> Return-To-Home or controlled landing on best EVALUATE cell.")
    return steps


SCENARIOS = {
    "Nominal (noon, clear)": {},
    "Dusk / long shadows": {"shadow_fraction": ("mul", 1.6), "confidence_score": ("add", -0.08)},
    "Light rain / haze": {"brightness_std": ("mul", 1.3), "confidence_score": ("add", -0.12)},
    "Crowd event (more objects)": {"object_density": ("mul", 1.8)},
    "Sensor degradation": {"confidence_score": ("add", -0.2), "edge_density": ("mul", 1.2)},
}


def apply_scenario(tiles: pd.DataFrame, scenario: str, intensity: float = 1.0) -> pd.DataFrame:
    """Perturb features to simulate changing conditions (what-if analysis)."""
    t = tiles.copy()
    for f, (op, v) in SCENARIOS.get(scenario, {}).items():
        if op == "mul":
            t[f] = t[f] * (1 + (v - 1) * intensity)
        else:
            t[f] = t[f] + v * intensity
    for f in FEATURES:
        t[f] = t[f].clip(lower=0)
    t["confidence_score"] = t["confidence_score"].clip(0, 1)
    t["shadow_fraction"] = t["shadow_fraction"].clip(0, 1)
    return t
