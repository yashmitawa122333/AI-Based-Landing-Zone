"""Real-time autonomous landing simulation.

A kinematic drone flies over a site (simulated or real), sees only what its
downward camera covers, and builds a *belief map* of tile safety from noisy
observations. The landing logic from `lzsafe.spatial` re-plans every step:

    SEARCH -> APPROACH -> DESCEND -> CONFIRM (hover + rescan) -> FINAL -> LANDED
                 ^            |  abort if the target cell degrades
                 +-- CLIMB <--+  (e.g. a person walks into the landing zone)

Sensor model
    footprint radius = altitude * tan(FOV/2) / tile size
    feature noise    = noise_at_100m * (altitude / 100) * feature std
    observation weight decays with altitude, so low passes dominate the belief;
    older evidence is down-weighted when a tile is re-observed, so the belief
    reacts to changes (moving people/vehicles).

Everything is deterministic for a given seed, so runs can be replayed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import spatial as S
from .config import DEFAULT_DECISION, FEATURES


@dataclass
class SimConfig:
    tile_m: float = 10.0            # ground size of one tile (m)
    cruise_alt: float = 60.0        # search / transit altitude (m)
    confirm_alt: float = 15.0       # hover here and rescan before the final descent
    speed: float = 10.0             # horizontal speed (m/s)
    descent_rate: float = 3.0       # m/s (halved for CAUTION cells and below confirm altitude)
    climb_rate: float = 4.0         # m/s
    dt: float = 1.0                 # simulation step (s)
    fov_deg: float = 70.0           # camera field of view
    noise_at_100m: float = 0.6      # feature noise (in feature std units) at 100 m altitude
    endurance_s: float = 600.0      # flight time on a full battery
    reserve: float = 0.20           # battery share that triggers emergency behaviour
    cell: int = 3                   # landing cell size (tiles)
    safe_threshold: float = 0.70
    restrict_threshold: float = 0.40
    min_confidence: float = 0.75
    min_observed: float = 0.6       # share of a cell's tiles that must be observed to plan on it
    start: tuple[float, float] = (2.0, 2.0)   # start / home position (tiles)
    intruder: bool = True           # a person walks into the chosen landing cell during descent
    intruder_delay_s: float = 4.0   # seconds after descent starts
    max_steps: int = 900
    seed: int = 0


@dataclass
class Frame:
    t: float
    x: float
    y: float
    alt: float
    phase: str
    battery: float
    footprint: float
    target: tuple[int, int] | None
    fallbacks: list[tuple[int, int]]
    intruder: tuple[float, float] | None
    belief: np.ndarray            # P(safe) per tile, NaN = never observed
    events: list[str] = field(default_factory=list)


class FlightSim:
    def __init__(self, model, tiles: pd.DataFrame, cfg: SimConfig | None = None):
        self.m, self.cfg = model, cfg or SimConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.W, self.H = int(tiles.x.max()) + 1, int(tiles.y.max()) + 1
        self.truth = tiles.sort_values(["y", "x"]).reset_index(drop=True)
        self.base = {f: self.truth.pivot(index="y", columns="x", values=f).values.astype(float) for f in FEATURES}
        self.label = (self.truth.pivot(index="y", columns="x", values="label").values
                      if "label" in self.truth else None)
        self.feat_std = {f: float(np.nanstd(self.base[f])) + 1e-6 for f in FEATURES}

        self.logit_sum = np.zeros((self.H, self.W))
        self.w_sum = np.zeros((self.H, self.W))
        self.conf_obs = np.full((self.H, self.W), np.nan)
        self.obj_obs = np.full((self.H, self.W), np.nan)   # observed object density (detector output)

        self.t, self.battery = 0.0, 1.0
        self.x, self.y = self.cfg.start
        self.alt = self.cfg.cruise_alt
        self.phase = "SEARCH"
        self.target: tuple[int, int] | None = None
        self.fallbacks: list[tuple[int, int]] = []
        self.blacklist: set[tuple[int, int]] = set()
        self.descent_start: float | None = None
        self.intruder_pos: tuple[float, float] | None = None
        self.intruder_goal: tuple[float, float] | None = None
        self.intruder_spawned = False
        self.confirm_left = 0
        self.outcome: str | None = None
        self.log: list[str] = []
        self.frames: list[Frame] = []
        self.distance_m = 0.0
        self.aborts = 0

    # --- world -------------------------------------------------------------------
    def _world(self) -> dict[str, np.ndarray]:
        """True features right now (static terrain + moving intruder)."""
        w = {f: a.copy() for f, a in self.base.items()}
        if self.intruder_pos is not None:
            yy, xx = np.mgrid[0:self.H, 0:self.W]
            near = np.hypot(xx - self.intruder_pos[0], yy - self.intruder_pos[1]) <= 1.2
            w["object_density"][near] = np.maximum(w["object_density"][near], 0.75)
            w["edge_density"][near] = np.minimum(w["edge_density"][near] + 0.3, 1)
        return w

    def footprint_radius(self) -> float:
        return max(0.8, self.alt * math.tan(math.radians(self.cfg.fov_deg / 2)) / self.cfg.tile_m)

    # --- sensing -----------------------------------------------------------------
    def observe(self) -> None:
        r = self.footprint_radius()
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        seen = np.hypot(xx - self.x, yy - self.y) <= r
        if not seen.any():
            return
        world = self._world()
        k = self.cfg.noise_at_100m * max(self.alt, 2.0) / 100.0
        obs = {}
        for f in FEATURES:
            v = world[f][seen]
            obs[f] = np.clip(v + self.rng.normal(0, k * self.feat_std[f], v.shape), 0, None)
        # perception confidence drops with altitude
        obs["confidence_score"] = np.clip(world["confidence_score"][seen] - 0.15 * min(self.alt / 100, 1), 0, 1)
        p = np.clip(self.m.predict_proba(pd.DataFrame(obs)), 1e-4, 1 - 1e-4)
        w = 1.0 / (1.0 + (self.alt / 25.0) ** 2)
        self.logit_sum[seen] = 0.5 * self.logit_sum[seen] + w * np.log(p / (1 - p))   # forget old evidence
        self.w_sum[seen] = 0.5 * self.w_sum[seen] + w
        self.conf_obs[seen] = obs["confidence_score"]
        self.obj_obs[seen] = obs["object_density"]

    def belief(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            p = 1 / (1 + np.exp(-self.logit_sum / self.w_sum))
        p[self.w_sum == 0] = np.nan
        return p

    # --- planning ----------------------------------------------------------------
    def _cells(self) -> pd.DataFrame:
        b = self.belief()
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        obs = ~np.isnan(b)
        if not obs.any():
            return pd.DataFrame()
        d = pd.DataFrame({"x": xx[obs], "y": yy[obs], "p_safe": b[obs], "confidence_score": self.conf_obs[obs],
                          "slope_deg": self.base["slope_deg"][obs], "object_density": self.obj_obs[obs]})
        d["certainty"] = np.abs(2 * d.p_safe - 1)
        d["decision_conf"] = d.confidence_score * (0.5 + 0.5 * d.certainty)
        cells = S.aggregate(d, self.cfg.cell)
        full = self.cfg.cell ** 2
        cells = cells[cells.n >= self.cfg.min_observed * full]
        if cells.empty:
            return cells
        return S.assign_strategies(cells, self.cfg.safe_threshold, self.cfg.restrict_threshold,
                                   self.cfg.min_confidence, True)

    def _cell_row(self, cells, c):
        if cells.empty:
            return None
        r = cells[(cells.gx == c[0]) & (cells.gy == c[1])]
        return None if r.empty else r.iloc[0]

    def _plan(self, cells) -> pd.DataFrame:
        if cells.empty:
            return cells
        cand = cells[~cells.apply(lambda r: (int(r.gx), int(r.gy)) in self.blacklist, axis=1)]
        cand = cand[cand.strategy.isin(["PROCEED", "CAUTION"])]
        if cand.empty:
            return cand
        return S.plan_landing(cand, (self.x, self.y), self.cfg.cell, min_separation=2.0)

    def _cell_obstacles(self, c) -> float:
        """Highest object density the camera currently sees inside cell c."""
        k = self.cfg.cell
        block = self.obj_obs[c[1] * k:(c[1] + 1) * k, c[0] * k:(c[0] + 1) * k]
        return float(np.nanmax(block)) if np.isfinite(block).any() else 0.0

    def _cell_center(self, c):
        return ((c[0] + 0.5) * self.cfg.cell - 0.5, (c[1] + 0.5) * self.cfg.cell - 0.5)

    def _frontier(self) -> tuple[float, float] | None:
        """Nearest cell-centre that has not been observed yet (exploration target)."""
        b = self.belief()
        best, bd = None, 1e9
        for gy in range(0, self.H, self.cfg.cell):
            for gx in range(0, self.W, self.cfg.cell):
                if np.isnan(b[gy:gy + self.cfg.cell, gx:gx + self.cfg.cell]).mean() > 0.5:
                    cx, cy = gx + self.cfg.cell / 2, gy + self.cfg.cell / 2
                    d = math.hypot(cx - self.x, cy - self.y)
                    if d < bd:
                        best, bd = (cx, cy), d
        return best

    # --- motion -------------------------------------------------------------------
    def _move_towards(self, tx, ty) -> bool:
        step = self.cfg.speed * self.cfg.dt / self.cfg.tile_m
        dx, dy = tx - self.x, ty - self.y
        d = math.hypot(dx, dy)
        if d <= step:
            self.x, self.y = tx, ty
            self.distance_m += d * self.cfg.tile_m
            return True
        self.x += dx / d * step
        self.y += dy / d * step
        self.distance_m += step * self.cfg.tile_m
        return False

    def _event(self, msg: str) -> None:
        self.log.append(f"t={self.t:5.0f}s  {msg}")
        self._new_events.append(msg)

    def _abort(self, why: str) -> None:
        self.aborts += 1
        self._event(f"ABORT at {self.alt:.0f} m: {why}. Climbing, switching to fallback.")
        if self.target:
            # Avoid the whole neighbourhood: a moving hazard can drift into adjacent cells.
            gx, gy = self.target
            self.blacklist |= {(gx + i, gy + j) for i in (-1, 0, 1) for j in (-1, 0, 1)}
        self.target, self.phase, self.descent_start = None, "CLIMB", None

    # --- one simulation step ---------------------------------------------------------
    def step(self) -> Frame:
        cfg = self.cfg
        self._new_events: list[str] = []
        self.observe()
        cells = self._cells()

        # Moving intruder: spawns at the edge of the target cell some seconds into the descent.
        if (cfg.intruder and not self.intruder_spawned and self.descent_start is not None and self.target
                and self.t - self.descent_start >= cfg.intruder_delay_s):
            cx, cy = self._cell_center(self.target)
            self.intruder_pos, self.intruder_goal = (cx + 4, cy + 3), (cx, cy)
            self.intruder_spawned = True
            self._event("A person starts walking towards the landing zone.")
        if self.intruder_pos is not None:
            tx, ty = self.intruder_goal          # walks to where the drone first wanted to land, then stays
            ix, iy = self.intruder_pos
            d = math.hypot(tx - ix, ty - iy)
            v = 1.5 * cfg.dt / cfg.tile_m * 3  # walking ~1.5 m/s, sped up 3x for the demo
            if d > v:
                self.intruder_pos = (ix + (tx - ix) / d * v, iy + (ty - iy) / d * v)

        if self.battery <= cfg.reserve and self.phase in ("SEARCH", "APPROACH", "CLIMB"):
            plan = self._plan(cells)
            if not plan.empty:
                self.target = (int(plan.gx[0]), int(plan.gy[0]))
                self._event(f"Battery reserve reached: emergency landing at cell {self.target}.")
                self.phase = "APPROACH"
            else:
                self._event("Battery reserve reached and no landable cell known: Return-To-Home.")
                self.phase = "RTH"

        ph = self.phase
        if ph == "SEARCH":
            plan = self._plan(cells)
            if not plan.empty:
                self.target = (int(plan.gx[0]), int(plan.gy[0]))
                self.fallbacks = [(int(a), int(b)) for a, b in zip(plan.gx[1:], plan.gy[1:])]
                r = plan.iloc[0]
                self._event(f"Target cell {self.target}: {r.strategy}, safety {r.safety:.2f}. "
                            f"Fallbacks {self.fallbacks or 'none yet'}.")
                self.phase = "APPROACH"
            else:
                f = self._frontier()
                if f is None:
                    self._event("Whole site scanned, no landable cell: Return-To-Home.")
                    self.phase = "RTH"
                else:
                    self._move_towards(*f)
        elif ph == "APPROACH":
            row = self._cell_row(cells, self.target)
            if row is None or row.strategy not in ("PROCEED", "CAUTION"):
                self._event(f"Target {self.target} no longer landable, re-planning.")
                self.blacklist.add(self.target)
                self.target, self.phase = None, "SEARCH"
            elif self._move_towards(*self._cell_center(self.target)):
                self._event(f"Over target {self.target}, starting descent ({row.strategy}).")
                self.phase, self.descent_start = "DESCEND", self.t
        elif ph in ("DESCEND", "CONFIRM", "FINAL"):
            row = self._cell_row(cells, self.target)
            obstacles = self._cell_obstacles(self.target)
            if obstacles > 0.5:
                self._abort(f"obstacle detected in landing zone (object density {obstacles:.2f})")
            elif row is None or row.safety < cfg.safe_threshold:
                self._abort(f"safety dropped to {row.safety:.2f}" if row is not None else "target lost")
            elif ph == "DESCEND":
                rate = cfg.descent_rate * (0.5 if row.strategy == "CAUTION" else 1.0)
                self.alt = max(cfg.confirm_alt, self.alt - rate * cfg.dt)
                if self.alt <= cfg.confirm_alt:
                    self.phase, self.confirm_left = "CONFIRM", 3
                    self._event(f"Hovering at {cfg.confirm_alt:.0f} m for a high-resolution rescan.")
            elif ph == "CONFIRM":
                self.confirm_left -= 1
                if self.confirm_left <= 0:
                    self._event(f"Rescan confirmed: safety {row.safety:.2f}. Final descent.")
                    self.phase = "FINAL"
            else:  # FINAL
                self.alt = max(0.0, self.alt - cfg.descent_rate * 0.5 * cfg.dt)
                if self.alt <= 0:
                    self._touchdown()
        elif ph == "CLIMB":
            self.alt = min(cfg.cruise_alt, self.alt + cfg.climb_rate * cfg.dt)
            if self.alt >= cfg.cruise_alt * 0.6:
                self.phase = "SEARCH"
        elif ph == "RTH":
            if self.alt < cfg.cruise_alt:
                self.alt = min(cfg.cruise_alt, self.alt + cfg.climb_rate * cfg.dt)
            elif self._move_towards(*cfg.start):
                self.phase, self.outcome = "HOME", "Returned to home without landing on site"
                self._event(self.outcome)

        self.t += cfg.dt
        self.battery = max(0.0, 1.0 - self.t / cfg.endurance_s)
        if self.battery <= 0 and self.outcome is None:
            self.outcome, self.phase = "Battery depleted: crash", "CRASHED"
            self._event(self.outcome)

        fr = Frame(self.t, self.x, self.y, self.alt, self.phase, self.battery, self.footprint_radius(),
                   self.target, list(self.fallbacks), self.intruder_pos, self.belief(), self._new_events)
        self.frames.append(fr)
        return fr

    def _touchdown(self) -> None:
        tx, ty = int(round(self.x)), int(round(self.y))
        person = self.intruder_pos is not None and math.hypot(self.intruder_pos[0] - self.x,
                                                              self.intruder_pos[1] - self.y) <= 1.2
        truth = None if self.label is None else int(self.label[min(ty, self.H - 1), min(tx, self.W - 1)])
        if person:
            self.outcome = "UNSAFE touchdown: landed next to a person"
        elif truth == 0:
            self.outcome = "UNSAFE touchdown: ground truth says this tile is unsafe"
        else:
            self.outcome = "Safe landing" + ("" if truth is None else " (confirmed by ground truth)")
        self.phase = "LANDED"
        self._event(f"Touchdown at tile ({tx},{ty}). {self.outcome}.")

    @property
    def done(self) -> bool:
        return self.outcome is not None or len(self.frames) >= self.cfg.max_steps

    def run(self) -> list[Frame]:
        while not self.done:
            self.step()
        return self.frames

    def summary(self) -> dict:
        return {"outcome": self.outcome or "Time limit reached", "flight time (s)": self.t,
                "distance (m)": round(self.distance_m), "battery used": f"{1 - self.battery:.0%}",
                "aborts": self.aborts, "tiles observed": int((self.w_sum > 0).sum()),
                "site coverage": f"{(self.w_sum > 0).mean():.0%}"}


def default_config(model, **overrides) -> SimConfig:
    """Config whose safety threshold follows the trained model's tuned threshold."""
    base = dict(safe_threshold=max(model.threshold, 0.5),
                restrict_threshold=DEFAULT_DECISION["restrict_threshold"],
                min_confidence=DEFAULT_DECISION["min_confidence"])
    base.update(overrides)
    return SimConfig(**base)
