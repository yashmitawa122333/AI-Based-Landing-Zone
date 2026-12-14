"""Plotly figure builders. Pages only lay figures out; all styling lives here."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from lzsafe.config import (DEFAULT_DECISION, DIVERGING, FEATURE_INFO, SAFE_COLOR, SEQUENTIAL,
                           TERRAIN_COLORS, UNSAFE_COLOR)

from .theme import CHART, INK, LABEL_COLORS, MUTED, OUTCOME_COLORS, STRAT_COLOR, STRAT_LETTER


# --- helpers -------------------------------------------------------------------
def diverging_scale(mid: float):
    """Red-grey-blue scale whose grey midpoint sits at the decision threshold."""
    mid = float(np.clip(mid, 0.05, 0.95))
    return [[0, DIVERGING[0][1]], [mid / 2, DIVERGING[1][1]], [mid, DIVERGING[2][1]],
            [mid + (1 - mid) / 2, DIVERGING[3][1]], [1, DIVERGING[4][1]]]


def _map_axes(fig, x_title="x (west → east)", y_title="y (north → south)"):
    fig.update_yaxes(autorange="reversed", scaleanchor="x", title=y_title, showgrid=False, zeroline=False)
    fig.update_xaxes(title=x_title, showgrid=False, zeroline=False)
    return fig


def _tile_scatter(df, color, color_map, title, hover_data=None, height=480):
    """Square-marker scatter used to draw categorical tile maps (terrain, outcomes)."""
    fig = px.scatter(df, x="x", y="y", color=color, color_discrete_map=color_map, hover_data=hover_data)
    fig.update_traces(marker=dict(size=9, symbol="square"))
    fig.update_layout(**CHART, height=height, title=title)
    return _map_axes(fig)


# --- maps ----------------------------------------------------------------------
def heatmap(piv: pd.DataFrame, title, colorscale, zmin=None, zmax=None, cbar="", text=None, height=480):
    fig = go.Figure(go.Heatmap(
        z=piv.values, x=piv.columns, y=piv.index, colorscale=colorscale, zmin=zmin, zmax=zmax,
        xgap=1, ygap=1, colorbar=dict(title=cbar, thickness=12),
        text=text, texttemplate="%{text}" if text is not None else None,
        hovertemplate="x=%{x}, y=%{y}<br>value=%{z:.2f}<extra></extra>"))
    fig.update_layout(title=title, **CHART, height=height)
    return _map_axes(fig)


def tile_heatmap(scored: pd.DataFrame, value: str, title, colorscale, zmin=None, zmax=None, cbar=""):
    return heatmap(scored.pivot(index="y", columns="x", values=value), title, colorscale, zmin, zmax, cbar)


def cell_safety_heatmap(cells: pd.DataFrame, safe_threshold: float, cell: int):
    piv = cells.pivot(index="gy", columns="gx", values="safety")
    text = piv.map(lambda v: f"{v:.2f}").values if cell >= 3 else None
    fig = heatmap(piv, "Risk-aware cell safety (0.6·mean + 0.4·10th pct)", diverging_scale(safe_threshold),
                  0, 1, "P(safe)", text=text)
    return _map_axes(fig, "grid x", "grid y")


def terrain_map(df: pd.DataFrame, title="Terrain", hover_data=None, height=480):
    return _tile_scatter(df, "terrain", TERRAIN_COLORS, title, hover_data, height)


def outcome_map(scored: pd.DataFrame, safe_threshold: float):
    pred = (scored.p_safe >= safe_threshold).astype(int)
    truth = scored["label"]
    outcome = np.select([(pred == 1) & (truth == 0), (pred == 1) & (truth == 1), (pred == 0) & (truth == 1)],
                        ["False SAFE", "Correct safe", "Missed safe"], "Correct unsafe")
    n_fs = int((outcome == "False SAFE").sum())
    return _tile_scatter(scored.assign(outcome=outcome), "outcome", OUTCOME_COLORS,
                         f"Errors on site: {n_fs} false-safe tiles")


def strategy_map(cells: pd.DataFrame, plan: pd.DataFrame, drone_xy, cell: int,
                 title="Autonomous landing strategy map"):
    ranks = cells.pivot(index="gy", columns="gx", values="strategy_rank")
    letters = cells.pivot(index="gy", columns="gx", values="strategy").replace(STRAT_LETTER)
    hover = cells.assign(h=cells.apply(
        lambda r: f"cell ({r.gx},{r.gy}) - <b>{r.strategy}</b><br>safety {r.safety:.2f} · conf {r.conf:.2f}"
                  f"<br>{r.get('terrain', '')}<br>{r.reason}", axis=1)).pivot(index="gy", columns="gx", values="h")

    # Discrete 4-band colour scale, ordered by strategy rank (1 = NO-LAND ... 4 = PROCEED)
    order = ["NO-LAND", "EVALUATE", "CAUTION", "PROCEED"]
    cs = []
    for i, s in enumerate(order):
        cs += [[i / 4, STRAT_COLOR[s]], [(i + 1) / 4, STRAT_COLOR[s]]]

    fig = go.Figure(go.Heatmap(
        z=ranks.values, x=ranks.columns, y=ranks.index, colorscale=cs, zmin=0.5, zmax=4.5, xgap=2, ygap=2,
        text=letters.values, texttemplate="%{text}", textfont=dict(color="white", size=11),
        customdata=hover.values, hovertemplate="%{customdata}<extra></extra>",
        colorbar=dict(thickness=12, tickvals=[1, 2, 3, 4], ticktext=[f"{STRAT_LETTER[s]} {s}" for s in order])))

    # Drone position is in tile units; convert to cell units.
    drone_c = (drone_xy[0] / cell - 0.5, drone_xy[1] / cell - 0.5)
    fig.add_trace(go.Scatter(
        x=[drone_c[0]], y=[drone_c[1]], mode="markers+text", text=["Drone"], textposition="top center",
        marker=dict(symbol="triangle-up", size=18, color=INK, line=dict(color="white", width=2)),
        name="Drone", hoverinfo="name"))
    if plan is not None and len(plan):
        short = ["1st" if r == "PRIMARY" else r.replace("FALLBACK ", "F") for r in plan.role]
        fig.add_trace(go.Scatter(
            x=plan.gx, y=plan.gy, mode="markers+text", text=short, textposition="bottom right",
            textfont=dict(size=13, color=INK), marker=dict(symbol="circle-open", size=30, color=INK, line=dict(width=3)),
            name="Plan", hovertext=plan.role, hoverinfo="text"))
        fig.add_trace(go.Scatter(
            x=[drone_c[0], plan.gx.iloc[0]], y=[drone_c[1], plan.gy.iloc[0]], mode="lines",
            line=dict(color=INK, dash="dot", width=2), hoverinfo="skip"))
    fig.update_layout(title=title, **CHART, height=520, showlegend=False)
    return _map_axes(fig, "grid x", "grid y")


# --- data exploration -------------------------------------------------------------
def feature_histogram(df: pd.DataFrame, feature: str, by_label: bool):
    fig = px.histogram(df, x=feature, color="Safety" if by_label else None, barmode="overlay", nbins=40,
                       color_discrete_map=LABEL_COLORS, opacity=0.6)
    fig.update_layout(**CHART, height=380, title=f"{FEATURE_INFO[feature]['name']} by label")
    return fig


def correlation_matrix(corr: pd.DataFrame):
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale=[c[1] for c in DIVERGING][::-1],
                    zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(**CHART, height=440, title="Correlation matrix")
    return fig


def feature_scatter(df: pd.DataFrame, a: str, b: str, by_label: bool):
    sample = df.sample(min(len(df), 2000), random_state=0)
    fig = px.scatter(sample, x=a, y=b, color="Safety" if by_label else None,
                     color_discrete_map=LABEL_COLORS, opacity=0.55)
    fig.update_traces(marker=dict(size=8, line=dict(width=1, color="white")))
    fig.update_layout(**CHART, height=420, title=f"{a} vs {b}")
    return fig


def safe_rate_bar(table: pd.DataFrame, x: str, x_title: str, height=380):
    fig = px.bar(table, x=x, y="mean", text=table["mean"].map("{:.0%}".format),
                 hover_data={"size": True}, color_discrete_sequence=[SAFE_COLOR])
    fig.update_layout(**CHART, height=height, yaxis_tickformat=".0%", xaxis_title=x_title, yaxis_title="share safe")
    return fig


# --- model evaluation -------------------------------------------------------------
def confusion(m: dict):
    z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    txt = [[f"{m['tn']}<br>correctly rejected", f"{m['fp']}<br><b>FALSE SAFE</b> (crash risk)"],
           [f"{m['fn']}<br>false unsafe (diversion)", f"{m['tp']}<br>correctly cleared"]]
    fig = go.Figure(go.Heatmap(z=z, x=["Pred Unsafe", "Pred Safe"], y=["True Unsafe", "True Safe"],
                               colorscale=SEQUENTIAL, text=txt, texttemplate="%{text}", showscale=False,
                               xgap=2, ygap=2, hovertemplate="%{y} / %{x}: %{z}<extra></extra>"))
    fig.update_layout(title=f"Confusion matrix @ threshold {m['threshold']:.2f}", **CHART, height=340)
    fig.update_yaxes(autorange="reversed")
    return fig


def threshold_tradeoff(sweep: pd.DataFrame, threshold: float):
    long = sweep.melt("threshold", ["false_safe_rate", "recall_safe", "precision_safe"], var_name="metric")
    fig = px.line(long, x="threshold", y="value", color="metric",
                  color_discrete_sequence=[UNSAFE_COLOR, SAFE_COLOR, "#00b894"])
    fig.add_vline(x=threshold, line_dash="dot", annotation_text=f"chosen {threshold:.2f}")
    fig.update_layout(**CHART, height=340, title="Trade-off vs threshold", legend=dict(orientation="h", y=-0.25))
    return fig


def roc(curves: dict, m: dict):
    fig = go.Figure(go.Scatter(x=curves["fpr"], y=curves["tpr"], line=dict(color=SAFE_COLOR, width=2), name="ROC"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=MUTED, dash="dash"), name="random"))
    fig.add_trace(go.Scatter(x=[m["false_safe_rate"]], y=[m["recall_safe"]], mode="markers",
                             marker=dict(size=12, color=INK), name="operating point"))
    fig.update_layout(**CHART, height=330, title=f"ROC (AUC {m['roc_auc']:.3f})", showlegend=False,
                      xaxis_title="False-safe rate (FPR)", yaxis_title="Recall safe (TPR)")
    return fig


def precision_recall(curves: dict, m: dict):
    fig = go.Figure(go.Scatter(x=curves["recall"], y=curves["precision"], line=dict(color=SAFE_COLOR, width=2)))
    fig.update_layout(**CHART, height=330, title=f"Precision-Recall (AP {m['pr_auc']:.3f})",
                      xaxis_title="Recall (safe)", yaxis_title="Precision (safe)")
    return fig


def calibration(rel: pd.DataFrame, brier: float):
    fig = go.Figure([
        go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=MUTED, dash="dash")),
        go.Scatter(x=rel.pred, y=rel.obs, mode="lines+markers", marker=dict(size=9),
                   line=dict(color=SAFE_COLOR, width=2), customdata=rel.n,
                   hovertemplate="pred %{x:.2f} → observed %{y:.2f} (n=%{customdata})<extra></extra>")])
    fig.update_layout(**CHART, height=330, title=f"Calibration (Brier {brier:.3f})", showlegend=False,
                      xaxis_title="Predicted P(safe)", yaxis_title="Observed safe share")
    return fig


def importance(imp: pd.DataFrame):
    fig = px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h", error_x="std",
                 color_discrete_sequence=[SAFE_COLOR])
    fig.update_layout(**CHART, height=340, title="Permutation importance (drop in ROC-AUC when shuffled)")
    return fig


# --- tile inspector -----------------------------------------------------------------
def safety_gauge(p: float, threshold: float, verdict: str, strategy: str):
    restrict = DEFAULT_DECISION["restrict_threshold"] * 100
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number=dict(suffix=" %"),
        title=dict(text=f"P(safe) - <b>{verdict}</b> → {STRAT_LETTER[strategy]} {strategy}"),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=INK, thickness=0.25),
                   steps=[dict(range=[0, restrict], color=STRAT_COLOR["NO-LAND"]),
                          dict(range=[restrict, threshold * 100], color=STRAT_COLOR["EVALUATE"]),
                          dict(range=[threshold * 100, 100], color=STRAT_COLOR["PROCEED"])],
                   threshold=dict(line=dict(color=INK, width=3), value=threshold * 100))))
    fig.update_layout(**CHART, height=290)
    return fig


def contributions(ex: pd.DataFrame):
    ex = ex.assign(direction=np.where(ex.contribution >= 0, "makes it safer", "makes it riskier"))
    fig = px.bar(ex.sort_values("contribution"), x="contribution", y="feature", orientation="h", color="direction",
                 color_discrete_map={"makes it safer": SAFE_COLOR, "makes it riskier": UNSAFE_COLOR},
                 hover_data=["value", "typical"])
    fig.update_layout(**CHART, height=330, title="Why? (change in P(safe) vs a typical tile)",
                      legend=dict(orientation="h", y=-0.25))
    return fig


def sensitivity(grid, proba, feature: str, current: float, threshold: float):
    fig = go.Figure(go.Scatter(x=grid, y=proba, line=dict(color=SAFE_COLOR, width=2)))
    fig.add_hline(y=threshold, line_dash="dot", annotation_text="safe threshold")
    fig.add_vline(x=current, line_color=INK)
    fig.update_layout(**CHART, height=330, yaxis_range=[0, 1], xaxis_title=feature, yaxis_title="P(safe)",
                      title=f"How P(safe) responds to {feature}")
    return fig


# --- real-photo backgrounds -----------------------------------------------------------
def add_background(fig, image, width: float, height: float, opacity: float = 1.0):
    """Stretch a photo under a map whose axes run from -0.5 to width/height - 0.5."""
    if image is None:
        return fig
    fig.add_layout_image(dict(source=image, xref="x", yref="y", x=-0.5, y=-0.5, sizex=width, sizey=height,
                              sizing="stretch", opacity=opacity, layer="below", yanchor="top"))
    return fig


# --- flight simulator -------------------------------------------------------------------
UNKNOWN_BG = "#e7e7e7"


def sim_frame(frame, path_xy, W: int, H: int, cell: int, safe_threshold: float, background=None):
    """One frame of the live simulation: belief map + drone, footprint, target, intruder."""
    fig = go.Figure(go.Heatmap(
        z=frame.belief, x=np.arange(W), y=np.arange(H), colorscale=diverging_scale(safe_threshold),
        zmin=0, zmax=1, opacity=0.6 if background is not None else 1.0,
        colorbar=dict(title="belief<br>P(safe)", thickness=12),
        hovertemplate="tile (%{x},%{y})<br>belief %{z:.2f}<extra></extra>"))
    add_background(fig, background, W, H)

    r = frame.footprint
    fig.add_shape(type="circle", x0=frame.x - r, x1=frame.x + r, y0=frame.y - r, y1=frame.y + r,
                  line=dict(color=INK, width=1.5, dash="dot"))
    for i, c in enumerate(([frame.target] if frame.target else []) + frame.fallbacks):
        fig.add_shape(type="rect", x0=c[0] * cell - 0.5, x1=(c[0] + 1) * cell - 0.5,
                      y0=c[1] * cell - 0.5, y1=(c[1] + 1) * cell - 0.5,
                      line=dict(color=INK, width=3 if i == 0 else 1.5, dash="solid" if i == 0 else "dash"))
    if len(path_xy) > 1:
        px_, py_ = zip(*path_xy)
        fig.add_trace(go.Scatter(x=px_, y=py_, mode="lines", line=dict(color=INK, width=2), hoverinfo="skip"))
    if frame.intruder is not None:
        fig.add_trace(go.Scatter(x=[frame.intruder[0]], y=[frame.intruder[1]], mode="markers+text",
                                 marker=dict(symbol="x", size=16, color=UNSAFE_COLOR, line=dict(width=2, color="white")),
                                 text=["person"], textposition="top center", hoverinfo="text"))
    fig.add_trace(go.Scatter(x=[frame.x], y=[frame.y], mode="markers+text",
                             marker=dict(symbol="triangle-up", size=10 + frame.alt / 4, color=INK,
                                         line=dict(color="white", width=2)),
                             text=[f"{frame.alt:.0f} m"], textposition="bottom center", hoverinfo="skip"))
    fig.update_layout(**{**CHART, "margin": dict(l=10, r=10, t=10, b=10)}, height=520, showlegend=False,
                      plot_bgcolor=UNKNOWN_BG, uirevision="sim")
    fig.update_xaxes(range=[-0.5, W - 0.5], showgrid=False, title=None)
    fig.update_yaxes(range=[H - 0.5, -0.5], showgrid=False, scaleanchor="x", title=None)
    return fig


def sim_trajectory_3d(frames, ground: np.ndarray | None, W: int, H: int, tile_m: float):
    """3-D view of the flight path over the terrain (elevation if known, else flat)."""
    g = ground if ground is not None else np.zeros((H, W))
    g = g - np.nanmin(g)
    xs = np.array([f.x for f in frames])
    ys = np.array([f.y for f in frames])
    gz = g[np.clip(np.round(ys).astype(int), 0, H - 1), np.clip(np.round(xs).astype(int), 0, W - 1)]
    zs = gz + np.array([f.alt for f in frames])
    final = frames[-1].belief
    fig = go.Figure([
        go.Surface(x=np.arange(W) * tile_m, y=np.arange(H) * tile_m, z=g, surfacecolor=np.nan_to_num(final, nan=0.5),
                   colorscale=diverging_scale(0.5), cmin=0, cmax=1, opacity=0.9, showscale=False,
                   hovertemplate="ground<extra></extra>"),
        go.Scatter3d(x=xs * tile_m, y=ys * tile_m, z=zs, mode="lines", line=dict(color=INK, width=6),
                     customdata=np.stack([[f.t for f in frames], [f.phase for f in frames]], -1),
                     hovertemplate="t=%{customdata[0]}s %{customdata[1]}<br>alt %{z:.0f} m<extra></extra>"),
        go.Scatter3d(x=[xs[-1] * tile_m], y=[ys[-1] * tile_m], z=[zs[-1]], mode="markers",
                     marker=dict(size=6, color=INK), hoverinfo="skip"),
    ])
    fig.update_layout(**CHART, height=520, showlegend=False, title="Flight path over terrain (colour = final belief)",
                      scene=dict(xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="height (m)",
                                 yaxis=dict(autorange="reversed"), aspectmode="manual",
                                 aspectratio=dict(x=1.5, y=1.5 * H / W, z=0.5)))
    return fig


def sim_altitude(frames):
    fig = go.Figure(go.Scatter(x=[f.t for f in frames], y=[f.alt for f in frames], mode="lines",
                               line=dict(color=SAFE_COLOR, width=2), name="altitude"))
    fig.update_layout(**CHART, height=260, title="Altitude profile", xaxis_title="time (s)", yaxis_title="m")
    return fig
