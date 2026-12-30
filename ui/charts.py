"""
Plotly dark charts + OpenCV heatmap overlay.

Design rules applied (dataviz method): one y-axis per chart (different measures go to
small multiples, never a dual axis), thin marks with hover tooltips, color follows the
entity (object class) and never its rank, recessive grid, direct object-id labels so
identity never relies on color alone, sequential single-hue ramps for magnitude.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config.settings import EVENT_COLORS_HEX, FEATURE_LABELS, PALETTE, class_color_hex

FONT = dict(family="Inter, Cairo, sans-serif", color=PALETTE["text"], size=12)
GRID = "rgba(148,163,184,0.10)"


def _layout(fig: go.Figure, title: str = "", height: int = 340, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=PALETTE["text"]), x=0.01, xanchor="left"),
        paper_bgcolor=PALETTE["card"], plot_bgcolor=PALETTE["card"], font=FONT, height=height,
        margin=dict(l=48, r=18, t=46 if title else 18, b=40), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)",
                    font=dict(size=11, color=PALETTE["muted"])),
        hoverlabel=dict(bgcolor="#0F1525", bordercolor=PALETTE["violet"], font=dict(family="Inter, Cairo", color=PALETTE["text"])),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=PALETTE["border"], tickfont=dict(color=PALETTE["muted"]))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=PALETTE["border"], tickfont=dict(color=PALETTE["muted"]))
    return fig


def empty_fig(msg: str, height: int = 260) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, font=dict(color=PALETTE["muted"], size=13), x=0.5, y=0.5, xref="paper", yref="paper")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, height=height, legend=False)


# --------------------------------------------------------------------------------------
# Time series
# --------------------------------------------------------------------------------------
def activity_over_time(activity: pd.DataFrame) -> go.Figure:
    """Small multiples (shared time axis): active objects · motion intensity · events."""
    if activity is None or activity.empty:
        return empty_fig("No activity data")
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Active objects", "Motion intensity (mean normalized velocity)", "Events per 5 s bin"))
    x = activity["bin_mid"]
    hover = activity["bin_label"]
    fig.add_trace(go.Scatter(x=x, y=activity["active_objects"], mode="lines+markers", line=dict(color=PALETTE["sky"], width=2, shape="hv"),
                             marker=dict(size=8, line=dict(color=PALETTE["card"], width=2)), name="Active objects",
                             customdata=hover, hovertemplate="%{customdata}<br>Active objects: %{y}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=activity["movement_intensity"], mode="lines", fill="tozeroy",
                             line=dict(color=PALETTE["violet"], width=2), fillcolor="rgba(139,92,246,0.18)", name="Motion",
                             customdata=hover, hovertemplate="%{customdata}<br>Motion: %{y:.3f}/s<extra></extra>"), 2, 1)
    fig.add_trace(go.Bar(x=x, y=activity["event_count"], marker=dict(color=PALETTE["amber"], line=dict(color=PALETTE["card"], width=2)),
                         name="Events", customdata=hover, hovertemplate="%{customdata}<br>Events: %{y}<extra></extra>"), 3, 1)
    fig.update_annotations(font=dict(size=11, color=PALETTE["muted"]), x=0.01, xanchor="left")
    fig.update_xaxes(title_text="Video time (s)", row=3, col=1)
    fig.update_layout(bargap=0.25, hovermode="x unified")
    return _layout(fig, "Activity & Motion Intensity Over Time", height=470, legend=False)


def distance_by_object(summary: pd.DataFrame) -> go.Figure:
    if summary is None or summary.empty:
        return empty_fig("No objects")
    s = summary[summary["class_name"] != "desk"].sort_values("total_distance_norm")
    fig = go.Figure(go.Bar(
        x=s["total_distance_norm"], y=s["object_label"], orientation="h",
        marker=dict(color=[class_color_hex(c) for c in s["class_name"]], line=dict(color=PALETTE["card"], width=2)),
        text=[f"{v:.2f}" for v in s["total_distance_norm"]], textposition="outside", textfont=dict(color=PALETTE["muted"]),
        customdata=np.stack([s["max_velocity"], s["last_known_location"]], axis=1),
        hovertemplate="<b>%{y}</b><br>Total path: %{x:.3f}<br>Peak speed: %{customdata[0]:.3f}/s<br>Last: %{customdata[1]}<extra></extra>",
    ))
    fig.update_xaxes(title_text="Total distance moved (normalized frame units)")
    return _layout(fig, "Total Distance Moved by Object", height=320, legend=False)


def event_type_distribution(events: pd.DataFrame) -> go.Figure:
    if events is None or events.empty:
        return empty_fig("No events")
    vc = events["event_type"].value_counts().sort_values()
    fig = go.Figure(go.Bar(
        x=vc.values, y=vc.index, orientation="h",
        marker=dict(color=[EVENT_COLORS_HEX.get(t, PALETTE["slate"]) for t in vc.index], line=dict(color=PALETTE["card"], width=2)),
        text=vc.values, textposition="outside", textfont=dict(color=PALETTE["muted"]),
        hovertemplate="<b>%{y}</b>: %{x} events<extra></extra>",
    ))
    fig.update_xaxes(title_text="Count")
    return _layout(fig, "Event Type Distribution", height=320, legend=False)


def interaction_matrix(labels: List[str], counts: np.ndarray, durs: np.ndarray) -> go.Figure:
    if not labels or counts.sum() == 0:
        return empty_fig("No pairwise interactions detected")
    text = [[f"{int(c)}× / {d:.1f}s" if c else "" for c, d in zip(rc, rd)] for rc, rd in zip(counts, durs)]
    fig = go.Figure(go.Heatmap(
        z=durs, x=labels, y=labels, text=text, texttemplate="%{text}", textfont=dict(size=10, color="#F8FAFC"),
        colorscale=[[0, "#1A2238"], [0.35, "#4C2F8F"], [0.7, "#7C3AED"], [1, "#C4B5FD"]],
        colorbar=dict(title=dict(text="seconds", font=dict(color=PALETTE["muted"])), tickfont=dict(color=PALETTE["muted"])),
        xgap=2, ygap=2, hovertemplate="%{y} ↔ %{x}<br>%{text}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, "Object Interaction Matrix (count / total duration)", height=360, legend=False)


def anomaly_timeline(windows: pd.DataFrame, threshold: float, events: Optional[pd.DataFrame] = None,
                     model: str = "") -> go.Figure:
    if windows is None or windows.empty:
        return empty_fig("No anomaly windows")
    w = windows.copy()
    w["t_mid"] = (w["t_start"] + w["t_end"]) / 2
    fig = go.Figure()
    flagged = w[w["is_anomaly"]]
    for _, r in flagged.iterrows():
        fig.add_vrect(x0=r.t_start, x1=r.t_end, fillcolor="rgba(244,63,94,0.10)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(
        x=w["t_mid"], y=w["anomaly_score"], mode="lines+markers", name="Anomaly score",
        line=dict(color=PALETTE["violet"], width=2), marker=dict(size=8, color=PALETTE["violet"], line=dict(color=PALETTE["card"], width=2)),
        customdata=np.stack([w["t_start_str"], w["t_end_str"], w["top_features"].fillna("")], axis=1),
        hovertemplate="%{customdata[0]}–%{customdata[1]}<br>Score: %{y:.0f}%<br>%{customdata[2]}<extra></extra>",
    ))
    if not flagged.empty:
        fig.add_trace(go.Scatter(
            x=flagged["t_mid"], y=flagged["anomaly_score"], mode="markers", name="Flagged window",
            marker=dict(size=13, color=PALETTE["rose"], symbol="diamond", line=dict(color=PALETTE["card"], width=2)),
            customdata=np.stack([flagged["reason_en"]], axis=1),
            hovertemplate="⚠️ %{customdata[0]}<br>Score: %{y:.0f}%<extra></extra>",
        ))
    fig.add_hline(y=threshold, line=dict(color=PALETTE["rose"], dash="dash", width=1.5),
                  annotation_text=f"alert threshold {threshold:.0f}%", annotation_font_color=PALETTE["rose"],
                  annotation_position="top left")
    if events is not None and not events.empty:
        un = events[events["event_type"] == "UNUSUAL_EVENT"]
        for _, r in un.iterrows():
            fig.add_annotation(x=r.timestamp_sec, y=min(100, r.anomaly_score + 9), text=f"⚠️ {r.primary_object}",
                               showarrow=False, font=dict(size=10, color="#FDA4AF"))
    fig.update_yaxes(range=[0, 108], title_text="Anomaly score (%)")
    fig.update_xaxes(title_text="Video time (s)")
    fig.update_layout(hovermode="closest")
    return _layout(fig, f"Anomaly Score Timeline · {model}", height=360)


def feature_spikes(window_row: pd.Series) -> go.Figure:
    feats = list(FEATURE_LABELS.keys())
    z = [float(window_row.get(f"z_{f}", 0) or 0) for f in feats]
    names = [FEATURE_LABELS[f][0] for f in feats]
    colors = [PALETTE["rose"] if v >= 1.5 else ("#7C3AED" if v > 0 else "#334155") for v in z]
    fig = go.Figure(go.Bar(x=z, y=names, orientation="h", marker=dict(color=colors, line=dict(color=PALETTE["card"], width=2)),
                           hovertemplate="%{y}: z=%{x:+.2f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=PALETTE["border"], width=1))
    fig.update_xaxes(title_text="Standardized deviation (z)")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, "Feature spike breakdown", height=280, legend=False)


# --------------------------------------------------------------------------------------
# Spatial
# --------------------------------------------------------------------------------------
def _bg_rgb(background_path: str, width: int, height: int) -> np.ndarray:
    img = cv2.imread(background_path) if background_path else None
    if img is None:
        img = np.full((height or 540, width or 960, 3), 25, np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def heatmap_overlay(heat: np.ndarray, background_path: str, width: int, height: int, cmap: str = "inferno") -> np.ndarray:
    """Blend a Gaussian-smoothed occupancy grid onto the clean room frame (alpha ∝ density)."""
    bg = _bg_rgb(background_path, width, height)
    H, W = bg.shape[:2]
    if heat is None or heat.size == 0 or heat.max() <= 0:
        return bg
    up = cv2.resize(heat.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    up = np.clip(up / max(up.max(), 1e-9), 0, 1)
    cm = cv2.COLORMAP_INFERNO if cmap == "inferno" else cv2.COLORMAP_TURBO
    colored = cv2.cvtColor(cv2.applyColorMap((up * 255).astype(np.uint8), cm), cv2.COLOR_BGR2RGB)
    dim = (bg.astype(np.float32) * 0.55)
    alpha = (np.clip(up * 1.4, 0, 0.85))[..., None]
    out = dim * (1 - alpha) + colored.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def heatmap_figure(overlay_rgb: np.ndarray) -> go.Figure:
    fig = go.Figure(go.Image(z=overlay_rgb, hoverinfo="skip"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    h, w = overlay_rgb.shape[:2]
    return _layout(fig, "2D Spatial Activity Heatmap (motion-weighted occupancy)", height=int(min(520, 40 + 640 * h / max(w, 1))), legend=False)


def trajectory_map(trajectories: Dict[str, pd.DataFrame], background_path: str, width: int, height: int) -> go.Figure:
    bg = _bg_rgb(background_path, width, height)
    H, W = bg.shape[:2]
    dim = (bg.astype(np.float32) * 0.42).astype(np.uint8)
    fig = go.Figure(go.Image(z=dim, hoverinfo="skip"))
    for label, df in trajectories.items():
        if df.empty:
            continue
        cls = label.split("#")[0]
        color = class_color_hex(cls)
        xs, ys = df["cx_norm"] * W, df["cy_norm"] * H
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", line=dict(color=color, width=2), name=label, legendgroup=label,
            customdata=np.stack([df["timestamp_str"], df["zone"]], axis=1),
            hovertemplate=f"<b>{label}</b><br>%{{customdata[0]}} · %{{customdata[1]}}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(x=[xs.iloc[0]], y=[ys.iloc[0]], mode="markers", legendgroup=label, showlegend=False,
                                 marker=dict(size=10, color=color, symbol="circle", line=dict(color="#F8FAFC", width=2)),
                                 hovertemplate=f"<b>{label}</b> start {df['timestamp_str'].iloc[0]}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[xs.iloc[-1]], y=[ys.iloc[-1]], mode="markers+text", legendgroup=label, showlegend=False,
                                 text=[label], textposition="top center", textfont=dict(color="#F8FAFC", size=11),
                                 marker=dict(size=11, color=color, symbol="x", line=dict(color="#F8FAFC", width=1)),
                                 hovertemplate=f"<b>{label}</b> end {df['timestamp_str'].iloc[-1]}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, W])
    fig.update_yaxes(visible=False, range=[H, 0])
    fig = _layout(fig, "2D Multi-Object Trajectory Map (● start · ✕ end)", height=int(min(600, 110 + 640 * H / max(W, 1))))
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, x=0, xanchor="left"), margin=dict(b=60))
    return fig
