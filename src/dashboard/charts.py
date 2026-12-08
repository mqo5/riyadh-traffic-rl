"""Plotly figures for the dashboard. Colours follow the Phase 1-5 plots (scripts/plot_phase1/4).

Roads are shown as small multiples (one panel per road), so colour always means controller (or mode),
never road. Modes use their own hues, distinct from the controller hues.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

CTRL_COLOR = {"fixed": "#257de0", "actuated": "#f47230", "live": "#00b894", "forecast": "#f2a600",
              "hybrid": "#ee7fac"}
CTRL_NAME = {"fixed": "Fixed-time", "actuated": "Actuated", "live": "RL live-only", "forecast": "RL forecast-only",
             "hybrid": "RL hybrid"}
MODE_COLOR = {"forecast-driven": "#008a17", "reactive": "#6a4ce2", "incident": "#ec4647", "fallback": "#9c9c9c"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SHADE_INCIDENT, SHADE_EVENT = "rgba(236,70,71,0.10)", "rgba(106,76,226,0.08)"


def to_time(day: str, seconds) -> pd.DatetimeIndex | pd.Timestamp:
    base = pd.Timestamp(day)
    if np.isscalar(seconds):
        return base + pd.to_timedelta(float(seconds), unit="s")
    return base + pd.to_timedelta(np.asarray(seconds, dtype=float), unit="s")


def _layout(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      title=dict(text=title, font=dict(size=14, color=TEXT)) if title else None,
                      plot_bgcolor="white", paper_bgcolor="white", font=dict(color=TEXT, size=12),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                      hovermode="x unified")
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickformat="%H:%M")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def add_spans(fig: go.Figure, day: str, incidents: list[dict], events: list[tuple[float, float]],
              rows: int, window: tuple[float, float] | None = None) -> None:
    """Shade incidents (red tint) and unannounced event windows (violet tint) on every panel,
    clipped to the shown window."""
    lo, hi = window or (0.0, 86400.0)
    spans = [(a, b, SHADE_EVENT) for a, b in events] +             [(i["start_s"], i["end_s"], SHADE_INCIDENT) for i in incidents]
    for a, b, color in spans:
        a, b = max(a, lo), min(b, hi)
        if b <= a:
            continue
        for r in range(1, rows + 1):
            fig.add_vrect(x0=to_time(day, a), x1=to_time(day, b), fillcolor=color, line_width=0,
                          layer="below", row=r, col=1)


def add_cursor(fig: go.Figure, day: str, t: float | None) -> None:
    if t is not None:
        fig.add_vline(x=to_time(day, t), line_color=TEXT, line_width=1, line_dash="dot")


def _road_axes(fig: go.Figure, approaches: list[str], day: str, window: tuple[float, float] | None) -> None:
    for r, a in enumerate(approaches, start=1):
        fig.update_yaxes(title_text=a, title_font=dict(size=13, color=TEXT), title_standoff=4, row=r, col=1)
    if window:
        fig.update_xaxes(range=[to_time(day, window[0]), to_time(day, window[1])])


def road_panels(series: dict[str, tuple[str, pd.DataFrame]], approaches: list[str], day: str, title: str,
                incidents: list[dict] | None = None, events: list[tuple[float, float]] | None = None,
                t_cursor: float | None = None, window: tuple[float, float] | None = None,
                height: int = 520) -> go.Figure:
    """One panel per road (y-axis label = road); one line per controller.
    series: label -> (kind, wide df [index: seconds of day, columns: roads])."""
    fig = make_subplots(rows=len(approaches), cols=1, shared_xaxes=True, vertical_spacing=0.035)
    for label, (kind, w) in series.items():
        if window:
            w = w[(w.index >= window[0]) & (w.index <= window[1])]
        for r, a in enumerate(approaches, start=1):
            if a not in w:
                continue
            fig.add_trace(go.Scatter(x=to_time(day, w.index), y=w[a], name=label, legendgroup=label,
                                     showlegend=r == 1, mode="lines",
                                     hovertemplate=f"{a} %{{y:.0f}}<extra>{label}</extra>",
                                     line=dict(color=CTRL_COLOR.get(kind, TEXT2), width=2 if kind == "hybrid" else 1.5)),
                          row=r, col=1)
    add_spans(fig, day, incidents or [], events or [], len(approaches), window)
    add_cursor(fig, day, t_cursor)
    _road_axes(fig, approaches, day, window)
    fig = _layout(fig, height)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(title_text=f"{title}  ", y=1.0, yanchor="bottom"))
    return fig


def mode_strip(df: pd.DataFrame, day: str, t_cursor: float | None = None,
               window: tuple[float, float] | None = None, height: int = 120) -> go.Figure:
    """Mode of each minute (most frequent mode among that minute's decisions)."""
    d = df[["t", "mode"]]
    if window:
        d = d[(d.t >= window[0]) & (d.t <= window[1])]
    m = d.assign(minute=(d.t // 60) * 60).groupby("minute")["mode"].agg(lambda s: s.value_counts().index[0])
    fig = go.Figure()
    for mode, color in MODE_COLOR.items():
        mm = m[m == mode]
        fig.add_trace(go.Bar(x=to_time(day, mm.index + 30), y=np.ones(len(mm)), width=60_000, name=mode,
                             marker=dict(color=color, line_width=0), hovertemplate="%{x|%H:%M} " + mode + "<extra></extra>"))
    add_cursor(fig, day, t_cursor)
    fig.update_layout(barmode="overlay", bargap=0)
    fig.update_yaxes(visible=False, range=[0, 1])
    fig = _layout(fig, height)
    fig.update_layout(hovermode="closest")
    return fig


def trust_panels(df: pd.DataFrame, approaches: list[str], day: str, threshold: float,
                 t_cursor: float | None = None, window: tuple[float, float] | None = None,
                 height: int = 420) -> go.Figure:
    """Per-road forecast trust (last logged value of each minute), with the forecast-driven threshold."""
    d = df if not window else df[(df.t >= window[0]) & (df.t <= window[1])]
    d = d.groupby((d.t // 60) * 60).last()
    fig = make_subplots(rows=len(approaches), cols=1, shared_xaxes=True, vertical_spacing=0.035)
    for r, a in enumerate(approaches, start=1):
        fig.add_trace(go.Scatter(x=to_time(day, d.index), y=d[f"trust_{a}"], mode="lines", name="trust",
                                 showlegend=False, line=dict(color=TEXT, width=1.5),
                                 customdata=d[f"trust_reason_{a}"],
                                 hovertemplate=f"{a} trust %{{y:.2f}} (%{{customdata}})<extra></extra>"),
                      row=r, col=1)
        fig.add_hline(y=threshold, line_color=MODE_COLOR["forecast-driven"], line_dash="dash", line_width=1,
                      row=r, col=1)
    add_cursor(fig, day, t_cursor)
    fig.update_yaxes(range=[0, 1.08], tickvals=[0, 0.5, 1])
    _road_axes(fig, approaches, day, window)
    return _layout(fig, height)


def line(df: pd.DataFrame, x: str, cols: dict[str, tuple[str, str]], day: str, y_title: str,
         t_cursor: float | None = None, height: int = 220, y_range: list[float] | None = None) -> go.Figure:
    """Simple time chart. cols: column -> (label, color)."""
    fig = go.Figure()
    for c, (label, color) in cols.items():
        fig.add_trace(go.Scatter(x=to_time(day, df[x]), y=df[c], name=label, mode="lines",
                                 line=dict(color=color, width=1.5)))
    add_cursor(fig, day, t_cursor)
    fig.update_yaxes(title_text=y_title, title_font=dict(size=11, color=TEXT2), range=y_range)
    return _layout(fig, height)


def sensitivity_bars(rows: list[tuple[str, float, float]], p_now: float, height: int = 220) -> go.Figure:
    """Horizontal bars: P(next) with each input group at its typical value, vs the logged state."""
    groups = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    fig = go.Figure(go.Bar(x=vals, y=groups, orientation="h", marker=dict(color=TEXT2, line_width=0),
                           text=[f"{v:.2f} ({v - p_now:+.2f})" for v in vals], textposition="outside",
                           hovertemplate="%{y}: P(next) %{x:.2f}<extra></extra>", showlegend=False))
    fig.add_vline(x=p_now, line_color=CTRL_COLOR["hybrid"], line_width=2)
    fig.add_annotation(x=p_now, y=1.0, yref="paper", text=f"logged state: {p_now:.2f}", showarrow=False,
                       yanchor="bottom", font=dict(size=11, color=TEXT2))
    fig = _layout(fig, height)
    fig.update_xaxes(range=[0, 1.15], title_text="P(next) if this input group had its typical value",
                     title_font=dict(size=11, color=TEXT2), tickformat=".1f", showgrid=True, gridcolor=GRID)
    fig.update_layout(hovermode="closest", margin=dict(l=10, r=10, t=30, b=10))
    return fig
