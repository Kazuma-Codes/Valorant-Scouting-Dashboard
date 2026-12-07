"""
fast single-trace rendering for hundreds of aim/sniper vectors
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .demo_simulator import DEMO_SECTORS
from .utility_engine import build_aim_segments


def _base_layout(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0b121d",
        height=height,
        margin=dict(l=10, r=10, t=24, b=10),
        font=dict(family="Inter, sans-serif", color="#dce7f4"),
    )
    return fig


def _empty_figure(message: str, height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(size=14, color="#93a5b9"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _base_layout(fig, height=height)


def _add_map_calibration_shapes(
    fig: go.Figure,
    map_bounds: dict[str, float] | None,
    is_demo: bool,
) -> None:
    if map_bounds:
        fig.add_shape(
            type="rect",
            x0=map_bounds["min_x"],
            y0=map_bounds["min_y"],
            x1=map_bounds["max_x"],
            y1=map_bounds["max_y"],
            line=dict(color="#2c4159", width=1.5, dash="dot"),
            layer="below",
        )
    if is_demo:
        for sec in DEMO_SECTORS:
            fig.add_shape(
                type="rect",
                x0=sec["x0"],
                y0=sec["y0"],
                x1=sec["x1"],
                y1=sec["y1"],
                fillcolor="rgba(82, 224, 208, 0.04)",
                line=dict(color="rgba(82, 224, 208, 0.25)", width=1),
                layer="below",
            )
            fig.add_annotation(
                x=(sec["x0"] + sec["x1"]) / 2,
                y=sec["y1"] - 220,
                text=sec["label"],
                showarrow=False,
                font=dict(size=10, color="#6d8ba6"),
            )


def build_map_pool_figure(map_pool: pd.DataFrame) -> go.Figure:
    if map_pool.empty:
        return _empty_figure("No map history available.", height=300)
    fig = go.Figure(
        data=[
            go.Bar(
                x=map_pool["map"],
                y=map_pool["games"],
                text=map_pool["win_rate"].map(lambda w: f"{w:.0f}% WR"),
                textposition="outside",
                marker_color="#52e0d0",
                opacity=0.9,
            )
        ]
    )
    fig.update_yaxes(title="Games Played")
    fig.update_xaxes(title="Map")
    return _base_layout(fig, height=300)


def build_utility_map_figure(
    casts: pd.DataFrame,
    hotspots: pd.DataFrame | None = None,
    map_bounds: dict[str, float] | None = None,
    is_demo: bool = False,
    show_aim_rays: bool = True,
    show_hotspots: bool = True,
) -> go.Figure:
    """Plot cast origins, optional 10 m tactical bins, and interpolated aim sightline rays."""
    if casts.empty:
        return _empty_figure("No ability casts match the current filters.", height=540)

    fig = px.scatter(
        casts,
        x="x",
        y="y",
        color="character_name",
        symbol="movement_state",
        hover_data={
            "player_name": True,
            "team_name": True,
            "ability": True,
            "round_number": True,
            "round_phase": True,
            "side": True,
            "quality": True,
            "x": ":.0f",
            "y": ":.0f",
        },
        opacity=0.82,
    )
    fig.update_traces(marker=dict(size=9, line=dict(width=0.6, color="#080c14")))

    _add_map_calibration_shapes(fig, map_bounds, is_demo=is_demo)

    if show_hotspots and hotspots is not None and not hotspots.empty:
        max_c = max(int(hotspots["casts"].max()), 1)
        for row in hotspots.itertuples():
            alpha = 0.08 + 0.25 * (int(row.casts) / max_c)
            x0, y0 = float(row.cell_x) * 1000.0, float(row.cell_y) * 1000.0
            fig.add_shape(
                type="rect",
                x0=x0,
                y0=y0,
                x1=x0 + 1000.0,
                y1=y0 + 1000.0,
                fillcolor=f"rgba(255, 136, 93, {alpha:.2f})",
                line=dict(color="rgba(255, 136, 93, 0.55)", width=1),
                layer="below",
            )

    if show_aim_rays:
        segs = build_aim_segments(casts)
        if not segs.empty:
            rx: list[float | None] = []
            ry: list[float | None] = []
            for row in segs.itertuples():
                rx.extend([float(row.x), float(row.aim_end_x), None])
                ry.extend([float(row.y), float(row.aim_end_y), None])
            fig.add_trace(
                go.Scatter(
                    x=rx,
                    y=ry,
                    mode="lines",
                    name="Aim Direction (view)",
                    line=dict(color="rgba(82, 224, 208, 0.45)", width=1.4),
                    hoverinfo="skip",
                )
            )

    fig.update_yaxes(scaleanchor="x", scaleratio=1, title="GRID Y (cm)")
    fig.update_xaxes(title="GRID X (cm)")
    fig.update_layout(legend_title="Agent / Movement")
    return _base_layout(fig, height=540)


def build_phase_tempo_figure(phase_tempo: pd.DataFrame) -> go.Figure:
    if phase_tempo.empty:
        return _empty_figure("No round-phase timing data available.", height=300)
    fig = px.bar(
        phase_tempo,
        x="round_phase",
        y="casts",
        color="side",
        barmode="group",
        color_discrete_map={"Attack": "#ff885d", "Defense": "#52e0d0", "Unknown": "#8293a8"},
    )
    fig.update_xaxes(title="Round Phase")
    fig.update_yaxes(title="Casts")
    return _base_layout(fig, height=300)


def build_sniper_sightline_figure(
    sniper_df: pd.DataFrame,
    map_bounds: dict[str, float] | None = None,
    is_demo: bool = False,
) -> go.Figure:
    """Plot verified Operator kill-to-victim sightline segments."""
    if sniper_df.empty:
        return _empty_figure("No verified Operator engagements with coordinates in this selection.", height=480)

    coord_df = sniper_df.dropna(subset=["killer_x", "killer_y", "victim_x", "victim_y"]).copy()
    if coord_df.empty:
        return _empty_figure("Operator kills exist, but player coordinates were absent in this feed.", height=480)

    fig = go.Figure()
    _add_map_calibration_shapes(fig, map_bounds, is_demo=is_demo)

    for role_label, color in (
        (coord_df["role_view"].iloc[0], "#f4c95d"),
    ):
        pass  # Handled cleanly below by grouping

    palette = {"Kill": "#52e0d0", "Other": "#ff6b6b"}
    for role_label, grp in coord_df.groupby("role_view"):
        is_opp_kill = "Op Kill" in str(role_label)
        color = palette["Kill"] if is_opp_kill else palette["Other"]
        lx, ly = [], []
        for row in grp.itertuples():
            lx.extend([float(row.killer_x), float(row.victim_x), None])
            ly.extend([float(row.killer_y), float(row.victim_y), None])
        fig.add_trace(
            go.Scatter(x=lx, y=ly, mode="lines", name=f"{role_label} Sightline", line=dict(color=color, width=1.6, dash="solid" if is_opp_kill else "dot"))
        )
        fig.add_trace(
            go.Scatter(
                x=grp["killer_x"],
                y=grp["killer_y"],
                mode="markers",
                name=f"{role_label} (Sniper Pos)",
                marker=dict(symbol="star", size=11, color=color, line=dict(width=1, color="#080c14")),
                text=grp.apply(lambda r: f"R{r['round_number']} · {r['killer_name']} -> {r['victim_name']}", axis=1),
                hoverinfo="text",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=grp["victim_x"],
                y=grp["victim_y"],
                mode="markers",
                name=f"{role_label} (Target Pos)",
                marker=dict(symbol="x", size=8, color=color),
                hoverinfo="skip",
            )
        )

    fig.update_yaxes(scaleanchor="x", scaleratio=1, title="GRID Y (cm)")
    fig.update_xaxes(title="GRID X (cm)")
    return _base_layout(fig, height=480)


def build_opening_duel_impact_figure(impact_df: pd.DataFrame) -> go.Figure:
    if impact_df.empty:
        return _empty_figure("No opening duel data available.", height=280)
    ordered = impact_df.sort_values("win_rate_pct", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered["win_rate_pct"],
                y=ordered["scenario"],
                orientation="h",
                text=ordered.apply(lambda r: f"{r['win_rate_pct']:.1f}% (n={r['rounds']})", axis=1),
                textposition="auto",
                marker_color="#ff885d",
            )
        ]
    )
    fig.update_xaxes(range=[0, 105], title="Team Round Win %")
    fig.update_yaxes(title="")
    return _base_layout(fig, height=280)