"""
Interactive Visual Hospital Floor-Plan Map Renderer for Apex SmartHealth.
Built with Plotly Graph Objects using a clean Medical Blueprint aesthetic.
"""

from typing import Any, Dict, List, Tuple
import plotly.graph_objects as go


# Architectural reference landmarks across the 0-100 campus floor-plan grid
CAMPUS_REFERENCE_NODES: List[Tuple[float, float, str, str]] = [
    (10, 50, "Main Entrance / Lobby", "Entrance"),
    (25, 50, "Central Atrium & Help Desk", "Atrium"),
    (40, 65, "Main Staircase A", "Stairs"),
    (40, 35, "Elevator Bay 1 (Wheelchair Priority)", "Elevator"),
    (26, 87, "Orthopedics (Bldg B, Ground)", "Department"),
    (44, 88, "Neurology (Bldg B, 3rd Fl)", "Department"),
    (68, 67, "Emergency Red Bay (Bldg A, Ground)", "Department"),
    (87, 65, "Cardiology (Bldg A, 2nd Fl)", "Department"),
    (70, 46, "Pathology Lab (Bldg A, 1st Fl)", "Department"),
    (87, 44, "Radiology MRI/CT (Bldg A, B1)", "Department"),
    (70, 18, "Pediatrics (Bldg C, 1st Fl)", "Department"),
    (87, 18, "Ophthalmology (Bldg C, 2nd Fl)", "Department"),
]


def _add_campus_blueprint_zones(fig: go.Figure, wheelchair_mode: bool) -> None:
    """Draws shaded architectural building blocks, hubs, and zone labels."""
    zones = [
        # (x0, y0, x1, y1, fillcolor, linecolor, label, label_x, label_y)
        (2, 36, 16, 64, "rgba(235, 243, 250, 0.85)", "#94A3B8", "MAIN ENTRANCE<br>LOBBY", 9, 60),
        (17.5, 36, 32.5, 64, "rgba(224, 242, 254, 0.70)", "#7DD3FC", "CENTRAL ATRIUM<br>& HELP DESK", 25, 60),
        (34, 57, 46, 73, "rgba(254, 243, 199, 0.65)" if not wheelchair_mode else "rgba(241, 245, 249, 0.55)", "#F59E0B" if not wheelchair_mode else "#CBD5E1", "STAIRS A<br>" + ("(BYPASSED)" if wheelchair_mode else "(ACTIVE HUB)"), 40, 70),
        (34, 27, 46, 43, "rgba(232, 248, 245, 0.85)" if wheelchair_mode else "rgba(235, 243, 250, 0.65)", "#2E8B57" if wheelchair_mode else "#94A3B8", "ELEVATOR BAY 1<br>(WHEELCHAIR)", 40, 30),
        (18, 75, 50, 96, "rgba(235, 243, 250, 0.65)", "#64748B", "BUILDING B — WEST / NORTH WING", 34, 93.5),
        (54, 38, 96, 74, "rgba(235, 243, 250, 0.65)", "#64748B", "BUILDING A — EAST WING", 75, 71.5),
        (54, 6, 96, 34, "rgba(235, 243, 250, 0.65)", "#64748B", "BUILDING C — SOUTH WING", 75, 31.5),
    ]

    for x0, y0, x1, y1, fill, border, label, lx, ly in zones:
        fig.add_shape(
            type="rect",
            x0=x0, y0=y0, x1=x1, y1=y1,
            fillcolor=fill,
            line=dict(color=border, width=1.5, dash="dot" if "BYPASSED" in label else "solid"),
            layer="below",
        )
        fig.add_annotation(
            x=lx, y=ly,
            text=f"<b>{label}</b>",
            showarrow=False,
            font=dict(size=9.5, color="#334155" if "BYPASSED" not in label else "#94A3B8"),
            align="center",
        )


def render_hospital_map(
    route_data: Dict[str, Any],
    department_info: Dict[str, Any],
    wheelchair_mode: bool,
    completed_steps: int = 0
) -> go.Figure:
    """
    Renders an interactive Plotly 2D Hospital Floor-Plan Map showing architectural
    zones, landmark reference nodes, active route, and live waypoint completion.
    """
    fig = go.Figure()
    _add_campus_blueprint_zones(fig, wheelchair_mode)

    # 1. Subtle Campus Reference Landmarks
    ref_x = [n[0] for n in CAMPUS_REFERENCE_NODES]
    ref_y = [n[1] for n in CAMPUS_REFERENCE_NODES]
    ref_text = [f"<b>{n[2]}</b><br>Zone: {n[3]}" for n in CAMPUS_REFERENCE_NODES]
    fig.add_trace(
        go.Scatter(
            x=ref_x,
            y=ref_y,
            mode="markers",
            name="Hospital Landmarks",
            marker=dict(size=8, color="#CBD5E1", line=dict(color="#64748B", width=1)),
            text=ref_text,
            hoverinfo="text",
        )
    )

    # Highlight Elevator Bay 1 & Staircase A specifically in the legend
    fig.add_trace(
        go.Scatter(
            x=[40],
            y=[35],
            mode="markers",
            name="Elevator / Ramp Zone",
            marker=dict(
                size=14,
                symbol="square",
                color="#E8F8F5" if wheelchair_mode else "#EBF3FA",
                line=dict(color="#2E8B57", width=2),
            ),
            text=["<b>Elevator Bay 1 (Wheelchair Priority)</b><br>Step-free vertical lift & wide stretcher access"],
            hoverinfo="text",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[40],
            y=[65],
            mode="markers",
            name="Stairs (Bypassed if Wheelchair ON)" if wheelchair_mode else "Staircase Zone",
            marker=dict(
                size=13,
                symbol="triangle-up" if not wheelchair_mode else "x",
                color="#FEF3C7" if not wheelchair_mode else "#F1F5F9",
                line=dict(color="#D97706" if not wheelchair_mode else "#94A3B8", width=2),
            ),
            text=[
                "<b>Main Staircase A</b><br>"
                + ("Bypassed in Wheelchair / Stretcher Mode" if wheelchair_mode else "Standard vertical stair access")
            ],
            hoverinfo="text",
        )
    )

    # 2. Extract Active Route Coordinates
    coords = route_data.get("coordinates") or (
        route_data.get("wheelchair_coordinates") if wheelchair_mode else route_data.get("standard_coordinates")
    ) or [[10, 50, "Main Entrance / Lobby"]]

    directions = route_data.get("directions", [])
    triage_level = (
        department_info.get("triage_level")
        or route_data.get("triage_level")
        or "ROUTINE"
    )
    is_emergency = str(triage_level).upper() == "EMERGENCY"
    active_color = "#DC2626" if is_emergency else "#2E8B57"
    completed_color = "#0284C7"

    xs = [float(pt[0]) for pt in coords]
    ys = [float(pt[1]) for pt in coords]
    labels = [str(pt[2]) for pt in coords]
    total_nodes = len(coords)

    # Clamp completed_steps safely
    done_count = max(0, min(int(completed_steps), total_nodes))

    # 3. Draw Active Remaining Route Line & Completed Segment Line
    if total_nodes >= 2:
        # Full remaining or active baseline path
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name="Active Navigation Path",
                line=dict(color=active_color, width=4.5, dash="solid"),
                hoverinfo="skip",
            )
        )

        # Highlight completed path segments if user checked off >= 2 waypoints
        if done_count >= 2:
            fig.add_trace(
                go.Scatter(
                    x=xs[:done_count],
                    y=ys[:done_count],
                    mode="lines",
                    name="Completed Segments",
                    line=dict(color=completed_color, width=6),
                    hoverinfo="skip",
                )
            )

    # 4. Plot Start Marker
    start_hover = f"<b>START (Step 1): {labels[0]}</b>"
    if directions:
        start_hover += f"<br>{directions[0].get('instruction', '')}"
    fig.add_trace(
        go.Scatter(
            x=[xs[0]],
            y=[ys[0]],
            mode="markers+text",
            name="Start Point",
            marker=dict(
                size=16,
                symbol="circle",
                color=completed_color if done_count >= 1 else "#0EA5E9",
                line=dict(color="#FFFFFF", width=2.5),
            ),
            text=["START"],
            textposition="bottom center",
            textfont=dict(size=10, color="#0F172A", family="Arial Black"),
            hovertext=[start_hover],
            hoverinfo="text",
        )
    )

    # 5. Plot Intermediate Waypoint Markers (color shifts as checklist progresses)
    if total_nodes > 2:
        inter_x, inter_y, inter_colors, inter_texts, inter_hovers = [], [], [], [], []
        for idx in range(1, total_nodes - 1):
            step_num = idx + 1
            is_done = idx < done_count
            inst = directions[idx].get("instruction", "") if idx < len(directions) else ""
            status_tag = "COMPLETED" if is_done else "UPCOMING"
            inter_x.append(xs[idx])
            inter_y.append(ys[idx])
            inter_colors.append(completed_color if is_done else active_color)
            inter_texts.append(f"S{step_num}")
            inter_hovers.append(
                f"<b>Step {step_num} ({status_tag}): {labels[idx]}</b><br>{inst}"
            )

        fig.add_trace(
            go.Scatter(
                x=inter_x,
                y=inter_y,
                mode="markers+text",
                name="Route Waypoints",
                marker=dict(
                    size=18,
                    symbol="circle",
                    color=inter_colors,
                    line=dict(color="#FFFFFF", width=2),
                ),
                text=inter_texts,
                textposition="middle center",
                textfont=dict(size=9, color="#FFFFFF"),
                hovertext=inter_hovers,
                hoverinfo="text",
            )
        )

    # 6. Plot Destination Star / Pin Marker
    dest_name = department_info.get("name", labels[-1])
    dest_room = department_info.get("room", "")
    dest_floor = route_data.get("floor_level") or department_info.get("floor", "Ground Floor")
    dest_hover = (
        f"<b>DESTINATION: {dest_name}</b><br>"
        f"Floor: {dest_floor} | {dest_room}<br>"
        f"Landmark: {labels[-1]}"
    )

    if total_nodes >= 2:
        # Outer halo for pulsing/highlighted look
        fig.add_trace(
            go.Scatter(
                x=[xs[-1]],
                y=[ys[-1]],
                mode="markers",
                showlegend=False,
                marker=dict(
                    size=28,
                    symbol="circle",
                    color="rgba(220, 38, 38, 0.18)" if is_emergency else "rgba(46, 139, 87, 0.20)",
                    line=dict(color=active_color, width=1.5),
                ),
                hoverinfo="skip",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[xs[-1]],
                y=[ys[-1]],
                mode="markers+text",
                name=f"Destination ({dest_floor})",
                marker=dict(
                    size=19,
                    symbol="star",
                    color=completed_color if done_count >= total_nodes else active_color,
                    line=dict(color="#FFFFFF", width=2),
                ),
                text=[f"DEST ({dest_floor})"],
                textposition="top center",
                textfont=dict(size=10, color="#0F172A", family="Arial Black"),
                hovertext=[dest_hover],
                hoverinfo="text",
            )
        )

    # 7. Layout Configuration (Clean Light Medical Blueprint Aesthetic)
    mode_badge = "♿ Wheelchair / Elevator-Only" if wheelchair_mode else "🚶 Standard Route"
    fig.update_layout(
        title=dict(
            text=(
                f"<b>Hospital Floor-Plan Route</b> — {dest_floor} "
                f"<span style='font-size:12px; color:#475569;'>({mode_badge} | {done_count}/{total_nodes} steps done)</span>"
            ),
            x=0.02,
            font=dict(size=14, color="#0F172A"),
        ),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(
            range=[0, 100],
            showgrid=True,
            gridcolor="#E2E8F0",
            zeroline=False,
            showticklabels=False,
            title="",
            fixedrange=True,
        ),
        yaxis=dict(
            range=[0, 100],
            showgrid=True,
            gridcolor="#E2E8F0",
            zeroline=False,
            showticklabels=False,
            title="",
            fixedrange=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5, color="#1C2833"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#E2E8F0",
            borderwidth=1,
        ),
        margin=dict(l=12, r=12, t=52, b=68),
        height=490,
        hovermode="closest",
    )

    return fig
