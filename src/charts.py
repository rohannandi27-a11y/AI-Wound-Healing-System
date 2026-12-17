"""
Interactive Plotly Charting & Static Chart Rendering for WoundAI.

Uses a clean, light-theme healthcare palette (white background, muted teal,
soft lavender, and dark navy typography).
"""

from typing import List, Optional

import plotly.graph_objects as go
from PIL import Image, ImageDraw


def build_healing_progress_figure(
    dates: List[str],
    areas: List[float],
    unit_label: str = "px²",
    trend_dates: Optional[List[str]] = None,
    trend_areas: Optional[List[float]] = None,
    title: str = "Wound Area Over Time",
) -> go.Figure:
    """Create an interactive Plotly line graph of wound area across observation dates."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=areas,
            mode="lines+markers",
            name="Measured Area",
            line=dict(color="#0D9488", width=3),
            marker=dict(
                size=9,
                color="#14B8A6",
                line=dict(color="#FFFFFF", width=2),
            ),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.10)",
            hovertemplate=(
                "<b>Date:</b> %{x}<br>"
                f"<b>Area:</b> %{{y:.2f}} {unit_label}<extra></extra>"
            ),
        )
    )

    if trend_dates and trend_areas and len(trend_dates) >= 2:
        fig.add_trace(
            go.Scatter(
                x=trend_dates,
                y=trend_areas,
                mode="lines",
                name="Experimental Trend (Linear)",
                line=dict(color="#8B5CF6", width=2, dash="dash"),
                hovertemplate=(
                    "<b>Projected Date:</b> %{x}<br>"
                    f"<b>Trend Area:</b> %{{y:.2f}} {unit_label}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#0F172A")),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="sans-serif", size=12, color="#0F172A"),
        xaxis=dict(
            title="Observation Date",
            showgrid=True,
            gridcolor="#F1F5F9",
            linecolor="#CBD5E1",
            tickfont=dict(color="#334155"),
        ),
        yaxis=dict(
            title=f"Wound Area ({unit_label})",
            rangemode="tozero",
            showgrid=True,
            gridcolor="#F1F5F9",
            linecolor="#CBD5E1",
            tickfont=dict(color="#334155"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.8)",
        ),
        margin=dict(l=55, r=25, t=60, b=50),
        hovermode="x unified",
    )

    return fig


def build_redness_trend_figure(
    dates: List[str],
    redness_scores: List[Optional[float]],
    title: str = "Wound Redness Score Over Time (0–100)",
) -> go.Figure:
    """Create an interactive Plotly line graph for wound redness scores across dates."""
    clean_dates = [d for d, r in zip(dates, redness_scores) if r is not None]
    clean_scores = [float(r) for r in redness_scores if r is not None]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=clean_dates,
            y=clean_scores,
            mode="lines+markers",
            name="Redness Score (0–100)",
            line=dict(color="#E11D48", width=3),
            marker=dict(
                size=9,
                color="#FB7185",
                line=dict(color="#FFFFFF", width=2),
            ),
            fill="tozeroy",
            fillcolor="rgba(251, 113, 133, 0.10)",
            hovertemplate=(
                "<b>Date:</b> %{x}<br>"
                "<b>Redness Score:</b> %{y:.1f} / 100<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#0F172A")),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="sans-serif", size=12, color="#0F172A"),
        xaxis=dict(
            title="Observation Date",
            showgrid=True,
            gridcolor="#F1F5F9",
            linecolor="#CBD5E1",
            tickfont=dict(color="#334155"),
        ),
        yaxis=dict(
            title="Redness Score (0–100)",
            range=[0, 105],
            showgrid=True,
            gridcolor="#F1F5F9",
            linecolor="#CBD5E1",
            tickfont=dict(color="#334155"),
        ),
        margin=dict(l=55, r=25, t=60, b=50),
        hovermode="x unified",
    )
    return fig


def render_chart_image_pil(
    dates: List[str],
    areas: List[float],
    unit_label: str = "px²",
    trend_dates: Optional[List[str]] = None,
    trend_areas: Optional[List[float]] = None,
    width: int = 800,
    height: int = 380,
) -> Image.Image:
    """
    Render a clean light-theme healing progress chart directly as a Pillow Image
    for embedding inside PDF reports (zero external browser/kaleido dependency).
    """
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    pad_left, pad_right, pad_top, pad_bottom = 80, 40, 45, 65
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    # Outer border
    draw.rectangle(
        [pad_left, pad_top, width - pad_right, height - pad_bottom],
        outline=(203, 213, 225),
        width=2,
    )

    draw.text((pad_left, 14), f"Healing Progress Graph ({unit_label})", fill=(15, 23, 42))

    if not dates or not areas:
        draw.text((pad_left + 20, pad_top + 40), "No observations available.", fill=(100, 116, 139))
        return img

    all_dates = list(dates)
    if trend_dates:
        for d in trend_dates:
            if d not in all_dates:
                all_dates.append(d)
    all_dates.sort()

    max_area = max(max(areas), max(trend_areas) if trend_areas else 0.0, 1.0) * 1.15

    # Horizontal grid lines & Y labels
    for i in range(5):
        frac = i / 4.0
        y_pos = int(pad_top + plot_h * (1.0 - frac))
        draw.line([(pad_left, y_pos), (width - pad_right, y_pos)], fill=(241, 245, 249), width=1)
        val = max_area * frac
        draw.text((10, y_pos - 6), f"{val:.1f}", fill=(71, 85, 105))

    def to_xy(date_str: str, val: float):
        if len(all_dates) == 1:
            x_frac = 0.5
        else:
            idx = all_dates.index(date_str)
            x_frac = idx / (len(all_dates) - 1)
        x = int(pad_left + x_frac * plot_w)
        y = int(pad_top + plot_h * (1.0 - (val / max_area)))
        return x, y

    # Draw dashed experimental trend line (soft lavender)
    if trend_dates and trend_areas and len(trend_dates) >= 2:
        pts = [to_xy(d, a) for d, a in zip(trend_dates, trend_areas)]
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            # Simple dashed segments
            steps = max(1, int(max(abs(x2 - x1), abs(y2 - y1)) / 12))
            for s in range(0, steps, 2):
                t1 = s / steps
                t2 = min(1.0, (s + 1) / steps)
                sx1, sy1 = int(x1 + (x2 - x1) * t1), int(y1 + (y2 - y1) * t1)
                sx2, sy2 = int(x1 + (x2 - x1) * t2), int(y1 + (y2 - y1) * t2)
                draw.line([(sx1, sy1), (sx2, sy2)], fill=(139, 92, 246), width=2)

    # Draw measured line (muted teal)
    obs_pts = [to_xy(d, a) for d, a in zip(dates, areas)]
    if len(obs_pts) >= 2:
        draw.line(obs_pts, fill=(13, 148, 136), width=3)

    for (x, y), d_str, a_val in zip(obs_pts, dates, areas):
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(20, 184, 166), outline=(255, 255, 255))
        draw.text((x - 28, height - pad_bottom + 10), d_str[5:], fill=(51, 65, 85))
        draw.text((x - 16, max(pad_top + 2, y - 18)), f"{a_val:.1f}", fill=(15, 23, 42))

    # Legend
    draw.text((width - 260, 14), "Teal: Measured  |  Lavender: Exp. Trend", fill=(71, 85, 105))
    return img
