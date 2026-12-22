"""One figure style for the notebooks, the model-selection report and the
monitoring report: Arial, white background, no chartjunk, labelled axes with
units, colour-blind-safe palette (Okabe & Ito, 2008)."""
from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go

from .config import PATHS

FIG_DIR = PATHS.root / "docs" / "figures"
INK, GREY, LIGHT = "#222222", "#8c8c8c", "#e9e9e9"
# Okabe-Ito
BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY, YELLOW = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442")
PALETTE = [BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY]
FONT = dict(family="Arial, Helvetica, sans-serif", size=14, color=INK)


def style(fig: go.Figure, title: str | None = None, width: int = 900, height: int = 460,
          legend_bottom: bool = True) -> go.Figure:
    fig.update_layout(
        template="simple_white", font=FONT, width=width, height=height,
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=16)) if title else None,
        margin=dict(l=70, r=25, t=55 if title else 20, b=60),
        legend=dict(orientation="h", y=-0.2, x=0.0) if legend_bottom else None,
    )
    fig.update_xaxes(showgrid=False, ticks="outside", linecolor=GREY, tickcolor=GREY)
    fig.update_yaxes(showgrid=True, gridcolor=LIGHT, ticks="outside", linecolor=GREY, tickcolor=GREY)
    return fig


def save(fig: go.Figure, name: str, out_dir: Path | None = None, html: bool = False) -> Path:
    """Write <name>.png (2x scale, print quality) and optionally <name>.html."""
    out = out_dir or FIG_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.write_image(path, scale=2)
    if html:
        fig.write_html(out / f"{name}.html", include_plotlyjs="cdn")
    return path
