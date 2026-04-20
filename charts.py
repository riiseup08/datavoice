"""
charts.py — Visual chart generation for DataVoice episodes.

Takes a chart specification dict (produced by the AudioProducer agent)
and renders a PNG image to the output/charts/ directory.

Chart color scheme "niagara" is inspired by Niagara Falls:
  - Deep teal  (#1B6CA8)  — water
  - Mist grey  (#A8C5DA)  — spray
  - Copper     (#C9622F)  — autumn Niagara escarpment
  - Cream      (#F5F0E8)  — background

Public API:
    render_chart(spec: dict, output_path: str) -> str
    render_all_charts(chart_list: list[dict], date_slug: str) -> list[str]
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for server use
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------

NIAGARA_PALETTE = {
    "primary":     "#1B6CA8",
    "secondary":   "#C9622F",
    "mist":        "#A8C5DA",
    "accent":      "#3E8EBE",
    "background":  "#F5F0E8",
    "text":        "#1A1A2E",
    "grid":        "#DCDCDC",
}

NIAGARA_COLORS = [
    NIAGARA_PALETTE["primary"],
    NIAGARA_PALETTE["secondary"],
    NIAGARA_PALETTE["mist"],
    NIAGARA_PALETTE["accent"],
    "#7FB069",  # green
    "#E8C547",  # amber
    "#9B5DE5",  # violet
]

# ---------------------------------------------------------------------------
# Matplotlib style setup
# ---------------------------------------------------------------------------

def _apply_niagara_style(ax: plt.Axes, title: str = "",
                          x_label: str = "", y_label: str = "") -> None:
    ax.set_facecolor(NIAGARA_PALETTE["background"])
    ax.figure.set_facecolor(NIAGARA_PALETTE["background"])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(NIAGARA_PALETTE["grid"])
    ax.spines["bottom"].set_color(NIAGARA_PALETTE["grid"])

    ax.tick_params(colors=NIAGARA_PALETTE["text"], labelsize=10)
    ax.grid(axis="y", color=NIAGARA_PALETTE["grid"], linewidth=0.7, linestyle="--")
    ax.set_axisbelow(True)

    if title:
        ax.set_title(title, fontsize=14, fontweight="bold",
                     color=NIAGARA_PALETTE["text"], pad=12)
    if x_label:
        ax.set_xlabel(x_label, fontsize=11, color=NIAGARA_PALETTE["text"])
    if y_label:
        ax.set_ylabel(y_label, fontsize=11, color=NIAGARA_PALETTE["text"])


def _add_watermark(fig: plt.Figure) -> None:
    fig.text(
        0.99, 0.01, "DataVoice | niagaraopen.ca",
        ha="right", va="bottom", fontsize=7,
        color=NIAGARA_PALETTE["mist"], alpha=0.8,
    )


# ---------------------------------------------------------------------------
# Individual chart renderers
# ---------------------------------------------------------------------------

def _bar_chart(spec: dict, ax: plt.Axes) -> None:
    labels = spec.get("labels", [])
    values = spec.get("values", [])
    colors = spec.get("bar_colors", NIAGARA_COLORS[: len(labels)])

    bars = ax.bar(labels, values, color=colors, edgecolor="white",
                  linewidth=0.6, width=0.65)

    # Value labels on top of bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.01,
            f"{val:,.0f}" if isinstance(val, (int, float)) else str(val),
            ha="center", va="bottom", fontsize=9,
            color=NIAGARA_PALETTE["text"], fontweight="bold",
        )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25 if len(labels) > 5 else 0,
                       ha="right" if len(labels) > 5 else "center")


def _line_chart(spec: dict, ax: plt.Axes) -> None:
    series_list = spec.get("series", [])
    x_values    = spec.get("x_values", [])

    if not series_list:
        # Single series shorthand
        series_list = [{
            "name":   spec.get("title", "Value"),
            "values": spec.get("values", []),
        }]

    for i, series in enumerate(series_list):
        color = NIAGARA_COLORS[i % len(NIAGARA_COLORS)]
        y = series.get("values", [])
        x = x_values if x_values else list(range(len(y)))
        ax.plot(x, y, color=color, linewidth=2.2, marker="o",
                markersize=5, label=series.get("name", f"Series {i+1}"))
        ax.fill_between(x, y, alpha=0.08, color=color)

    if len(series_list) > 1:
        ax.legend(fontsize=9, framealpha=0.6)

    if x_values:
        tick_every = max(1, len(x_values) // 8)
        ax.set_xticks(x_values[::tick_every])
        ax.tick_params(axis="x", rotation=30)


def _pie_chart(spec: dict, ax: plt.Axes) -> None:
    labels = spec.get("labels", [])
    values = spec.get("values", [])
    colors = NIAGARA_COLORS[: len(labels)]

    wedges, texts, autotexts = ax.pie(
        values, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=140,
        wedgeprops={"linewidth": 0.8, "edgecolor": "white"},
        textprops={"fontsize": 9, "color": NIAGARA_PALETTE["text"]},
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color("white")
        at.set_fontweight("bold")


def _scatter_chart(spec: dict, ax: plt.Axes) -> None:
    x = spec.get("x_values", [])
    y = spec.get("y_values", [])
    labels = spec.get("point_labels", [])

    ax.scatter(x, y,
               color=NIAGARA_PALETTE["primary"],
               edgecolors=NIAGARA_PALETTE["secondary"],
               linewidths=0.8, s=80, alpha=0.85)

    # Optional linear trend line
    if len(x) >= 3:
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(x), max(x), 100)
        ax.plot(x_line, p(x_line),
                color=NIAGARA_PALETTE["secondary"],
                linestyle="--", linewidth=1.4, alpha=0.7, label="Trend")
        ax.legend(fontsize=9, framealpha=0.6)

    for i, label in enumerate(labels):
        if i < len(x):
            ax.annotate(label, (x[i], y[i]),
                        textcoords="offset points", xytext=(5, 5),
                        fontsize=7, color=NIAGARA_PALETTE["text"])


def _horizontal_bar(spec: dict, ax: plt.Axes) -> None:
    labels = spec.get("labels", [])
    values = spec.get("values", [])
    colors = NIAGARA_COLORS[: len(labels)]

    y_pos = range(len(labels))
    bars = ax.barh(y_pos, values, color=colors, edgecolor="white",
                   linewidth=0.6, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.grid(axis="x", color=NIAGARA_PALETTE["grid"], linewidth=0.7, linestyle="--")
    ax.grid(axis="y", visible=False)

    for bar, val in zip(bars, values):
        ax.text(
            val + max(values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,.0f}" if isinstance(val, (int, float)) else str(val),
            va="center", fontsize=9,
            color=NIAGARA_PALETTE["text"], fontweight="bold",
        )


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

_RENDERERS = {
    "bar":             _bar_chart,
    "line":            _line_chart,
    "pie":             _pie_chart,
    "scatter":         _scatter_chart,
    "horizontal_bar":  _horizontal_bar,
}


def render_chart(spec: dict, output_path: str) -> str:
    """
    Render a single chart from a spec dict and save it as a PNG.

    Minimum valid spec:
    {
      "chart_type": "bar",         # bar | line | pie | scatter | horizontal_bar
      "title":      "...",
      "x_label":    "...",
      "y_label":    "...",
      "labels":     [...],         # for bar / pie / horizontal_bar
      "values":     [...],         # for bar / pie / horizontal_bar
      "x_values":   [...],         # for line / scatter
      "y_values":   [...],         # for scatter
      "series":     [{"name":..., "values":[...]}],  # for multi-line
    }

    Parameters
    ----------
    spec : dict
        Chart specification (as produced by the AudioProducer agent).
    output_path : str
        Destination PNG file path.

    Returns
    -------
    str
        Absolute path to the saved PNG.
    """
    chart_type = spec.get("chart_type", "bar").lower()
    renderer = _RENDERERS.get(chart_type)
    if renderer is None:
        logger.warning("Unknown chart type '%s' — defaulting to bar.", chart_type)
        renderer = _bar_chart

    fig_w = float(spec.get("width_inches", 10))
    fig_h = float(spec.get("height_inches", 5.5))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    renderer(spec, ax)
    _apply_niagara_style(
        ax,
        title=spec.get("title", ""),
        x_label=spec.get("x_label", ""),
        y_label=spec.get("y_label", ""),
    )
    _add_watermark(fig)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=NIAGARA_PALETTE["background"])
    plt.close(fig)

    logger.info("Chart saved → %s", output_path)
    return str(Path(output_path).resolve())


def render_all_charts(chart_list: list[dict], date_slug: str,
                      charts_dir: str = "output/charts") -> list[str]:
    """
    Render all charts from the production manifest and return file paths.

    Parameters
    ----------
    chart_list : list[dict]
        List of chart spec dicts from the AudioProducer manifest.
    date_slug : str
        ISO date string used in filenames (e.g. '2025-04-19').
    charts_dir : str
        Output directory for chart PNGs.

    Returns
    -------
    list[str]
        Ordered list of absolute paths to rendered chart files.
    """
    paths = []
    for i, spec in enumerate(chart_list, start=1):
        cid  = spec.get("chart_id", f"chart_{i:02d}")
        name = f"{cid}_{date_slug}.png"
        out  = os.path.join(charts_dir, name)
        try:
            path = render_chart(spec, out)
            paths.append(path)
        except Exception as exc:
            logger.error("Failed to render chart %s: %s", cid, exc)
    return paths


# ---------------------------------------------------------------------------
# Built-in demo specs — used by main.py when no agent output is available
# ---------------------------------------------------------------------------

DEMO_CHARTS = [
    {
        "chart_id":   "chart_01",
        "chart_type": "bar",
        "title":      "Niagara Region — Median Listing Price (Last 8 Weeks)",
        "x_label":    "Week",
        "y_label":    "Price (CAD)",
        "labels":     ["Mar 01", "Mar 08", "Mar 15", "Mar 22",
                       "Mar 29", "Apr 05", "Apr 12", "Apr 19"],
        "values":     [448000, 451000, 449000, 453000,
                       460000, 471000, 482000, 499000],
    },
    {
        "chart_id":   "chart_02",
        "chart_type": "horizontal_bar",
        "title":      "NRPS Incidents by Type — Last 7 Days",
        "x_label":    "Incidents",
        "y_label":    "Type",
        "labels":     ["Noise Complaint", "Traffic Collision",
                       "Theft Under $5k", "Suspicious Person", "Assault"],
        "values":     [31, 24, 18, 12, 7],
    },
    {
        "chart_id":   "chart_03",
        "chart_type": "line",
        "title":      "Daily Temperature — Niagara Region (°C)",
        "x_label":    "Day",
        "y_label":    "Temperature (°C)",
        "x_values":   ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        "series": [
            {"name": "High", "values": [12, 14, 11, 9, 13, 16, 17]},
            {"name": "Low",  "values": [4,   6,  3, 1,  5,  7,  9]},
        ],
    },
    {
        "chart_id":   "chart_04",
        "chart_type": "pie",
        "title":      "Reddit Buzz — Niagara Topics This Week",
        "labels":     ["Housing", "Transit", "Weather", "Events", "Other"],
        "values":     [34, 22, 18, 14, 12],
    },
]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from datetime import date

    slug = date.today().isoformat()
    print(f"Rendering {len(DEMO_CHARTS)} demo charts for {slug}…")
    paths = render_all_charts(DEMO_CHARTS, slug)
    for p in paths:
        print(f"  ✓ {p}")
